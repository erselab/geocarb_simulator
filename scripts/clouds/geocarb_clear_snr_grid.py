#!/usr/bin/env python
"""Clear-scene probability and per-band SNR for every GeoCarb-sized land footprint, at every ABI scan of one day.

No scan schedule: every land cell (MODIS water < 10 %) of a 0.05 deg grid (~5.5 km, about a GeoCarb 6 km footprint)
in BOX is evaluated at every 10-min ABI-L2-ACMF full-disk scan with SZA < 80, as if GeoCarb could look anywhere at any
time, so the effect of time of day can be judged before choosing a scan strategy. Viewing geometry is that of a GEO
satellite at --sat-lon (default 85 W).

Clear probability: the saved instantaneous-ABI window models (results/clouds/models/window_inst_<target>.joblib,
abp12 and abp10), with features from abi_inst_features (identical to the training matchups), MODIS land cover and the
nearest-date MCD43C3 albedo exactly as in training (quality > 3 -> missing), and geometry. The model was trained on
~7 km OCO-3 windows (3x4 soundings).

Signal and noise per band b (O2A, WCO2, SCO2, CH4CO), continuum only:
  I_b     = F_sun,b cos(SZA) A_b exp(-m tau_b) / pi,   sigma_b = sqrt(N0_b^2 + N1_b I_b),   SNR_b = I_b / sigma_b
  F_sun,b  band-mean irradiance of gert input/solar/solar.h5 over the band of input/geocarb_instrument.yml
  A_b      MODIS black-sky albedo, band 2 (O2A), 6 (WCO2), 7 (SCO2, CH4CO); gap-filled: nearest-in-time 8-day sample
           with quality <= 3 within +/- 32 days, else the nearest valid cell (<= 10 cells)
  m        1/cos(SZA) + 1/cos(VZA), VZA from --sat-lon
  tau_b    MERRA-2 M2T1NXAER AOD(550) x (lambda_b/0.55)^-alpha (TOTANGSTR), hour and cell nearest; attenuation only
  N0, N1   from input/geocarb_instrument.yml noise.by_fpa (two-point calibration, as geocarb_gert.radiometry)

Model CO2: GEOS FP tavg3_2d_chm_Nx co2cl (column mass / surface pressure = pressure-weighted column-average CO2,
no averaging kernel; 0.25 x 0.3125 deg, 3-hourly means centred at 01:30, 04:30, ... UTC) from the NCCS OPeNDAP server,
linear in time to each scan and nearest cell in space (--co2 geosfp; cached in results/clouds/geosfp/).

With --footprints, every footprint-scan with P(clear) >= --p-min for any model is also written to
results/clouds/geocarb_snr/footprints<lon>_<YYYY-MM-DD>.parquet (scan time, grid indices, lat/lon, P for each model,
SZA, VZA, AOD, SNR per band, ABI 6 km clear, model XCO2), so clear/cloudy realisations and model sampling can be
done afterwards without rerunning.

Output (one netCDF per day, 0.25 deg cells = 5 x 5 footprints), sums over footprints x scans, binned by UTC hour and
separately by local solar hour (LST = UTC + lon/15, as in training): n (footprint-scans), p12, p10 (sum of P), abi6
(ABI 6 km all-clear), p12_snr (sum of P where strong-CO2 SNR >= --snr-min), p12_snr_<band> (P-weighted SNR sum), and
P-weighted SNR histograms per band, forest (EBF >= 70) vs other, per LST hour.
  results/clouds/geocarb_snr/grid<lon>_<YYYY-MM-DD>.nc
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
import warnings
from datetime import datetime, timedelta, timezone

import h5py
import joblib
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.ndimage import distance_transform_edt

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import abi_inst_features as AF  # noqa: E402
from geosat_geometry import LongSlitGeoSatellite, ScanTarget, build_day_schedule  # noqa: E402

BANDS = [("O2A", 0, "b2"), ("WCO2", 1, "b6"), ("SCO2", 2, "b7"), ("CH4CO", 3, "b7")]  # (name, fpa, MODIS band)
SOLAR = "/scratch/scrowel3_lab/gert/input/solar/solar.h5"
M2_URL = ("https://goldsmr4.gesdisc.eosdis.nasa.gov/data/MERRA2/M2T1NXAER.5.12.4/{y}/{m:02d}/"
          "MERRA2_400.tavg1_2d_aer_Nx.{y}{m:02d}{d:02d}.nc4")
BOX = (-35.0, 20.0, -85.0, -30.0)  # lat0, lat1, lon0, lon1 for all gridded inputs


# ------------------------------------------------------------------ radiometry
def band_constants():
    cfg = yaml.safe_load(open(os.path.join(REPO, "input", "geocarb_instrument.yml")))
    bands = {b["fpa"]: b for b in cfg["bands"]}
    with h5py.File(SOLAR, "r") as f:
        wn, F = f["wavenumber"][...], f["irradiance"][...]
    out = {}
    for name, fpa, mb in BANDS:
        b = bands[fpa]
        m = (wn >= b["wn_min"]) & (wn <= b["wn_max"])
        s = cfg["noise"]["by_fpa"][fpa]
        sig_ref = s["I_ref"] / s["SNR_ref"]  # sigma(I_ref) = I_ref/SNR_ref, sigma(I_min) = I_min
        N1 = (sig_ref ** 2 - s["I_min"] ** 2) / (s["I_ref"] - s["I_min"])
        N0 = float(np.sqrt(max(s["I_min"] ** 2 - N1 * s["I_min"], 0.0)))
        out[name] = dict(fpa=fpa, modis=mb, F_sun=float(F[m].mean()), lam_um=1e4 / (0.5 * (b["wn_min"] + b["wn_max"])),
                         N0=N0, N1=N1, I_max=float(s["I_max"]))
    return out


# ------------------------------------------------------------------ MODIS
class Modis:
    """Land cover and albedo on the 0.05 deg CMG grid, cut to BOX."""

    def __init__(self, date):
        la0, la1, lo0, lo1 = BOX
        lc = xr.open_dataset(os.path.join(REPO, "results/clouds/landcover/mcd12c1_2022_forest.nc"))
        lc = lc.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
        self.lat0, self.lon0 = float(lc.lat[0]), float(lc.lon[0])
        self.shape = (lc.sizes["lat"], lc.sizes["lon"])
        self.lc = {v: lc[v].values.astype(np.float32) for v in ("ebf", "forest", "water")}
        fs = sorted(glob.glob(os.path.join(REPO, "results/clouds/landcover/mcd43c3_albedo_*.nc")))
        samples = []
        for f in fs:
            ds = xr.open_dataset(f).sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
            assert ds.sizes["lat"] == self.shape[0] and ds.sizes["lon"] == self.shape[1]
            for k, t in enumerate(ds.time.values):
                samples.append((abs((pd.Timestamp(t) - pd.Timestamp(date)).days), ds, k))
        samples.sort(key=lambda s: s[0])
        vars_ = ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b7", "quality", "snow_pct")
        # training-consistent values: the single nearest sample, quality > 3 -> NaN
        self.albedo_dt, ds, k = samples[0]
        self.albedo_date = str(pd.Timestamp(ds.time.values[k]).date())  # MCD43C3 sample used for the model inputs
        self.raw = {v: ds[v].isel(time=k).values.astype(np.float32) for v in vars_}
        for v in ("quality", "snow_pct"):
            self.raw[v][self.raw[v] == 255] = np.nan
        bad = ~(self.raw["quality"] <= 3)
        for v in ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b7"):
            self.raw[v][bad] = np.nan
        # gap-filled black-sky albedo for the signal: nearest valid sample in time (<= 32 days), then nearest cell
        self.fill = {}
        dt = np.full(self.shape, np.nan, np.float32)
        for b in ("bsa_b2", "bsa_b6", "bsa_b7"):
            A = np.full(self.shape, np.nan, np.float32)
            for days, ds, k in samples:
                if days > 32:
                    break
                q = ds["quality"].isel(time=k).values
                a = ds[b].isel(time=k).values.astype(np.float32)
                new = np.isnan(A) & (q <= 3) & np.isfinite(a)
                A[new] = a[new]
                if b == "bsa_b2":
                    dt[new] = days
            miss = np.isnan(A)
            if miss.any() and (~miss).any():
                dist, (ir, ic) = distance_transform_edt(miss, return_indices=True)
                A = np.where(miss & (dist <= 10), A[ir, ic], A)
            self.fill[b] = A
        self.fill_dt = dt  # days to the albedo sample used (NaN: spatially filled or missing)

    def index(self, lat, lon):
        i = np.clip(np.round((lat - self.lat0) / 0.05).astype(int), 0, self.shape[0] - 1)
        j = np.clip(np.round((lon - self.lon0) / 0.05).astype(int), 0, self.shape[1] - 1)
        return i, j


# ------------------------------------------------------------------ MERRA-2
def merra2_day(date, cache_dir, op):
    """Hourly total AOD (550 nm) and Angstrom exponent over BOX for one day, cached as a small netCDF."""
    out = os.path.join(cache_dir, f"merra2_aer_{date:%Y%m%d}.nc")
    if not os.path.exists(out):
        url = M2_URL.format(y=date.year, m=date.month, d=date.day)
        tmp = out + f".{os.getpid()}.full"
        for i in range(5):
            try:
                with op.open(url, timeout=600) as r, open(tmp, "wb") as f:
                    f.write(r.read())
                break
            except Exception:
                if i == 4:
                    raise
                time.sleep(20 * (i + 1))
        la0, la1, lo0, lo1 = BOX
        with xr.open_dataset(tmp) as ds:
            ds[["TOTEXTTAU", "TOTANGSTR"]].sel(lat=slice(la0 - 1, la1 + 1), lon=slice(lo0 - 1, lo1 + 1)).load().to_netcdf(out)
        os.remove(tmp)
    return xr.open_dataset(out).load()


# ------------------------------------------------------------------ GEOS FP CO2
GEOSFP = "https://opendap.nccs.nasa.gov/dods/GEOS-5/fp/0.25_deg/assim/tavg3_2d_chm_Nx"


def geosfp_co2(date, cache_dir):
    """GEOS FP co2cl (mol/mol) over BOX from 22:30 UTC the day before to 01:30 UTC the day after (cached)."""
    out = os.path.join(cache_dir, f"geosfp_co2cl_{date:%Y%m%d}.nc")
    if not os.path.exists(out):
        la0, la1, lo0, lo1 = BOX
        for i in range(5):
            try:
                ds = xr.open_dataset(GEOSFP)
                s = ds[["co2cl"]].sel(time=slice(date - timedelta(hours=2), date + timedelta(hours=26)),
                                      lat=slice(la0 - 0.5, la1 + 0.5), lon=slice(lo0 - 0.5, lo1 + 0.5)).load()
                break
            except Exception:
                if i == 4:
                    raise
                time.sleep(30 * (i + 1))
        s.attrs.update(source=GEOSFP, variable="co2cl: co2 bulk mixing ratio (column mass/ps)")
        s.to_netcdf(out)
    return xr.open_dataset(out).load()


# ------------------------------------------------------------------ per-scan worker
G = {}
AGG = 5  # footprints per output cell side (0.05 -> 0.25 deg)
HBINS = np.arange(0, 610, 10.0)


def _init():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def view_zenith(lat, lon, sat_lon):
    """VZA (deg) of ground points seen from a GEO satellite at (0, sat_lon), WGS-84."""
    from geosat_geometry import SAT_ALT_KM, geodetic_to_ecef
    g = geodetic_to_ecef(lat, lon, 0.0)
    s = geodetic_to_ecef(np.zeros(1), np.array([sat_lon]), SAT_ALT_KM).reshape(-1)
    la, lo = np.radians(lat), np.radians(lon)
    up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    v = s - g
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((v * up).sum(-1), -1, 1)))


def scan_job(key):
    from abi_clear_footprints import local_time_and_sza
    try:
        t = AF.scan_mid(key)
        tn = t.replace(tzinfo=None)
        LA, LO, land = G["LA"], G["LO"], G["land"]
        _, sza = local_time_and_sza(t, LA, LO)
        utc_h = tn.hour + tn.minute / 60 + tn.second / 3600
        lst = np.mod(utc_h + LO / 15.0, 24.0)
        m = land & (sza < 80)
        if not m.any():
            return None
        path = AF.download(key, G["tmp"])
        acm, dqf = G["crop"].read(path)
        os.remove(path)
        r, c, ok = G["rc"]
        m &= ok
        F = AF.sample(AF.fields(acm, dqf), r[m], c[m], np.ones(m.sum(), bool))
        m_idx = np.where(m)
        n = m.sum()
        cosz = np.cos(np.radians(sza[m]))
        X = {k: v[m] for k, v in G["static"].items()}
        X.update(F, sza=sza[m], cos_sza=cosz, lst=lst[m], month=np.full(n, tn.month, np.float32), glint=np.zeros(n),
                 land_min=100.0 - X["modis_water_pct"])
        for b in ("b2", "b6", "b7"):
            X[f"sig_{b}"] = X[f"alb_bsa_{b}"] * cosz
        X["sig_b7_min"], X["sig_b6_min"] = X["sig_b7"], X["sig_b6"]
        X["alb_bsa_b7_min"], X["alb_quality_max"] = X["alb_bsa_b7"], X["alb_quality"]
        X["goes19"] = np.full(n, 1.0 if "_G19_" in key else 0.0)  # only used by models trained with it
        P = {}
        for name, d in G["models"].items():
            P[name] = d["model"].predict_proba(np.column_stack([np.asarray(X[f], np.float32) for f in d["features"]]))[:, 1]
        hi = min(int(utc_h), G["aod"].shape[0] - 1)
        aod, alpha = G["aod"][hi][m], G["ang"][hi][m]
        airm = 1 / cosz + 1 / np.cos(np.radians(G["vza"][m]))
        snr = {}
        for name, bc in G["bands"].items():
            I = bc["F_sun"] * cosz * G["A"][bc["modis"]][m] * np.exp(-airm * aod * (bc["lam_um"] / 0.55) ** (-alpha)) / np.pi
            snr[name] = I / np.sqrt(bc["N0"] ** 2 + bc["N1"] * I)
        good = np.isfinite(P["abp12"])
        co2t = G["co2_time"]  # hours since the day's 00 UTC of the GEOS FP means
        k = int(np.clip(np.searchsorted(co2t, utc_h) - 1, 0, len(co2t) - 2))
        w = float(np.clip((utc_h - co2t[k]) / (co2t[k + 1] - co2t[k]), 0, 1))
        ci, cj = G["co2_i"][m], G["co2_j"][m]
        xco2 = ((1 - w) * G["co2"][k][ci, cj] + w * G["co2"][k + 1][ci, cj]) * 1e6  # ppm
        # aggregation indices
        cell = (m_idx[0] // AGG) * G["ncol"] + m_idx[1] // AGG
        nc = G["nrow"] * G["ncol"]
        lh = np.floor(lst[m]).astype(int)
        p12 = np.where(good, P["abp12"], 0.0)
        out = {"utc_hour": int(utc_h)}
        vals = dict(n=good.astype(float), p12=p12, p10=np.where(good, P["abp10"], 0.0),
                    abi6=np.nan_to_num(np.where(good, F["abi6_clear"], 0.0)),
                    p12_snr=p12 * (np.nan_to_num(snr["SCO2"]) >= G["snr_min"]))
        for name in snr:
            vals[f"p12_snr_{name}"] = p12 * np.nan_to_num(snr[name])
        for name in P:  # every other model (e.g. smaller footprints): sum of P
            if name not in ("abp12", "abp10"):
                vals[f"p_{name}"] = np.where(good, np.nan_to_num(P[name]), 0.0)
        for k, v in vals.items():
            out[f"utc_{k}"] = np.bincount(cell, weights=v, minlength=nc)
            out[f"lst_{k}"] = np.bincount(lh * nc + cell, weights=v, minlength=24 * nc)
        fo = X["modis_ebf_pct"] >= 70
        hist = np.zeros((24, 2, len(G["bands"]), len(HBINS) - 1))
        for bi, name in enumerate(snr):
            s_ = np.nan_to_num(snr[name])
            for fi, fm in enumerate((fo, ~fo)):
                hb = np.clip(np.digitize(s_[fm], HBINS) - 1, 0, len(HBINS) - 2)
                np.add.at(hist[:, fi, bi, :], (lh[fm], hb), p12[fm])
        out["hist"] = hist
        out["utc_p12_xco2"] = np.bincount(cell, weights=p12 * xco2, minlength=nc)
        out["lst_p12_xco2"] = np.bincount(lh * nc + cell, weights=p12 * xco2, minlength=24 * nc)
        if G["footprints"]:
            pmax = np.nanmax(np.vstack([np.nan_to_num(v) for v in P.values()]), axis=0)  # any model / footprint size
            keep = good & (pmax >= G["p_min"])
            fp = dict(scan_time=np.full(keep.sum(), np.datetime64(tn, "s")),
                      i=m_idx[0][keep].astype(np.int16), j=m_idx[1][keep].astype(np.int16),
                      lat=LA[m][keep].astype(np.float32), lon=LO[m][keep].astype(np.float32),
                      lst=lst[m][keep].astype(np.float32), sza=sza[m][keep].astype(np.float32),
                      vza=G["vza"][m][keep].astype(np.float32), aod550=aod[keep].astype(np.float32),
                      ebf_pct=X["modis_ebf_pct"][keep].astype(np.float32),
                      abi6_clear=F["abi6_clear"][keep].astype(np.float32), xco2_geosfp=xco2[keep].astype(np.float32))
            for name in P:
                fp[f"p_{name}"] = P[name][keep].astype(np.float32)
            for name in snr:
                fp[f"snr_{name}"] = snr[name][keep].astype(np.float32)
            out["footprints"] = pd.DataFrame(fp)
        return out
    except Exception as e:
        print(f"  scan {os.path.basename(key)} failed: {e!r}", flush=True)
        return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--sat-lon", type=float, default=-85.0)
    ap.add_argument("--utc", default="9,24", help="first,last hour (UTC) of ABI scans considered")
    sizes = ["", "_2x2", "_1x2", "_1x1"]  # 7 km (3x4), 4 km, 3 km, 2 km
    default_models = (["abp12", "abp10"] + [f"abp_all{z}" for z in sizes[1:]]          # A-band clear (cloud screen)
                      + ["clear12"] + [f"clear_all{z}" for z in sizes[1:]]           # selected for retrieval
                      + [f"qf0_all{z}" for z in sizes])                              # QF = 0 (good quality)
    default_models += [f"{m}_pureland" for m in default_models]
    ap.add_argument("--models", default=",".join(default_models),
                    help="saved model names in results/clouds/models: A-band clear (abp*), selected for retrieval "
                         "(clear*), QF=0 (qf0_all*) at 7/4/3/2 km; *_pureland = trained without land/water inputs")
    ap.add_argument("--snr-min", type=float, default=100.0, help="strong-CO2 SNR threshold for p12_snr")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results/clouds/geocarb_snr"))
    ap.add_argument("--m2-dir", default=os.path.join(REPO, "results/clouds/merra2"))
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--co2-dir", default=os.path.join(REPO, "results/clouds/geosfp"))
    ap.add_argument("--footprints", action="store_true", help="also write every footprint-scan with P >= --p-min")
    ap.add_argument("--p-min", type=float, default=0.01)
    a = ap.parse_args()
    T0 = time.time()
    day = datetime.fromisoformat(a.date)
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.m2_dir, exist_ok=True)

    modis = Modis(day)
    nla, nlo = modis.shape
    lat = modis.lat0 + 0.05 * np.arange(nla)
    lon = modis.lon0 + 0.05 * np.arange(nlo)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    land = modis.lc["water"] < 10
    static = {f"modis_{v}_pct": modis.lc[v] for v in ("ebf", "forest", "water")}
    static.update({f"alb_{v}": modis.raw[v] for v in ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b7", "snow_pct")})
    static["alb_quality"] = modis.raw["quality"]
    op = __import__("oco3_aband_soundings").opener()
    m2 = merra2_day(day, a.m2_dir, op)
    li = np.abs(m2.lat.values[:, None] - lat[None, :]).argmin(0)
    lj = np.abs(m2.lon.values[:, None] - lon[None, :]).argmin(0)
    aod = m2.TOTEXTTAU.values[:, li][:, :, lj].astype(np.float32)
    ang = m2.TOTANGSTR.values[:, li][:, :, lj].astype(np.float32)
    h0, h1 = map(int, a.utc.split(","))
    keys = sorted({k for h in range(h0, h1) for k in AF.list_hour(day.replace(tzinfo=timezone.utc) + timedelta(hours=h))})
    keys = [k for k in keys if AF.scan_mid(k).date() == day.date()]
    tmp = tempfile.mkdtemp(dir=a.tmp)
    p0 = AF.download(keys[len(keys) // 2], tmp)
    crop = AF.Crop(p0, BOX)
    os.remove(p0)
    models = {}
    for t in a.models.split(","):
        mp_ = os.path.join(REPO, "results/clouds/models", f"window_inst_{t}.joblib")
        if os.path.exists(mp_):
            models[t] = joblib.load(mp_)
        else:
            print(f"  WARNING: model {t} not found ({mp_}), skipped", flush=True)
    assert "abp12" in models and "abp10" in models, "abp12 / abp10 models are required"
    nrow, ncol = nla // AGG, nlo // AGG
    G.update(LA=LA, LO=LO, land=land, tmp=tmp, crop=crop, rc=[x.reshape(LA.shape) for x in crop.locate(LA, LO)],
             static=static, models=models, aod=aod, ang=ang, vza=view_zenith(LA, LO, a.sat_lon), A=modis.fill,
             bands={k: dict(v, modis=f"bsa_{v['modis']}") for k, v in band_constants().items()},
             snr_min=a.snr_min, nrow=nrow, ncol=ncol)
    # trim the grid to whole output cells
    for k in ("LA", "LO", "land", "vza"):
        G[k] = G[k][:nrow * AGG, :ncol * AGG]
    G["rc"] = [x[:nrow * AGG, :ncol * AGG] for x in G["rc"]]
    G["static"] = {k: v[:nrow * AGG, :ncol * AGG] for k, v in static.items()}
    G["A"] = {f"bsa_{b}": modis.fill[f"bsa_{b}"][:nrow * AGG, :ncol * AGG] for b in ("b2", "b6", "b7")}
    G["aod"], G["ang"] = aod[:, :nrow * AGG, :ncol * AGG], ang[:, :nrow * AGG, :ncol * AGG]
    os.makedirs(a.co2_dir, exist_ok=True)
    co2 = geosfp_co2(day, a.co2_dir)
    G["co2"] = co2.co2cl.values.astype(np.float32)
    G["co2_time"] = ((co2.time.values - np.datetime64(day)) / np.timedelta64(1, "h")).astype(float)
    G["co2_i"] = np.abs(co2.lat.values[:, None] - G["LA"][:, 0][None, :]).argmin(0)[:, None] * np.ones((1, G["LA"].shape[1]), int)
    G["co2_j"] = np.ones((G["LA"].shape[0], 1), int) * np.abs(co2.lon.values[:, None] - G["LO"][0][None, :]).argmin(0)[None, :]
    G.update(footprints=a.footprints, p_min=a.p_min)
    print(f"{a.date}: {len(keys)} ABI scans, {G['land'].sum():,} land footprints ({time.time() - T0:.0f} s)", flush=True)

    acc, nscan, nscan_h, fps = {}, 0, np.zeros(24, int), []
    with mp.get_context("fork").Pool(a.workers, initializer=_init) as pool:
        for o in pool.imap_unordered(scan_job, keys):
            if o is None:
                continue
            nscan += 1
            if "footprints" in o:
                fps.append(o.pop("footprints"))
            h = o.pop("utc_hour")
            nscan_h[h] += 1
            for k, v in o.items():
                if k.startswith("utc_"):
                    acc.setdefault(k, np.zeros((24, nrow * ncol)))[h] += v
                elif k.startswith("lst_"):
                    acc[k] = acc.get(k, 0) + v.reshape(24, nrow * ncol)
                else:
                    acc[k] = acc.get(k, 0) + v
    os.rmdir(tmp)
    clat = lat[:nrow * AGG].reshape(nrow, AGG).mean(1)
    clon = lon[:ncol * AGG].reshape(ncol, AGG).mean(1)
    ds = xr.Dataset(coords=dict(hour=np.arange(24), lat=clat, lon=clon, forest=["forest", "other"],
                                band=list(G["bands"]), snr_bin=0.5 * (HBINS[1:] + HBINS[:-1])))
    for k, v in acc.items():
        if k == "hist":
            ds[k] = (("hour", "forest", "band", "snr_bin"), v.astype(np.float32))
        else:
            ds[k] = (("hour", "lat", "lon"), v.reshape(24, nrow, ncol).astype(np.float32))
    ds["n_scans_utc"] = ("hour", nscan_h)
    ds["land_footprints"] = (("lat", "lon"), G["land"].reshape(nrow, AGG, ncol, AGG).sum((1, 3)).astype(np.int16))
    ds.attrs.update(date=a.date, sat_lon=a.sat_lon, snr_min=a.snr_min, n_scans=nscan, models=a.models,
                    footprint_deg=0.05, cell_deg=0.05 * AGG, bands=json.dumps(band_constants()),
                    script=os.path.relpath(__file__, REPO),
                    note="sums over footprint-scans; utc_* binned by scan UTC hour, lst_* by footprint local solar hour")
    out = os.path.join(a.out_dir, f"grid{abs(a.sat_lon):.0f}{'W' if a.sat_lon < 0 else 'E'}_{a.date}.nc")
    ds.to_netcdf(out, encoding={k: {"zlib": True, "complevel": 4} for k in ds.data_vars})
    if fps:
        fpo = out.replace("grid", "footprints").replace(".nc", ".parquet")
        pd.concat(fps, ignore_index=True).sort_values(["scan_time", "i", "j"]).to_parquet(fpo)
        print(f"wrote {fpo}: {sum(len(f) for f in fps):,} footprint-scans with P >= {a.p_min}", flush=True)
    n = ds.utc_n.sum()
    print(f"wrote {out}: {nscan} scans, {float(n):,.0f} footprint-scans, mean P(clear) abp12 {float(ds.utc_p12.sum() / n):.3f} "
          f"abp10 {float(ds.utc_p10.sum() / n):.3f}, ABI 6 km {float(ds.utc_abi6.sum() / n):.3f}, clear with SCO2 SNR >= "
          f"{a.snr_min:.0f} {float(ds.utc_p12_snr.sum() / n):.3f} ({time.time() - T0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
