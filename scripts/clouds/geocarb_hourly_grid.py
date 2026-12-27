#!/usr/bin/env python
"""Hourly clear-scene probability maps for every GeoCarb-sized land cell of the GeoCarb box, one day per call.

For each UTC hour (--utc, default 09-23) the first ABI full-disk scan of the hour is used: the ABI-L2-ACMF clear-sky
mask and the ABI-L1b band-2 (0.64 um, 0.5 km) radiances of the same scan. Every land cell (MODIS water < 10 %) of the
0.05 deg grid of geocarb_clear_snr_grid.py (BOX 35 S-20 N, 85-30 W) with SZA < 80 at the scan midpoint gets the
features each window model was trained on, and every saved model is applied:
  instantaneous ABI clear-sky-mask inputs (abi_inst_features), MODIS land cover and nearest-date albedo, geometry,
  goes19 -- exactly as geocarb_clear_snr_grid.py;
  band-2 texture (c02_*) around the cell centre, from abi_c02_texture.scan_texture on a downloaded copy of the scan;
  hourly MERRA-2 (m2_*, m2_features.add_merra2) for models that use it.
Models (results/clouds/models/window_inst_<name>.joblib), three variants of A-band clear / selected / QF=0 at ~7, 4, 3
and 2 km: ABI only (abp12, clear12, qf0_all, abp_all_2x2, ...), + texture (<name>_c02) and + texture + MERRA-2
(<name>_m2_c02). Missing models are skipped.

Output: results/clouds/geocarb_hourly/hourly_<YYYY-MM-DD>.nc with dims (time, lat, lon) on the 0.05 deg grid:
  p_<model>   P(clear) as uint8, P = value / 250 (scale_factor set), 255 = no prediction (water, night, no data)
  abi6_clear  ABI 6 km strict clear (3x3 pixels all good and clear), uint8 0/1, 255 missing
  sza         solar zenith angle at the scan midpoint (deg, uint8; 255 where not computed)
  scan_time   midpoint of each scan; land: the land mask; ebf_pct: MODIS evergreen broadleaf %

--every-scan uses every 10-min full-disk scan of each hour instead (scans_<YYYY-MM-DD>.nc; for cloud persistence and
near-real-time targeting studies).
--save-features (for the multi-year record and later simulated trace-gas observations) also stores, per scan,
every time-varying model input as f_<name> (ABI clear-sky-mask features inst_*, band-2 texture c02_*, abi6 and lst;
float16 precision, stored as float32), sza and the solar azimuth saa at the same precision instead of uint8 degrees,
and per day the MODIS albedo inputs (alb_*, the MCD43C3 sample named in the albedo_date attribute). Land cover and the
view zenith and azimuth from GOES-East (75.2 W, the ABI view) and from the GeoCarb slot (85 W) are written once to
static_grid.nc in the parent of --out-dir. Where no MCD43C3 sample lies within --albedo-max-days of the date, the
same month and day of 2022 is used (as abi_cell_hours.py) and albedo_date says so.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import tempfile
import time
import warnings
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import abi_c02_texture as TX  # noqa: E402
import abi_inst_features as AF  # noqa: E402
from abi_clear_footprints import BUCKET, _get, key_time  # noqa: E402
from geocarb_clear_snr_grid import BOX, Modis  # noqa: E402

TAI93 = datetime(1993, 1, 1, tzinfo=timezone.utc)
SIZES = ["", "_2x2", "_1x2", "_1x1"]  # ~7, 4, 3, 2 km
BASE = ([f"abp12", "clear12", "qf0_all"]
        + [f"{t}{z}" for z in SIZES[1:] for t in ("abp_all", "clear_all", "qf0_all")])
DEFAULT_MODELS = BASE + [f"{m}_c02" for m in BASE] + [f"{m}_m2_c02" for m in BASE]
TEX_BLOCK = 60000  # cells per texture call (memory)
G = {}
DYN_PREFIX = ("inst_", "c02_")  # time-varying model inputs saved by --save-features


def solar_azimuth(t, lat, lon):
    """Solar azimuth (deg clockwise from north) at UTC time t."""
    from abi_clear_footprints import solar_terms
    decl, eot = solar_terms(t)
    utc_h = t.hour + t.minute / 60 + t.second / 3600
    ha = np.radians(15.0 * (np.mod(utc_h + lon / 15.0 + eot / 60.0, 24.0) - 12.0))
    la = np.radians(lat)
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(decl) * np.cos(la))) + 180.0
    return np.mod(az, 360.0)


def view_angles(lat, lon, sat_lon):
    """View zenith and azimuth (deg, azimuth clockwise from north, ground -> satellite) for a GEO satellite."""
    from geosat_geometry import SAT_ALT_KM, geodetic_to_ecef
    g = geodetic_to_ecef(lat, lon, 0.0)
    sat = geodetic_to_ecef(np.zeros(1), np.array([sat_lon]), SAT_ALT_KM).reshape(-1)
    la, lo = np.radians(lat), np.radians(lon)
    up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], -1)
    north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
    v = sat - g
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    vza = np.degrees(np.arccos(np.clip((v * up).sum(-1), -1, 1)))
    vaa = np.mod(np.degrees(np.arctan2((v * east).sum(-1), (v * north).sum(-1))), 360.0)
    return vza.astype(np.float32), vaa.astype(np.float32)


def _init():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def c02_key(acm_key):
    """Band-2 L1b key of the same full-disk scan as an ACMF key (same start time to the minute), else nearest <= 6 min."""
    t = key_time(acm_key)
    keys = TX.list_hour(t.replace(minute=0, second=0, microsecond=0))
    if not keys:
        return None
    k = min(keys, key=lambda k: abs((key_time(k) - t).total_seconds()))
    return k if abs((key_time(k) - t).total_seconds()) <= 360 else None


def scan_job(item):
    hi, key = item
    from abi_clear_footprints import local_time_and_sza
    paths = []
    try:
        t0 = time.time()
        t = AF.scan_mid(key)
        tn = t.replace(tzinfo=None)
        LA, LO, land = G["LA"], G["LO"], G["land"]
        _, sza = local_time_and_sza(t, LA, LO)
        utc_h = tn.hour + tn.minute / 60 + tn.second / 3600
        lst = np.mod(utc_h + LO / 15.0, 24.0)
        m = land & (sza < 80)
        r, c, ok = G["rc"]
        m &= ok
        if not m.any():
            return hi, None
        path = AF.download(key, G["tmp"])
        paths.append(path)
        acm, dqf = G["crop"].read(path)
        os.remove(path)
        F = AF.sample(AF.fields(acm, dqf), r[m], c[m], np.ones(m.sum(), bool))
        del acm, dqf
        n = int(m.sum())
        cosz = np.cos(np.radians(sza[m]))
        X = {k: v[m] for k, v in G["static"].items()}
        X.update(F, sza=sza[m], cos_sza=cosz, lst=lst[m], month=np.full(n, tn.month, np.float32), glint=np.zeros(n),
                 land_min=100.0 - X["modis_water_pct"])
        for b in ("b2", "b6", "b7"):
            X[f"sig_{b}"] = X[f"alb_bsa_{b}"] * cosz
        X["sig_b7_min"], X["sig_b6_min"] = X["sig_b7"], X["sig_b6"]
        X["alb_bsa_b7_min"], X["alb_quality_max"] = X["alb_bsa_b7"], X["alb_quality"]
        X["goes19"] = np.full(n, 1.0 if "_G19_" in key else 0.0)
        lat_m, lon_m = LA[m], LO[m]
        if G["need_c02"]:
            k2 = c02_key(key)
            if k2 is None:
                print(f"  {os.path.basename(key)}: no band-2 scan, texture models skipped", flush=True)
            else:
                p2 = os.path.join(G["tmp"], f"{os.getpid()}_{os.path.basename(k2)}")
                paths.append(p2)
                with open(p2, "wb") as f:
                    f.write(_get(f"{BUCKET.format(sat=AF.sat_of_key(k2))}/{k2}"))
                tex = {}
                for s in range(0, n, TEX_BLOCK):  # cells are in grid (row-major) order: blocks are spatially compact
                    sl = slice(s, s + TEX_BLOCK)
                    f2, _ = TX.scan_texture(k2, lat_m[sl], lon_m[sl], cosz[sl], path=p2)
                    for k, v in f2.items():
                        tex.setdefault(k, np.full(n, np.nan, np.float32))[sl] = v
                os.remove(p2)
                X.update(tex)
        if G["need_m2"]:
            from m2_features import add_merra2
            secs = (t - TAI93).total_seconds()
            M = add_merra2(pd.DataFrame(dict(lat=lat_m, lon=lon_m)), np.full(n, secs), verbose=False)
            X.update({k: M[k].to_numpy(np.float32) for k in M if k.startswith("m2_")})
        out = {}
        for name, d in G["models"].items():
            miss = [f for f in d["features"] if f not in X]
            if miss:
                continue
            p = d["model"].predict_proba(np.column_stack([np.asarray(X[f], np.float32) for f in d["features"]]))[:, 1]
            out[f"p_{name}"] = np.where(np.isfinite(p), np.rint(p * 250), 255).astype(np.uint8)
        a6 = F["abi6_clear"]
        out["abi6_clear"] = np.where(np.isfinite(a6), a6, 255).astype(np.uint8)
        if G["save_features"]:
            out["sza"] = sza[m].astype(np.float16)
            out["saa"] = solar_azimuth(tn, lat_m, lon_m).astype(np.float16)
            X["abi6_clear"] = a6
            for k, v in X.items():
                if k.startswith(DYN_PREFIX) or k in ("lst", "abi6_clear"):
                    out[f"f_{k}"] = np.asarray(v, np.float16)
        else:
            out["sza"] = np.rint(sza[m]).astype(np.uint8)
        print(f"  {tn:%H:%M} {n:,} cells, {sum(k.startswith('p_') for k in out)} models, texture "
              f"{'yes' if G['need_c02'] and 'c02_mean_b15' in X else 'no'} ({time.time() - t0:.0f} s)", flush=True)
        return hi, dict(idx=np.flatnonzero(m.ravel()), time=np.datetime64(tn, "s"), **out)
    except Exception as e:  # noqa: BLE001
        print(f"  scan {os.path.basename(key)} failed: {e!r}", flush=True)
        return hi, None
    finally:
        for p in paths:
            if os.path.exists(p):
                os.remove(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--utc", default="9,24", help="first,last+1 UTC hour")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results/clouds/geocarb_hourly"))
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--max-hours", type=int, default=0, help="testing: only the first N hours")
    ap.add_argument("--save-features", action="store_true", help="also store all model inputs and full geometry")
    ap.add_argument("--every-scan", action="store_true",
                    help="every ACMF full-disk scan of each hour (10 min), not just the first; writes scans_<date>.nc")
    ap.add_argument("--albedo-max-days", type=int, default=16,
                    help="with no MCD43C3 sample this close, use the same month/day of 2022")
    a = ap.parse_args()
    T0 = time.time()
    day = datetime.fromisoformat(a.date)
    os.makedirs(a.out_dir, exist_ok=True)
    modis = Modis(day)
    if modis.albedo_dt > a.albedo_max_days:
        modis = Modis(day.replace(year=2022, day=min(day.day, 28 if day.month == 2 else day.day)))
        modis.albedo_date += f" (same day of 2022; no sample within {a.albedo_max_days} d of {a.date})"
    nla, nlo = modis.shape
    lat = modis.lat0 + 0.05 * np.arange(nla)
    lon = modis.lon0 + 0.05 * np.arange(nlo)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    land = modis.lc["water"] < 10
    static = {f"modis_{v}_pct": modis.lc[v] for v in ("ebf", "forest", "water")}
    static.update({f"alb_{v}": modis.raw[v] for v in ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b7", "snow_pct")})
    static["alb_quality"] = modis.raw["quality"]
    h0, h1 = map(int, a.utc.split(","))
    hours = []
    for h in range(h0, h1):
        th = day.replace(tzinfo=timezone.utc) + timedelta(hours=h)
        ks = [k for k in AF.list_hour(th) if key_time(k).hour == th.hour and key_time(k).date() == day.date()]
        if ks and a.every_scan:
            hours += [(h, k) for k in sorted(ks, key=key_time)]
        elif ks:
            hours.append((h, min(ks, key=key_time)))  # first scan of the hour
        else:
            print(f"  no ACMF scan in hour {h:02d}", flush=True)
    if a.max_hours:
        hours = hours[: a.max_hours]
    tmp = tempfile.mkdtemp(dir=a.tmp)
    p0 = AF.download(hours[len(hours) // 2][1], tmp)
    crop = AF.Crop(p0, BOX)
    os.remove(p0)
    models = {}
    for t in a.models.split(","):
        f = os.path.join(REPO, "results/clouds/models", f"window_inst_{t}.joblib")
        if os.path.exists(f):
            models[t] = joblib.load(f)
        else:
            print(f"  WARNING: model {t} not found, skipped", flush=True)
    feats = {f for d in models.values() for f in d["features"]}
    G.update(LA=LA, LO=LO, land=land, tmp=tmp, crop=crop, rc=[x.reshape(LA.shape) for x in crop.locate(LA, LO)],
             static=static, models=models, need_c02=any(f.startswith("c02_") for f in feats),
             need_m2=any(f.startswith("m2_") for f in feats), save_features=a.save_features)
    print(f"{a.date}: {len(hours)} hourly scans, {land.sum():,} land cells, {len(models)} models "
          f"(texture {G['need_c02']}, MERRA-2 {G['need_m2']}) ({time.time() - T0:.0f} s)", flush=True)

    nt = len(hours)
    names = [f"p_{k}" for k in models] + ["abi6_clear", "sza"]
    arr = {k: np.full((nt, nla * nlo), 255, np.uint8) for k in names}
    if a.save_features:
        fnames = ["saa"] + sorted({f"f_{f}" for f in feats if f.startswith(DYN_PREFIX)} | {"f_lst", "f_abi6_clear"})
        arr["sza"] = np.full((nt, nla * nlo), np.nan, np.float16)
        arr.update({k: np.full((nt, nla * nlo), np.nan, np.float16) for k in fnames})
        names += fnames
    times = np.array([np.datetime64(AF.scan_mid(k).replace(tzinfo=None), "s") for _, k in hours])
    got = np.zeros(nt, bool)
    with mp.get_context("fork").Pool(min(a.workers, nt), initializer=_init) as pool:
        for ti, o in pool.imap_unordered(scan_job, list(enumerate(k for _, k in hours))):
            if o is None:
                continue
            got[ti] = True
            for k in names:
                if k in o:
                    arr[k][ti, o["idx"]] = o[k]
    os.rmdir(tmp)
    ds = xr.Dataset(coords=dict(time=times, lat=lat.astype(np.float32), lon=lon.astype(np.float32)))
    enc = {}
    for k in names:
        ds[k] = (("time", "lat", "lon"), arr[k].reshape(nt, nla, nlo))
        enc[k] = {"zlib": True, "complevel": 4, "_FillValue": 255, "chunksizes": (1, nla, nlo)}
        if arr[k].dtype == np.float16:  # netCDF has no float16: float32 holding float16 values (zero low bits, so
            ds[k] = ds[k].astype(np.float32)  # shuffle + zlib compress them away); NaN = no data
            enc[k] = {"zlib": True, "complevel": 4, "shuffle": True, "chunksizes": (1, nla, nlo), "dtype": "f4"}
        if k.startswith("p_"):
            enc[k].update(scale_factor=1 / 250, dtype="uint8")
            ds[k].attrs.update(long_name=f"P(clear), model window_inst_{k[2:]}")
    ds["scan_ok"] = ("time", got)
    ds["land"] = (("lat", "lon"), land)
    ds["ebf_pct"] = (("lat", "lon"), modis.lc["ebf"].astype(np.float32))
    z2 = {"zlib": True, "complevel": 4, "shuffle": True}
    enc.update(land=z2, ebf_pct=z2)
    if a.save_features:
        for v in ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b7", "snow_pct", "quality"):
            ds[f"alb_{v}"] = (("lat", "lon"), modis.raw[v].astype(np.float16).astype(np.float32))
            enc[f"alb_{v}"] = z2
        ds.attrs.update(albedo_date=modis.albedo_date, static_file="../static_grid.nc",
                        features="f_*: model inputs at float16 precision, see script docstring")
        # day-independent fields (land cover, view geometry) once per record, next to the year folders
        st = os.path.join(os.path.dirname(os.path.abspath(a.out_dir)), "static_grid.nc")
        if not os.path.exists(st):
            S = xr.Dataset(coords=dict(lat=lat.astype(np.float32), lon=lon.astype(np.float32)))
            S["land"] = (("lat", "lon"), land)
            for v in ("ebf", "forest", "water"):
                S[f"{v}_pct"] = (("lat", "lon"), modis.lc[v].astype(np.float32))
            for tag, slon in (("goes", 75.2), ("85w", 85.0)):
                vza, vaa = view_angles(LA, LO, -slon)
                S[f"vza_{tag}"], S[f"vaa_{tag}"] = (("lat", "lon"), vza), (("lat", "lon"), vaa)
            S.attrs.update(note="vza/vaa: view zenith/azimuth (deg, azimuth clockwise from north, ground to satellite) "
                                "from GOES-East (75.2 W, the ABI view) and the GeoCarb slot (85 W); MODIS MCD12C1 2022",
                           script=os.path.relpath(__file__, REPO))
            tmp_st = f"{st}.{os.getpid()}.part"
            S.to_netcdf(tmp_st, encoding={k: z2 for k in S.data_vars})
            os.replace(tmp_st, st)
    ds.attrs.update(date=a.date, models=",".join(models), footprint_deg=0.05, script=os.path.relpath(__file__, REPO),
                    note=("every" if a.every_scan else "first") + " ABI full-disk scan of each UTC hour; time = scan midpoint")
    out = os.path.join(a.out_dir, f"{'scans' if a.every_scan else 'hourly'}_{a.date}.nc")
    # p_* are stored already scaled (uint8 = P*250): write raw integers, let readers apply scale_factor
    for k in names:
        if k.startswith("p_"):
            ds[k] = ds[k].astype(np.float32) / 250
            ds[k] = ds[k].where(arr[k].reshape(nt, nla, nlo) != 255)
    ds.to_netcdf(out + ".part", encoding=enc)
    os.replace(out + ".part", out)
    print(f"wrote {out}: {got.sum()}/{nt} scans ({time.time() - T0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
