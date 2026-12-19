#!/usr/bin/env python
"""Model and raw-ABI clear fractions at the Frankenberg et al. (2024) Sentinel-2 sites near 10:30 local solar time.

One month per call. Sites: the 1 deg grid points of the authors' public per-scene files
(results/clouds/frankenberg_s2/S2_<lat>_<lon>.csv, 2,255 points in the GeoCarb box). For every day and site, the ABI
full-disk scan whose midpoint is nearest 10:30 local solar time (lst = UTC + lon / 15) is taken from one candidate
scan per UTC hour 12-16 (the scan starting nearest hh:<--scan-minute>; |dt| <= ~35 min), so every site is seen at the
Sentinel-2 overpass time of day. All 0.05 deg land cells (MODIS water < 10 %, SZA < 80) within +-<--half-width> deg of
the site get the features of geocarb_hourly_grid.py (ABI clear-sky mask fields, band-2 texture, MODIS land cover,
geometry, goes19) and every requested model is applied; per site the mean over its cells is stored.

Albedo: MODIS MCD43C3 is on disk for Dec 2021-2024 only, so every date uses the albedo of the same month and day in
2022 (Modis(day_in_2022)). Both periods therefore see identical surfaces and differ only in clouds.

GOES-16 ABI-L2-ACMF is on the NOAA AWS archive from 2019-12-02, but until 2021-11-29 the files hold only the binary
mask (BCM); the 4-level ACM the models use starts 2021-11-30. Earlier days are skipped.

Output results/clouds/s2_sites/abi_sites_<YYYY-MM>.nc, dims (date, site):
  p_<model>     mean model P(clear) over the site's cells (float32, NaN = no data)
  abi2_clear    fraction of cells whose ABI pixel is clear (ACM 0), ~2 km strict
  abi6_clear    fraction of cells with a 3 x 3 all-clear, good-quality ABI block, ~6 km strict
  n_cells       cells with a prediction; scan_time, dt_min (scan midpoint - 10:30 LST, minutes)
  site_lat, site_lon
"""
from __future__ import annotations

import argparse
import calendar
import glob
import multiprocessing as mp
import os
import re
import sys
import tempfile
import time
import warnings
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import abi_c02_texture as TX  # noqa: E402
import abi_inst_features as AF  # noqa: E402
from abi_clear_footprints import BUCKET, _get, key_time, local_time_and_sza  # noqa: E402
from geocarb_clear_snr_grid import BOX, Modis  # noqa: E402
from geocarb_hourly_grid import c02_key  # noqa: E402

ACMF_FROM = datetime(2021, 11, 30, tzinfo=timezone.utc)  # first day with the 4-level ACM
SIZES = ["", "_2x2", "_1x2", "_1x1"]  # ~7, 4, 3, 2 km
BASE = ["abp12", "clear12", "qf0_all"] + [f"{t}{z}" for z in SIZES[1:] for t in ("abp_all", "clear_all", "qf0_all")]
DEFAULT_MODELS = [f"{m}_c02" for m in BASE]
G = {}


def _init():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def load_sites():
    sites = []
    for f in glob.glob(os.path.join(REPO, "results/clouds/frankenberg_s2/S2_*_*.csv")):
        m = re.match(r"S2_(-?[\d.]+)_(-?[\d.]+)\.csv", os.path.basename(f))
        la, lo = float(m.group(1)), float(m.group(2))
        if BOX[0] <= la < BOX[1] and BOX[2] <= lo < BOX[3]:
            sites.append((la, lo))
    sites.sort()
    return np.array(sites)


def scan_job(item):
    """One ABI scan: features and model P at the cells of the sites assigned to it."""
    key, cells = item
    paths = []
    try:
        t0 = time.time()
        t = AF.scan_mid(key)
        tn = t.replace(tzinfo=None)
        LA, LO = G["LA"].ravel()[cells], G["LO"].ravel()[cells]
        _, sza = local_time_and_sza(t, LA, LO)
        r, c, ok = (x.ravel()[cells] for x in G["rc"])
        m = (sza < 80) & ok
        if not m.any():
            return key, None
        path = AF.download(key, G["tmp"])
        paths.append(path)
        acm, dqf = G["crop"].read(path)
        os.remove(path)
        F = AF.sample(AF.fields(acm, dqf), r[m], c[m], np.ones(m.sum(), bool))
        del acm, dqf
        n = int(m.sum())
        utc_h = tn.hour + tn.minute / 60 + tn.second / 3600
        cosz = np.cos(np.radians(sza[m]))
        X = {k: v.ravel()[cells][m] for k, v in G["static"].items()}
        X.update(F, sza=sza[m], cos_sza=cosz, lst=np.mod(utc_h + LO[m] / 15.0, 24.0),
                 month=np.full(n, tn.month, np.float32), glint=np.zeros(n), land_min=100.0 - X["modis_water_pct"])
        for b in ("b2", "b6", "b7"):
            X[f"sig_{b}"] = X[f"alb_bsa_{b}"] * cosz
        X["sig_b7_min"], X["sig_b6_min"] = X["sig_b7"], X["sig_b6"]
        X["alb_bsa_b7_min"], X["alb_quality_max"] = X["alb_bsa_b7"], X["alb_quality"]
        X["goes19"] = np.full(n, 1.0 if "_G19_" in key else 0.0)
        if G["need_c02"]:
            k2 = c02_key(key)
            if k2 is not None:
                p2 = os.path.join(G["tmp"], f"{os.getpid()}_{os.path.basename(k2)}")
                paths.append(p2)
                with open(p2, "wb") as f:
                    f.write(_get(f"{BUCKET.format(sat=AF.sat_of_key(k2))}/{k2}"))
                tex, _ = TX.scan_texture(k2, LA[m], LO[m], cosz, path=p2)
                os.remove(p2)
                X.update(tex)
            else:
                print(f"  {os.path.basename(key)}: no band-2 scan, texture models skipped", flush=True)
        out = {}
        for name, d in G["models"].items():
            if any(f not in X for f in d["features"]):
                continue
            out[f"p_{name}"] = d["model"].predict_proba(
                np.column_stack([np.asarray(X[f], np.float32) for f in d["features"]]))[:, 1].astype(np.float32)
        if G.get("save_features"):   # the model inputs themselves, prefixed f_ (abi_cell_pixels.py --save-features)
            for f in sorted({f for d in G["models"].values() for f in d["features"]}):
                if f in X:
                    out[f"f_{f}"] = np.asarray(X[f], np.float32)
        out["abi6_clear"] = F["abi6_clear"]
        acm_c = F["inst_acm_c"]
        out["abi2_clear"] = np.where(np.isfinite(acm_c), (acm_c == 0).astype(np.float32), np.nan)
        print(f"  {tn:%Y-%m-%d %H:%M} {n:,} cells, {sum(k.startswith('p_') for k in out)} models ({time.time() - t0:.0f} s)", flush=True)
        return key, dict(cells=cells[m], **out)
    except Exception as e:  # noqa: BLE001
        print(f"  scan {os.path.basename(key)} failed: {e!r}", flush=True)
        return key, None
    finally:
        for p in paths:
            if os.path.exists(p):
                os.remove(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--days", default="", help="testing: first,last day of month")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--half-width", type=float, default=0.25, help="site box half width (deg)")
    ap.add_argument("--target-lst", type=float, default=10.5)
    ap.add_argument("--scan-minute", type=int, default=25, help="candidate scan per hour starts nearest hh:MM")
    ap.add_argument("--utc", default="12,17", help="candidate UTC hours first,last+1")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results/clouds/s2_sites"))
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    a = ap.parse_args()
    T0 = time.time()
    y, mo = map(int, a.month.split("-"))
    nd = calendar.monthrange(y, mo)[1]
    d0, d1 = (map(int, a.days.split(",")) if a.days else (1, nd))
    days = [datetime(y, mo, d, tzinfo=timezone.utc) for d in range(d0, d1 + 1)]
    days = [d for d in days if d + timedelta(days=1) > ACMF_FROM]
    os.makedirs(a.out_dir, exist_ok=True)

    sites = load_sites()
    ns = len(sites)
    models = {}
    for t in a.models.split(","):
        f = os.path.join(REPO, "results/clouds/models", f"window_inst_{t}.joblib")
        if os.path.exists(f):
            models[t] = joblib.load(f)
        else:
            print(f"  WARNING: model {t} not found, skipped", flush=True)
    names = [f"p_{k}" for k in models] + ["abi2_clear", "abi6_clear"]
    feats = {f for d in models.values() for f in d["features"]}

    tmp = tempfile.mkdtemp(dir=a.tmp)
    res = {k: np.full((len(days), ns), np.nan, np.float32) for k in names}
    ncell = np.zeros((len(days), ns), np.int16)
    stime = np.full((len(days), ns), np.datetime64("NaT"), "datetime64[s]")
    dtmin = np.full((len(days), ns), np.nan, np.float32)
    crop = None
    for di, day in enumerate(days):
        td = time.time()
        d22 = datetime(2022, mo, min(day.day, 28 if mo == 2 else day.day))
        modis = Modis(d22)
        if crop is None or "LA" not in G:
            nla, nlo = modis.shape
            lat = modis.lat0 + 0.05 * np.arange(nla)
            lon = modis.lon0 + 0.05 * np.arange(nlo)
            LA, LO = np.meshgrid(lat, lon, indexing="ij")
            land = (modis.lc["water"] < 10).ravel()
            # cells of each site (flat grid indices), land only
            site_cells = []
            for la, lo in sites:
                i = np.flatnonzero((np.abs(lat - la) < a.half_width + 1e-6))
                j = np.flatnonzero((np.abs(lon - lo) < a.half_width + 1e-6))
                idx = (i[:, None] * nlo + j[None, :]).ravel()
                site_cells.append(idx[land[idx]])
        static = {f"modis_{v}_pct": modis.lc[v] for v in ("ebf", "forest", "water")}
        static.update({f"alb_{v}": modis.raw[v] for v in ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b7", "snow_pct")})
        static["alb_quality"] = modis.raw["quality"]
        # candidate scans: one per UTC hour
        h0, h1 = map(int, a.utc.split(","))
        cands = []
        for h in range(h0, h1):
            th = day + timedelta(hours=h)
            ks = [k for k in AF.list_hour(th) if key_time(k).hour == h and key_time(k).date() == day.date()]
            if ks:
                want = th + timedelta(minutes=a.scan_minute)
                cands.append(min(ks, key=lambda k: abs((key_time(k) - want).total_seconds())))
        if not cands:
            print(f"{day:%Y-%m-%d}: no ACMF scans", flush=True)
            continue
        mids = np.array([AF.scan_mid(k).timestamp() for k in cands])
        target = np.array([(day + timedelta(hours=a.target_lst - lo / 15.0)).timestamp() for _, lo in sites])
        pick = np.argmin(np.abs(target[:, None] - mids[None, :]), axis=1)
        if crop is None:
            p0 = AF.download(cands[0], tmp)
            crop = AF.Crop(p0, BOX)
            os.remove(p0)
            G["rc"] = [x.reshape(LA.shape) for x in crop.locate(LA, LO)]
        cell_site = {}
        jobs = []
        for ci, k in enumerate(cands):
            ss = np.flatnonzero(pick == ci)
            if not len(ss):
                continue
            cells = np.unique(np.concatenate([site_cells[s] for s in ss]))
            jobs.append((k, cells))
            for s in ss:
                cell_site[s] = ci
        G.update(LA=LA, LO=LO, tmp=tmp, crop=crop, static=static, models=models,
                 need_c02=any(f.startswith("c02_") for f in feats))
        vals = {}
        with mp.get_context("fork").Pool(min(a.workers, len(jobs)), initializer=_init) as pool:
            for k, o in pool.imap_unordered(scan_job, jobs):
                if o is not None:
                    vals[k] = o
        for s in range(ns):
            k = cands[pick[s]]
            o = vals.get(k)
            stime[di, s] = np.datetime64(AF.scan_mid(k).replace(tzinfo=None), "s")
            dtmin[di, s] = (mids[pick[s]] - target[s]) / 60.0
            if o is None or not len(site_cells[s]):
                continue
            w = np.isin(o["cells"], site_cells[s])
            if not w.any():
                continue
            ncell[di, s] = int(w.sum())
            for nm in names:
                if nm in o:
                    res[nm][di, s] = np.nanmean(o[nm][w])
        print(f"{day:%Y-%m-%d}: {len(jobs)} scans, {(ncell[di] > 0).sum()} sites ({time.time() - td:.0f} s)",
              flush=True)
    os.rmdir(tmp)
    ds = xr.Dataset(coords=dict(date=np.array([np.datetime64(d.replace(tzinfo=None), "D") for d in days]),
                                site=np.arange(ns)))
    ds["site_lat"] = ("site", sites[:, 0].astype(np.float32))
    ds["site_lon"] = ("site", sites[:, 1].astype(np.float32))
    for nm in names:
        ds[nm] = (("date", "site"), res[nm])
    ds["n_cells"] = (("date", "site"), ncell)
    ds["scan_time"] = (("date", "site"), stime)
    ds["dt_min"] = (("date", "site"), dtmin)
    ds.attrs.update(month=a.month, models=",".join(models), half_width_deg=a.half_width, target_lst=a.target_lst,
                    albedo="MODIS MCD43C3 of the same month/day in 2022", script=os.path.relpath(__file__, REPO))
    out = os.path.join(a.out_dir, f"abi_sites_{a.month}{'_test' if a.days else ''}.nc")
    enc = {v: dict(zlib=True, complevel=4) for v in ds.data_vars if v != "scan_time"}
    ds.to_netcdf(out + ".part", encoding=enc)
    os.replace(out + ".part", out)
    print(f"wrote {out} ({time.time() - T0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
