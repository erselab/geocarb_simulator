#!/usr/bin/env python
"""Hourly model and raw-ABI clear fractions over whole 1 deg cells, for the revisit test of Frankenberg et al. (2024).

Frankenberg et al. argue from 5-day Sentinel-2 scenes at ~10:30 local time that more frequent revisits would not
shorten the long data-free periods in the Amazon. This script supplies the daily and sub-daily sampling needed to test
that: for every day of one month and every UTC hour (--utc), the ABI full-disk clear-sky-mask scan starting nearest
hh:<--scan-minute> is used, and every land cell (MODIS water < 10 %, SZA < 80) of a 0.05 deg grid thinned by
--stride inside each 1 deg cell gets the features and model P(clear) of abi_s2_sites.py (same scan_job). Per cell and
hour the mean over its grid cells is stored.

Cells follow the Frankenberg naming: S2_<lat>_<lon> is the 1 deg cell [lon, lon+1] x [lat, lat+1] (south-west
corner). Default set: their sites inside --region (lat0,lat1,lon0,lon1 of the corners), plus the OCO-3 cells of
results/clouds/csplus/oco3_cells_2022_sw.csv and the Cloud Score+ validation cells. --cells-csv replaces that set
(use a separate --out-dir so the default files are not overwritten).

Albedo: MODIS MCD43C3 of the same month and day in 2022 (as abi_s2_sites.py).

Output results/clouds/cell_hours/abi_cell_hours_<YYYY-MM>.nc, dims (date, hour, cell):
  p_<model>    mean model P(clear) over the cell's grid points (float32, NaN = no data or SZA >= 80)
  abi2_clear   fraction of grid points whose ABI pixel is clear (ACM 0)
  abi6_clear   fraction with a 3 x 3 all-clear good-quality ABI block
  n_pts        grid points with a prediction; lst: mean local solar time (h); scan_time (date, hour)
  cell_lat, cell_lon (south-west corners)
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
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import abi_inst_features as AF  # noqa: E402
import abi_s2_sites as S2S  # noqa: E402
from abi_clear_footprints import key_time  # noqa: E402
from geocarb_clear_snr_grid import BOX, Modis  # noqa: E402

DEFAULT_MODELS = ["qf0_all_1x1_c02", "clear_all_1x1_c02", "abp_all_1x1_c02", "qf0_all_c02"]
VAL_CELLS = [(-12, -54), (-6, -53), (-2, -60), (1, -62), (2, -54), (3, -57), (5, -54), (7, -59), (-15, -67),
             (-7, -65), (-3, -63), (2, -67), (-3, -62), (-8, -72), (2, -59)]


def load_cells(region, cells_csv=None):
    if cells_csv:  # only these cells (lat, lon south-west corners), e.g. results/clouds/csplus/atlantic_forest_cells.csv
        cells = {(float(r.lat), float(r.lon)) for r in pd.read_csv(cells_csv).itertuples()}
        return np.array(sorted(c for c in cells if BOX[0] <= c[0] and c[0] + 1 <= BOX[1] and BOX[2] <= c[1] and c[1] + 1 <= BOX[3]))
    la0, la1, lo0, lo1 = region
    cells = set()
    for f in glob.glob(os.path.join(REPO, "results/clouds/frankenberg_s2/S2_*_*.csv")):
        m = re.match(r"S2_(-?[\d.]+)_(-?[\d.]+)\.csv", os.path.basename(f))
        la, lo = float(m.group(1)), float(m.group(2))
        if la0 <= la < la1 and lo0 <= lo < lo1:
            cells.add((la, lo))
    oco = os.path.join(REPO, "results/clouds/csplus/oco3_cells_2022_sw.csv")
    if os.path.exists(oco):
        cells |= {(float(r.lat), float(r.lon)) for r in pd.read_csv(oco).itertuples()}
    cells |= {(float(a), float(b)) for a, b in VAL_CELLS}
    cells = {c for c in cells if BOX[0] <= c[0] and c[0] + 1 <= BOX[1] and BOX[2] <= c[1] and c[1] + 1 <= BOX[3]}
    return np.array(sorted(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--days", default="", help="testing: first,last day of month")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--region", default="-15,5,-75,-50", help="Frankenberg cell corners lat0,lat1,lon0,lon1")
    ap.add_argument("--cells-csv", help="use only the cells in this CSV (lat, lon) instead of the default set")
    ap.add_argument("--stride", type=int, default=2, help="use every n-th 0.05 deg grid point in lat and lon")
    ap.add_argument("--utc", default="10,23", help="UTC hours first,last+1")
    ap.add_argument("--scan-minute", type=int, default=0, help="scan per hour starts nearest hh:MM")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results/clouds/cell_hours"))
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    a = ap.parse_args()
    T0 = time.time()
    y, mo = map(int, a.month.split("-"))
    nd = calendar.monthrange(y, mo)[1]
    d0, d1 = (map(int, a.days.split(",")) if a.days else (1, nd))
    days = [datetime(y, mo, d, tzinfo=timezone.utc) for d in range(d0, d1 + 1)]
    days = [d for d in days if d + timedelta(days=1) > S2S.ACMF_FROM]
    h0, h1 = map(int, a.utc.split(","))
    hours = list(range(h0, h1))
    os.makedirs(a.out_dir, exist_ok=True)

    cells = load_cells(tuple(map(float, a.region.split(","))), a.cells_csv)
    nc = len(cells)
    models = {}
    for t in a.models.split(","):
        f = os.path.join(REPO, "results/clouds/models", f"window_inst_{t}.joblib")
        if os.path.exists(f):
            models[t] = joblib.load(f)
        else:
            print(f"  WARNING: model {t} not found, skipped", flush=True)
    names = [f"p_{k}" for k in models] + ["abi2_clear", "abi6_clear"]
    feats = {f for d in models.values() for f in d["features"]}
    print(f"{a.month}: {nc} cells, {len(hours)} hours/day, models {list(models)}", flush=True)

    G = S2S.G
    tmp = tempfile.mkdtemp(dir=a.tmp)
    shp = (len(days), len(hours), nc)
    res = {k: np.full(shp, np.nan, np.float32) for k in names}
    npts = np.zeros(shp, np.int16)
    lstm = np.full(shp, np.nan, np.float32)
    stime = np.full(shp[:2], np.datetime64("NaT"), "datetime64[s]")
    crop = None
    for di, day in enumerate(days):
        td = time.time()
        modis = Modis(datetime(2022, mo, min(day.day, 28 if mo == 2 else day.day)))
        if crop is None:
            nla, nlo = modis.shape
            lat = modis.lat0 + 0.05 * np.arange(nla)
            lon = modis.lon0 + 0.05 * np.arange(nlo)
            LA, LO = np.meshgrid(lat, lon, indexing="ij")
            land = (modis.lc["water"] < 10).ravel()
            cell_pts = []
            for la, lo in cells:  # grid-point centres inside the cell, thinned
                i = np.flatnonzero((lat > la) & (lat < la + 1))[::a.stride]
                j = np.flatnonzero((lon > lo) & (lon < lo + 1))[::a.stride]
                idx = (i[:, None] * nlo + j[None, :]).ravel()
                cell_pts.append(idx[land[idx]])
            allpts = np.unique(np.concatenate(cell_pts))
            owner = np.full(LA.size, -1, np.int32)
            for ci, idx in enumerate(cell_pts):
                owner[idx] = ci
        static = {f"modis_{v}_pct": modis.lc[v] for v in ("ebf", "forest", "water")}
        static.update({f"alb_{v}": modis.raw[v] for v in ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b7", "snow_pct")})
        static["alb_quality"] = modis.raw["quality"]
        jobs, jh = [], []
        for hi, h in enumerate(hours):
            th = day + timedelta(hours=h)
            ks = [k for k in AF.list_hour(th) if key_time(k).hour == h and key_time(k).date() == day.date()]
            if not ks:
                continue
            want = th + timedelta(minutes=a.scan_minute)
            k = min(ks, key=lambda k: abs((key_time(k) - want).total_seconds()))
            jobs.append((k, allpts))
            jh.append(hi)
            stime[di, hi] = np.datetime64(AF.scan_mid(k).replace(tzinfo=None), "s")
        if not jobs:
            print(f"{day:%Y-%m-%d}: no ACMF scans", flush=True)
            continue
        if crop is None:
            p0 = AF.download(jobs[0][0], tmp)
            crop = AF.Crop(p0, BOX)
            os.remove(p0)
            G["rc"] = [x.reshape(LA.shape) for x in crop.locate(LA, LO)]
        G.update(LA=LA, LO=LO, tmp=tmp, crop=crop, static=static, models=models,
                 need_c02=any(f.startswith("c02_") for f in feats))
        khour = {k: hi for (k, _), hi in zip(jobs, jh)}
        with mp.get_context("fork").Pool(min(a.workers, len(jobs)), initializer=S2S._init) as pool:
            for k, o in pool.imap_unordered(S2S.scan_job, jobs):
                if o is None:
                    continue
                hi = khour[k]
                own = owner[o["cells"]]
                cnt = np.bincount(own, minlength=nc)
                npts[di, hi] = cnt
                ok = cnt > 0
                utc_h = (stime[di, hi].astype("datetime64[s]").astype(object))
                uh = utc_h.hour + utc_h.minute / 60
                lst = np.mod(uh + LO.ravel()[o["cells"]] / 15.0, 24.0)
                lstm[di, hi, ok] = (np.bincount(own, weights=lst, minlength=nc)[ok] / cnt[ok])
                for nm in names:
                    if nm not in o:
                        continue
                    v = o[nm].astype(np.float64)
                    f = np.isfinite(v)
                    c = np.bincount(own[f], minlength=nc)
                    s = np.bincount(own[f], weights=v[f], minlength=nc)
                    res[nm][di, hi, c > 0] = (s[c > 0] / c[c > 0]).astype(np.float32)
        print(f"{day:%Y-%m-%d}: {len(jobs)} scans ({time.time() - td:.0f} s)", flush=True)
    os.rmdir(tmp)
    ds = xr.Dataset(coords=dict(date=np.array([np.datetime64(d.replace(tzinfo=None), "D") for d in days]),
                                hour=np.array(hours, np.int16), cell=np.arange(nc)))
    ds["cell_lat"] = ("cell", cells[:, 0].astype(np.float32))
    ds["cell_lon"] = ("cell", cells[:, 1].astype(np.float32))
    dims = ("date", "hour", "cell")
    for nm in names:
        ds[nm] = (dims, res[nm])
    ds["n_pts"] = (dims, npts)
    ds["lst"] = (dims, lstm)
    ds["scan_time"] = (("date", "hour"), stime)
    ds.hour.attrs["long_name"] = "UTC hour of the scan start"
    ds.attrs.update(month=a.month, models=",".join(models), stride=a.stride, scan_minute=a.scan_minute,
                    cells="Frankenberg S2_<lat>_<lon> naming: south-west corner of the 1 deg cell",
                    albedo="MODIS MCD43C3 of the same month/day in 2022", script=os.path.relpath(__file__, REPO))
    out = os.path.join(a.out_dir, f"abi_cell_hours_{a.month}{'_test' if a.days else ''}.nc")
    enc = {v: dict(zlib=True, complevel=4) for v in ds.data_vars if v != "scan_time"}
    ds.to_netcdf(out + ".part", encoding=enc)
    os.replace(out + ".part", out)
    print(f"wrote {out} ({time.time() - T0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
