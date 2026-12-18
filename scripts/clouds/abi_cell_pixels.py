#!/usr/bin/env python
"""ABI cloud-model maps inside single 1 deg cells at a Sentinel-2 overpass, for side-by-side comparison with Cloud Score+.

For each case (cell south-west corner lat, lon and a date) the ABI full-disk clear-sky-mask scan nearest the
Sentinel-2 overpass (10:30 local solar time at the cell centre, or --utc-time) is used, and every land point of the
0.05 deg grid inside the cell (no thinning, unlike abi_cell_hours.py) gets the features and model P(clear) of
abi_s2_sites.py. The output is one small CSV with a row per grid point, to plot next to the Sentinel-2 layers
(notebooks/csplus_cell_compare.ipynb).

Columns: case, cell_lat, cell_lon, date, scan_mid (UTC), lat, lon (grid-point centre), p_<model> (P that a ~2 km
footprint centred there is clear), abi2_clear (ABI ACM pixel clear, 0/1), abi6_clear (3 x 3 all-clear block).

  python scripts/clouds/abi_cell_pixels.py --cases -12,-54,2022-03-29 -12,-54,2022-06-12 \
      --out results/clouds/csplus/abi_cell_pixels_cases.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import warnings
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import abi_inst_features as AF  # noqa: E402
import abi_s2_sites as S2S  # noqa: E402
from abi_cell_hours import DEFAULT_MODELS  # noqa: E402
from geocarb_clear_snr_grid import BOX, Modis  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", required=True, help="lat,lon,YYYY-MM-DD (south-west corner)")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS[:2]))
    ap.add_argument("--lst", type=float, default=10.5, help="target local solar time at the cell centre (h)")
    ap.add_argument("--out", default=os.path.join(REPO, "results/clouds/csplus/abi_cell_pixels_cases.csv"))
    a = ap.parse_args()
    models = {t: joblib.load(os.path.join(REPO, "results/clouds/models", f"window_inst_{t}.joblib"))
              for t in a.models.split(",")}
    feats = {f for d in models.values() for f in d["features"]}
    tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp"))
    G = S2S.G
    crop = None
    rows = []
    for ci, case in enumerate(a.cases):
        la, lo, ds = case.split(",")
        la, lo = float(la), float(lo)
        day = datetime.strptime(ds, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        modis = Modis(datetime(2022, day.month, min(day.day, 28 if day.month == 2 else day.day)))
        nla, nlo = modis.shape
        lat = modis.lat0 + 0.05 * np.arange(nla)
        lon = modis.lon0 + 0.05 * np.arange(nlo)
        LA, LO = np.meshgrid(lat, lon, indexing="ij")
        land = (modis.lc["water"] < 10).ravel()
        i = np.flatnonzero((lat > la) & (lat < la + 1))
        j = np.flatnonzero((lon > lo) & (lon < lo + 1))
        idx = (i[:, None] * nlo + j[None, :]).ravel()
        pts = idx[land[idx]]
        target = day + timedelta(hours=a.lst - (lo + 0.5) / 15.0)
        keys = AF.list_hour(target) + AF.list_hour(target - timedelta(hours=1)) + AF.list_hour(target + timedelta(hours=1))
        key = AF.nearest_scan(target, keys)
        if crop is None:
            p0 = AF.download(key, tmp)
            crop = AF.Crop(p0, BOX)
            os.remove(p0)
        G["rc"] = [x.reshape(LA.shape) for x in crop.locate(LA, LO)]
        static = {f"modis_{v}_pct": modis.lc[v] for v in ("ebf", "forest", "water")}
        static.update({f"alb_{v}": modis.raw[v] for v in ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b7", "snow_pct")})
        static["alb_quality"] = modis.raw["quality"]
        G.update(LA=LA, LO=LO, tmp=tmp, crop=crop, static=static, models=models,
                 need_c02=any(f.startswith("c02_") for f in feats))
        S2S._init()
        _, o = S2S.scan_job((key, pts))
        if o is None:
            print(f"{case}: no ABI data", flush=True)
            continue
        c = o["cells"]
        df = pd.DataFrame(dict(case=ci, cell_lat=la, cell_lon=lo, date=ds,
                               scan_mid=AF.scan_mid(key).strftime("%Y-%m-%dT%H:%M"),
                               lat=LA.ravel()[c].round(3), lon=LO.ravel()[c].round(3)))
        for k in o:
            if k != "cells":
                df[k] = np.round(o[k], 4)
        rows.append(df)
        print(f"{case}: scan {AF.scan_mid(key):%H:%M} UTC, {len(df)} points, "
              + ", ".join(f"{k} {np.nanmean(o[k]):.3f}" for k in o if k != "cells"), flush=True)
    os.rmdir(tmp)
    out = pd.concat(rows, ignore_index=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
