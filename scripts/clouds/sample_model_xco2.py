#!/usr/bin/env python
"""Attach model XCO2 to the GeoCarb footprint files (geocarb_clear_snr_grid.py --footprints).

For every footprint-scan in results/clouds/geocarb_snr/footprints<lon>_<date>.parquet, the GEOS carbon column average
(geos_carb.py output, results/clouds/geoscarb/geoscarb_<product>_xgas_<date>.nc; instantaneous every 3 h) is
interpolated linearly in time to the ABI scan time and bilinearly in space to the footprint centre, and written as a
new column xco2_<product> (ppm). The file is rewritten in place (all other columns unchanged).

  python scripts/clouds/sample_model_xco2.py [--product vPRE] [files ...]
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def bilinear_index(grid, x):
    i = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
    w = np.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0, 1)
    return i, w


def sample(F, ds, var="xco2"):
    t = F.scan_time.values.astype("datetime64[ns]")
    tt = ds.time.values
    k = np.clip(np.searchsorted(tt, t) - 1, 0, len(tt) - 2)
    wt = ((t - tt[k]) / (tt[k + 1] - tt[k])).astype(float)
    i, wy = bilinear_index(ds.lat.values, F.lat.values)
    j, wx = bilinear_index(ds.lon.values, F.lon.values)
    X = ds[var].values
    out = np.zeros(len(F))
    for dk, a in ((0, 1 - wt), (1, wt)):
        for di, b in ((0, 1 - wy), (1, wy)):
            for dj, c in ((0, 1 - wx), (1, wx)):
                out += a * b * c * X[k + dk, i + di, j + dj]
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--product", default="vPRE")
    ap.add_argument("--model-dir", default=os.path.join(REPO, "results/clouds/geoscarb"))
    a = ap.parse_args()
    files = a.files or sorted(glob.glob(os.path.join(REPO, "results/clouds/geocarb_snr/footprints*_20??-??-??.parquet")))
    for f in files:
        d = re.search(r"(\d{4})-(\d{2})-(\d{2})", os.path.basename(f)).groups()
        m = os.path.join(a.model_dir, f"geoscarb_{a.product}_xgas_{''.join(d)}.nc")
        if not os.path.exists(m):
            print(f"skip {os.path.basename(f)}: no {os.path.basename(m)}")
            continue
        ds = xr.open_dataset(m).load()
        F = pd.read_parquet(f)
        F[f"xco2_{a.product}"] = sample(F, ds, "xco2")
        if "xch4" in ds:
            F[f"xch4_{a.product}"] = sample(F, ds, "xch4")
        F.to_parquet(f + ".tmp")
        os.replace(f + ".tmp", f)
        x = F[f"xco2_{a.product}"]
        print(f"{os.path.basename(f)}: {len(F):,} footprint-scans, xco2_{a.product} {x.min():.2f}-{x.max():.2f} ppm "
              f"(P-weighted mean {np.average(x, weights=F.p_abp12):.2f})", flush=True)


if __name__ == "__main__":
    main()
