#!/usr/bin/env python
"""Add JRC open-water fractions (jrc_water.py output) to the OCO-3 matchup windows and the GeoCarb footprint files.

For each row, the mean JRC monthly recurrence (% of years with water in that calendar month, 1984-2021, Landsat, i.e.
OPEN water: water under a closed forest canopy is not seen) is averaged over a square box centred on the row's
lat/lon, using summed-area tables of the 0.005 deg (~550 m) grids, one calendar month at a time:
  OCO-3 windows (results/clouds/predictor/windows_inst/windows_<shape>_<YYYY-MM>.parquet): box of the window's size
      (3x4 ~6.9 km, 2x2 ~4 km, 1x2 ~2.8 km, 1x1 ~2 km) -> column jrc_water_pct
  GeoCarb footprints (results/clouds/geocarb_snr/footprints*_<date>.parquet): boxes of 2, 3, 4, 7 km and the 0.05 deg
      cell -> jrc_water_2km, _3km, _4km, _7km, _cell (percent, float32)
The JRC grids mark the ocean as 0 in recurrence; both file types are land-only already (MODIS / OCO-3 land masks).
Files are rewritten in place (other columns unchanged).
  python scripts/clouds/add_jrc_water.py [--windows] [--footprints]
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
JRC = os.path.join(REPO, "results/clouds/jrc_water")
HALF_KM = {"3x4": 3.45, "2x2": 1.95, "1x2": 1.4, "1x1": 1.0}       # half-width of the window box (km)
FP_HALF = {"2km": 1.0, "3km": 1.4, "4km": 1.95, "7km": 3.45}       # GeoCarb footprint sizes
KM_PER_DEG = 111.2


class Month:
    """Summed-area table of one month's recurrence (% water) on the 0.005 deg grid."""

    def __init__(self, m):
        ds = xr.open_dataset(os.path.join(JRC, f"jrc_recurrence{m:02d}_0p005.nc"))
        a = ds[f"recurrence{m:02d}_mean"].values.astype(np.float64)
        valid = a < 255
        a[~valid] = 0.0
        self.lat0, self.lon0 = float(ds.lat[0]), float(ds.lon[0])
        self.d = 0.005
        self.shape = a.shape
        self.S = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
        self.S[1:, 1:] = a.cumsum(0).cumsum(1)
        self.N = np.zeros_like(self.S)
        self.N[1:, 1:] = valid.astype(np.float64).cumsum(0).cumsum(1)

    def box(self, lat, lon, half_km):
        hl = half_km / KM_PER_DEG
        ho = hl / np.maximum(np.cos(np.radians(lat)), 0.2)
        i0 = np.clip(np.floor((lat - hl - self.lat0) / self.d + 0.5).astype(int), 0, self.shape[0])
        i1 = np.clip(np.floor((lat + hl - self.lat0) / self.d + 0.5).astype(int) + 1, 0, self.shape[0])
        j0 = np.clip(np.floor((lon - ho - self.lon0) / self.d + 0.5).astype(int), 0, self.shape[1])
        j1 = np.clip(np.floor((lon + ho - self.lon0) / self.d + 0.5).astype(int) + 1, 0, self.shape[1])
        s = self.S[i1, j1] - self.S[i0, j1] - self.S[i1, j0] + self.S[i0, j0]
        n = self.N[i1, j1] - self.N[i0, j1] - self.N[i1, j0] + self.N[i0, j0]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, s / n, np.nan).astype(np.float32)


def month_tables():
    cache = {}

    def get(m):
        if m not in cache:
            cache.clear()  # one month in memory at a time (~2.3 GB)
            cache[m] = Month(m)
        return cache[m]
    return get


def do_windows(get):
    files = sorted(glob.glob(os.path.join(REPO, "results/clouds/predictor/windows_inst/windows_*_20??-??.parquet")))
    files.sort(key=lambda f: int(f[-10:-8]))  # group by calendar month
    for f in files:
        shape = re.search(r"windows_(\dx\d)_", os.path.basename(f)).group(1)
        W = pd.read_parquet(f)
        W["jrc_water_pct"] = get(int(f[-10:-8])).box(W.lat.values, W.lon.values, HALF_KM[shape])
        W.to_parquet(f + ".tmp")
        os.replace(f + ".tmp", f)
        print(f"{os.path.basename(f)}: {len(W):,} windows, JRC water > 0 in {np.mean(W.jrc_water_pct > 0):.3f}, "
              f"mean {np.nanmean(W.jrc_water_pct):.2f}%", flush=True)


def do_footprints(get):
    files = sorted(glob.glob(os.path.join(REPO, "results/clouds/geocarb_snr/footprints*_20??-??-??.parquet")))
    for f in files:
        m = int(re.search(r"_(\d{4})-(\d{2})-(\d{2})\.parquet$", f).group(2))
        F = pd.read_parquet(f)
        T = get(m)
        for k, h in FP_HALF.items():
            F[f"jrc_water_{k}"] = T.box(F.lat.values, F.lon.values, h)
        F["jrc_water_cell"] = T.box(F.lat.values, F.lon.values, 0.025 * KM_PER_DEG)  # 0.05 deg cell
        F.to_parquet(f + ".tmp")
        os.replace(f + ".tmp", f)
        print(f"{os.path.basename(f)}: {len(F):,} footprint-scans, JRC water (7 km) > 1% in "
              f"{np.mean(F.jrc_water_7km > 1):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", action="store_true")
    ap.add_argument("--footprints", action="store_true")
    a = ap.parse_args()
    get = month_tables()
    if a.windows or not (a.windows or a.footprints):
        do_windows(get)
    if a.footprints or not (a.windows or a.footprints):
        do_footprints(get)


if __name__ == "__main__":
    main()
