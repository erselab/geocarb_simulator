#!/usr/bin/env python
"""JRC Global Surface Water (Pekel et al. 2016, v1.4, 1984-2021) aggregated to 0.005 deg (~550 m) over the study box.

Source: https://storage.googleapis.com/global-surface-water/downloads2021/ (30 m, 10 x 10 deg GeoTIFF tiles).
  --layer occurrence           occurrence/occurrence_<lon>_<lat>v1_4_2021.tif: % of all valid observations with water
  --layer recurrence --month m monthlyRecurrence2021/monthlyRecurrence<m>/<row>-<col>.tif: % of years in which the
                               pixel had water in calendar month m (seasonal flooding climatology)
For each 0.005 deg cell (20 x 20 pixels), written as uint8 percent (255 = no valid pixels):
  <layer>_mean   mean of the valid 0-100 values = expected fraction of the cell under water
  <layer>_ge50   % of valid pixels with value >= 50 (water at least half the time)
Box: 40 S - 20 N, 90 W - 30 W (36 tiles). Tiles are downloaded to --tmp, reduced and deleted.

Output: results/clouds/jrc_water/jrc_<layer>[<mm>]_0p005.nc
"""
from __future__ import annotations

import argparse
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio
import xarray as xr

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = "https://storage.googleapis.com/global-surface-water/downloads2021/"
TOPS = [20, 10, 0, -10, -20, -30]          # tile top latitudes
LEFTS = [-90, -80, -70, -60, -50, -40]      # tile left longitudes
AGG = 20                                    # 30 m pixels per 0.005 deg
NPX = 40000 // AGG                          # output cells per tile side


def tile_url(layer, month, top, left):
    if layer == "occurrence":
        lo = f"{abs(left)}{'W' if left < 0 else 'E'}"
        la = f"{abs(top)}{'N' if top >= 0 else 'S'}"
        return BASE + f"occurrence/occurrence_{lo}_{la}v1_4_2021.tif"
    row, col = (80 - top) // 10 * 40000, (left + 180) // 10 * 40000
    return BASE + f"monthlyRecurrence2021/monthlyRecurrence{month}/{row:010d}-{col:010d}.tif"


def reduce_tile(args):
    layer, month, top, left, tmp = args
    url = tile_url(layer, month, top, left)
    path = os.path.join(tmp, f"{layer}{month}_{top}_{left}.tif")
    for k in range(5):
        try:
            urllib.request.urlretrieve(url, path)
            break
        except Exception:
            if k == 4:
                raise
            time.sleep(10 * (k + 1))
    with rasterio.open(path) as r:
        assert abs(r.transform.c - left) < 1e-6 and abs(r.transform.f - top) < 1e-6, (url, r.transform)
        a = r.read(1)
    os.remove(path)
    mean = np.empty((NPX, NPX), np.uint8)
    ge50 = np.empty((NPX, NPX), np.uint8)
    step = 2000  # rows per strip (100 output rows), keeps memory per worker small
    for r0 in range(0, 40000, step):
        b = a[r0:r0 + step]
        valid = (b >= 0) & (b <= 100)
        k = step // AGG
        n = valid.reshape(k, AGG, NPX, AGG).sum((1, 3))
        s = np.where(valid, b, 0).astype(np.int32).reshape(k, AGG, NPX, AGG).sum((1, 3))
        g = ((b >= 50) & valid).reshape(k, AGG, NPX, AGG).sum((1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[r0 // AGG:r0 // AGG + k] = np.where(n > 0, np.rint(s / np.maximum(n, 1)), 255).astype(np.uint8)
            ge50[r0 // AGG:r0 // AGG + k] = np.where(n > 0, np.rint(100.0 * g / np.maximum(n, 1)), 255).astype(np.uint8)
    del a
    return top, left, mean, ge50


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", required=True, choices=["occurrence", "recurrence"])
    ap.add_argument("--month", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results/clouds/jrc_water"))
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    nla, nlo = len(TOPS) * NPX, len(LEFTS) * NPX
    mean = np.full((nla, nlo), 255, np.uint8)
    ge50 = np.full((nla, nlo), 255, np.uint8)
    jobs = [(a.layer, a.month, t, l, a.tmp) for t in TOPS for l in LEFTS]
    with ProcessPoolExecutor(a.workers) as ex:
        for top, left, m, g in ex.map(reduce_tile, jobs):
            i, j = TOPS.index(top) * NPX, LEFTS.index(left) * NPX
            mean[i:i + NPX, j:j + NPX], ge50[i:i + NPX, j:j + NPX] = m, g
    # rows run north -> south in the tiles; store south -> north
    lat = TOPS[0] - 0.005 * (np.arange(nla) + 0.5)
    lon = LEFTS[0] + 0.005 * (np.arange(nlo) + 0.5)
    name = a.layer if a.layer == "occurrence" else f"recurrence{a.month:02d}"
    ds = xr.Dataset({f"{name}_mean": (("lat", "lon"), mean[::-1]), f"{name}_ge50": (("lat", "lon"), ge50[::-1])},
                    coords=dict(lat=lat[::-1], lon=lon))
    for v in ds.data_vars:
        ds[v].attrs.update(units="percent", _FillValue=255)
    ds.attrs.update(source=BASE, product="JRC Global Surface Water v1.4 (1984-2021), Pekel et al. 2016",
                    script=os.path.relpath(__file__, REPO))
    out = os.path.join(a.out_dir, f"jrc_{name}_0p005.nc")
    ds.to_netcdf(out, encoding={v: {"zlib": True} for v in ds.data_vars})
    m = ds[f"{name}_mean"].values
    print(f"wrote {out}: {np.mean(m < 255):.3f} valid, mean water {m[m < 255].mean():.2f}% ({time.time() - t0:.0f} s)",
          flush=True)


if __name__ == "__main__":
    main()
