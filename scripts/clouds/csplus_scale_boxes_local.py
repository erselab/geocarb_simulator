#!/usr/bin/env python
"""Clear-footprint fractions at several footprint sizes per 0.05 deg box, from the ~50 m Cloud Score+ files.

Offline version of csplus_scale_boxes.py, reading results/clouds/csplus/cf50/<lat>_<lon>/<date>.npz
(csplus_cf50_fetch.py). For every date and every 0.05 deg box of the cell (centres at x.025, the grid the ABI
models are evaluated on):

  cf_<size>     share of window positions centred in the box that are clear by the Frankenberg rule (the square
                window of side SIZES[size] is < 0.2 % cloudy; windows slide in ~50 m steps)
  cfall_<size>  share that are clear by the "all" rule of the OCO-3 window targets: each of the nx x ny adjacent
                ~2 km tiles of the footprint is < 0.2 % cloudy (long axis north-south)
  valid         share of the box with Sentinel-2 data

A window position counts only if its centre pixel has data; its cloudy share is taken over the pixels with data,
as in Earth Engine's reduceNeighborhood. Also writes the whole-cell cf_2000 per date (the csplus_repro.py statistic),
to check the 50 m approximation against the 10 m batch values.

--land counts only window centres on land (land.npz from csplus_cf50_fetch.py --land, land share >= 0.5), as
csplus_repro.py --land does; --cells-only skips the box statistics and writes just the per-date cell values.

  python scripts/clouds/csplus_scale_boxes_local.py [--cells -12,-54 ...]
  python scripts/clouds/csplus_scale_boxes_local.py --year 2023 --cells-only --land   # -> scale_boxes_2023_cells.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(REPO, "results", "clouds", "csplus", "cf50")
OUT = os.path.join(REPO, "results", "clouds", "csplus", "scale_boxes_{year}.csv")
AREA = 0.002
SIZES = {"1x1": 1980, "1x2": 2790, "2x2": 3950, "3x4": 6850}   # m, equal-area squares of the OCO-3 windows
TILES = {"1x2": (1, 2), "2x2": (2, 2), "3x4": (3, 4)}           # (east-west, north-south) ~2 km tiles
TILE = 1990
FRANK = 2010                                                      # csplus_repro.py 2 km window (201 px at 10 m)
BOX = 0.05
M_PER_DEG = 111320.0


def box_sum(a, ny, nx):
    """Sum of a over the ny x nx window centred on each pixel (zero outside), via a summed-area table."""
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    H, W = a.shape
    i = np.arange(H)
    j = np.arange(W)
    i0 = np.clip(i - ny // 2, 0, H)
    i1 = np.clip(i - ny // 2 + ny, 0, H)
    j0 = np.clip(j - nx // 2, 0, W)
    j1 = np.clip(j - nx // 2 + nx, 0, W)
    return s[i1][:, j1] - s[i0][:, j1] - s[i1][:, j0] + s[i0][:, j0]


def clear_flag(cl, ok, size_m, dy, dx):
    ny, nx = max(1, round(size_m / dy)), max(1, round(size_m / dx))
    n = box_sum(ok, ny, nx)
    c = box_sum(cl, ny, nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (c / n < AREA) & (ok > 0), (ny, nx)


def shift(a, di, dj, fill=False):
    """b[i, j] = a[i + di, j + dj], fill outside."""
    b = np.full_like(a, fill)
    H, W = a.shape
    b[max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)] = a[max(0, di):H - max(0, -di), max(0, dj):W - max(0, -dj)]
    return b


def one_date(f, la, lo, land=None, cells_only=False):
    z = np.load(f)
    a = z["cloudy"]
    res = float(z["dlon"])
    m = int(round((lo - float(z["lon0"])) / res))
    ok = (a != 255).astype(float)
    cl = np.where(a != 255, a / 200.0, 0.0)
    dy = M_PER_DEG * res
    dx = M_PER_DEG * res * np.cos(np.radians(la + 0.5))
    fr, _ = clear_flag(cl, ok, FRANK, dy, dx)
    nb = int(round(BOX / res))
    c = slice(m, m + 20 * nb)
    okc = ok[c, c]
    cen = okc > 0
    if land is not None:
        cen &= land[c, c]
    frc = fr[c, c]
    cell_cf = frc[cen].mean() if cen.any() else np.nan
    if cells_only:
        return [], cell_cf, okc.mean(), cen.mean()
    flags = {}
    for name, s in SIZES.items():
        flags[f"cf_{name}"], _ = clear_flag(cl, ok, s, dy, dx)
    f1, (ty, tx) = clear_flag(cl, ok, TILE, dy, dx)
    for name, (nx, ny) in TILES.items():
        g = np.ones_like(f1)
        for kx in range(nx):
            for ky in range(ny):
                g &= shift(f1, ky * ty - ((ny - 1) * ty) // 2, kx * tx - ((nx - 1) * tx) // 2)
        flags[f"cfall_{name}"] = g
    # the cell, boxes of 0.05 deg (row 0 is the northern edge)
    rows = []
    for name in flags:
        flags[name] = flags[name][c, c].astype(float)
    for bi in range(20):
        for bj in range(20):
            sl = (slice(bi * nb, (bi + 1) * nb), slice(bj * nb, (bj + 1) * nb))
            v = okc[sl]
            r = {"lat": round(la + 1 - (bi + 0.5) * BOX, 3), "lon": round(lo + (bj + 0.5) * BOX, 3), "valid": v.mean()}
            for name, g in flags.items():
                r[name] = g[sl][v > 0].mean() if v.any() else np.nan
            rows.append(r)
    return rows, cell_cf, okc.mean(), cen.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="*", help="lat,lon (south-west corners); default all in cf50/")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--land", action="store_true", help="only window centres on land (needs land.npz)")
    ap.add_argument("--cells-only", action="store_true", help="per-date cell cf_2000 only, no box statistics")
    ap.add_argument("--out")
    a = ap.parse_args()
    a.out = a.out or OUT.format(year=a.year)
    cells = a.cells or sorted(os.path.basename(d).replace("_", ",") for d in glob.glob(os.path.join(SRC, "*_*")))
    boxes, cellv = [], []
    for cs in cells:
        la, lo = map(int, cs.split(","))
        land = None
        if a.land:
            z = np.load(os.path.join(SRC, f"{la}_{lo}", "land.npz"))
            land = z["land"] >= 100
        for f in sorted(glob.glob(os.path.join(SRC, f"{la}_{lo}", f"{a.year}-*.npz"))):
            day = os.path.basename(f)[:-4]
            rows, cf, valid, used = one_date(f, la, lo, land, a.cells_only)
            for r in rows:
                r.update(cell_lat=la, cell_lon=lo, date=day)
            boxes += rows
            cellv.append(dict(cell_lat=la, cell_lon=lo, date=day, cf_2000_50m=cf, valid=valid, centres=used))
        print(f"{la},{lo}: {sum(1 for c in cellv if (c['cell_lat'], c['cell_lon']) == (la, lo))} dates", flush=True)
    if a.cells_only:
        pd.DataFrame(cellv).round(4).to_csv(a.out.replace(".csv", "_cells.csv"), index=False)
        print(f"wrote {a.out.replace('.csv', '_cells.csv')} ({len(cellv)} cell-dates)")
        return
    df = pd.DataFrame(boxes)
    lead = ["cell_lat", "cell_lon", "date", "lat", "lon", "valid"]
    df = df[lead + [c for c in df if c not in lead]].round(4)
    df.to_csv(a.out, index=False)
    pd.DataFrame(cellv).round(4).to_csv(a.out.replace(".csv", "_cells.csv"), index=False)
    print(f"wrote {a.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
