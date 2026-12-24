#!/usr/bin/env python
"""Download Cloud Score+ cloudy fractions on a ~50 m grid for whole 1 deg cells, one file per Sentinel-2 date.

Same cloud definition as csplus_repro.py (cs_cdf < 0.65 on the native 10 m grid of a same-day mosaic); the 10 m
cloud flags are averaged (reduceResolution) onto an EPSG:4326 grid of NPX x NPX pixels over the cell plus a MARGIN border, so each
pixel holds the cloudy share of its ~50 x 50 m (about 25 native pixels). Footprint statistics at any size and with
any clear rule can then be computed offline (csplus_scale_boxes_local.py) instead of in batch exports.

Interactive requests only (ee.data.computePixels, tiles of TPX x TPX pixels), so this runs without the batch queue.

Output: results/clouds/csplus/cf50/<lat>_<lon>/<date>.npz with
  cloudy   uint8, cloudy share x 200 (0..200), 255 = no Sentinel-2 data
  lat0, lon0, dlat, dlon   north-west corner and pixel size of the grid (row 0 is the northern edge; the cell
                           itself starts MARGIN / RES pixels in from each side)

With --land, also saves <lat>_<lon>/land.npz once per cell: the land share (ESA WorldCover v200, everything but
class 80 permanent water and the unmapped sea; the csplus_repro.py --land mask) of each ~50 m pixel, x 200.

  python scripts/clouds/csplus_cf50_fetch.py --project <ee-project> \
      --dates-csv results/clouds/csplus/s2_times_2022_cells10.csv [--cell -12,-54] [--land]

  # list the Sentinel-2 dates (and mean sensing time, UTC) of a set of cells first:
  python scripts/clouds/csplus_cf50_fetch.py --project <ee-project> --list-dates 2023-01-01 2024-01-01 \
      --cells-csv results/clouds/csplus/oco3_cells_2022_sw.csv --dates-csv results/clouds/csplus/s2_times_2023_oco3.csv
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "results", "clouds", "csplus", "cf50")
CS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
THR = 0.65
RES = 1.0 / 2200    # deg per pixel: 50.6 m in latitude
MARGIN = 0.05       # deg of border around the cell, so windows up to ~7 km centred near the edge are complete
NPX = 2420          # pixels per side: (1 + 2 * MARGIN) / RES
TPX = 605           # tile side for computePixels
NODATA = 255
WORLDCOVER = "ESA/WorldCover/v200"


def cloudy_frac(lat, lon, day):
    cell = ee.Geometry.Rectangle([lon, lat, lon + 1, lat + 1], None, False)
    d0 = ee.Date(day)
    col = ee.ImageCollection(CS).filterBounds(cell).filterDate(d0, d0.advance(1, "day"))
    nat = col.first().select("cs").projection()
    cloudy = col.select("cs_cdf").mosaic().lt(THR).setDefaultProjection(nat.atScale(10))
    frac = cloudy.reduceResolution(ee.Reducer.mean(), maxPixels=1024)
    return frac.multiply(200).round().unmask(NODATA).toUint8()


def land_frac():
    wc = ee.ImageCollection(WORLDCOVER).first()
    land = wc.unmask(80).neq(80).setDefaultProjection(wc.projection())
    return land.reduceResolution(ee.Reducer.mean(), maxPixels=1024).multiply(200).round().toUint8()


def list_dates(cells, start, end):
    rows = []
    for la, lo in cells:
        cell = ee.Geometry.Rectangle([lo, la, lo + 1, la + 1], None, False)
        t = ee.ImageCollection(CS).filterBounds(cell).filterDate(start, end).aggregate_array("system:time_start").getInfo()
        d = pd.to_datetime(pd.Series(t), unit="ms")
        for day, g in d.groupby(d.dt.strftime("%Y-%m-%d")):
            rows.append(dict(cell_lat=la, cell_lon=lo, date=day, time_utc=g.mean().strftime("%H:%M")))
        print(f"{la},{lo}: {d.dt.date.nunique()} dates", flush=True)
    return pd.DataFrame(rows)


def fetch(lat, lon, day, threads=8, img=None):
    img = cloudy_frac(lat, lon, day) if img is None else img
    d = RES
    n = NPX // TPX
    x0, y0 = lon - MARGIN, lat + 1 + MARGIN

    def tile(ij):
        i, j = ij
        grid = {"dimensions": {"width": TPX, "height": TPX}, "crsCode": "EPSG:4326",
                "affineTransform": {"scaleX": d, "shearX": 0, "translateX": x0 + j * TPX * d,
                                    "shearY": 0, "scaleY": -d, "translateY": y0 - i * TPX * d}}
        for k in range(5):
            try:
                return ij, ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
            except ee.EEException:
                if k == 4:
                    raise
                time.sleep(10 * (k + 1))

    out = np.full((NPX, NPX), NODATA, np.uint8)
    with ThreadPoolExecutor(threads) as ex:
        for (i, j), a in ex.map(tile, [(i, j) for i in range(n) for j in range(n)]):
            v = a[a.dtype.names[0]] if a.dtype.names else a
            out[i * TPX:(i + 1) * TPX, j * TPX:(j + 1) * TPX] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    ap.add_argument("--dates-csv", required=True, help="CSV with cell_lat, cell_lon, date")
    ap.add_argument("--cell", help="lat,lon: only this cell")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--land", action="store_true", help="also save the cell's ~50 m land share (land.npz)")
    ap.add_argument("--list-dates", nargs=2, metavar=("START", "END"), help="write --dates-csv for the cells in --cells-csv")
    ap.add_argument("--cells-csv", help="CSV with lat, lon (south-west corners), for --list-dates")
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    if a.list_dates:
        cl = pd.read_csv(a.cells_csv)[["lat", "lon"]].astype(int).drop_duplicates().values.tolist()
        df = list_dates(cl, *a.list_dates)
        df.to_csv(a.dates_csv, index=False)
        print(f"wrote {a.dates_csv}: {len(df)} cell-dates")
        return
    c = pd.read_csv(a.dates_csv)
    if a.cell:
        la0, lo0 = map(float, a.cell.split(","))
        c = c[(c.cell_lat == la0) & (c.cell_lon == lo0)]
    if a.land:
        for la, lo in c[["cell_lat", "cell_lon"]].astype(int).drop_duplicates().values.tolist():
            f = os.path.join(OUT, f"{la}_{lo}", "land.npz")
            if not os.path.exists(f):
                os.makedirs(os.path.dirname(f), exist_ok=True)
                arr = fetch(la, lo, None, a.threads, img=land_frac())
                np.savez_compressed(f, land=arr, lat0=la + 1 + MARGIN, lon0=lo - MARGIN, dlat=-RES, dlon=RES)
                print(f"{la},{lo}: land share {arr.mean() / 200:.3f}", flush=True)
    for r in c.itertuples():
        la, lo = int(r.cell_lat), int(r.cell_lon)
        d = os.path.join(OUT, f"{la}_{lo}")
        f = os.path.join(d, f"{r.date}.npz")
        if os.path.exists(f):
            continue
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        try:
            arr = fetch(la, lo, r.date, a.threads)
        except Exception as e:  # noqa: BLE001
            print(f"{la},{lo} {r.date}: failed {e!r}", flush=True)
            continue
        np.savez_compressed(f + ".tmp.npz", cloudy=arr, lat0=la + 1 + MARGIN, lon0=lo - MARGIN, dlat=-RES, dlon=RES)
        os.replace(f + ".tmp.npz", f)
        m = int(round(MARGIN / RES))
        arr_c = arr[m:-m, m:-m]
        ok = arr_c != NODATA
        print(f"{la},{lo} {r.date}: valid {ok.mean():.2f}, cloudy {arr_c[ok].mean() / 200 if ok.any() else np.nan:.2f}, "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
