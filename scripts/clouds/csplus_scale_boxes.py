"""Cloud Score+ clear-footprint fractions at several footprint sizes on the 0.05 deg model grid, for testing the spatial
statistics of the ABI cloud models.

Same method as csplus_repro.py (Frankenberg et al. 2024): cs_cdf < 0.65 on the native 10 m grid of a same-day mosaic,
a square window slid in 10 m steps, a window position is clear when < 0.2 % of it is cloudy. Here the window is run at
the four sizes of the ABI cloud models (squares of the same area as the OCO-3 footprint windows they were trained on:
1x1 3.9 km2 -> 1.98 km, 1x2 7.8 -> 2.79 km, 2x2 15.6 -> 3.95 km, 3x4 46.9 -> 6.85 km), and the clear flag is averaged
over each 0.05 deg box of the cell (the CMG grid the models are evaluated on; box centres at x.025), not only over the
whole cell. Per box and date:

  cf_<size>     share of 10 m window positions centred in the box that are clear (Frankenberg rule: < 0.2 % of the
                whole window cloudy; NOTE this is not monotonic in size, a large window tolerates more cloud area)
  cfall_<size>  same with the rule of the OCO-3 window targets: every one of the nx x ny adjacent 1.99 km tiles is
                < 0.2 % cloudy (1x2 = 1.99 x 3.98 km, 2x2 = 3.98 km, 3x4 = 5.97 x 7.96 km; monotonic)
  valid         share of the box covered by the mosaic (100 m check)
  time_utc      mean sensing time of the day's tiles

Use: (1) cell means vs footprint size, compared with the models for the same sizes (scale dependence of clear
fraction = clear-gap size); (2) per-box values vs the model P at the same 0.05 deg point and the same scan
(point-level calibration and spatial correlation). Dates whose cell-mean cf_2000 is 0 in the csplus_repro.py output
are skipped by default: with no clear 2 km window anywhere, every cfall is 0 and every cf is 0 up to edge effects.

  python scripts/clouds/csplus_scale_boxes.py submit --cells -12,-54 -11,-58 --year 2022 --project <id>
  python scripts/clouds/csplus_scale_boxes.py fetch --project <id>
"""
import argparse
import os
import sys

import ee
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from csplus_repro import CS, THR, AREA, OUT, cell_geom  # noqa: E402

SIZES = {"1x1": 1980, "1x2": 2790, "2x2": 3950, "3x4": 6850}   # m, equal-area squares of the OCO-3 windows (3x4 runs as 3 x 2.29 = 6.87 km)
TILES = {"1x2": (1, 2), "2x2": (2, 2), "3x4": (3, 4)}   # tiles of the "all" rule (1.99 km squares)
PREFIX = "csplus_boxes"
BOX = 0.05


def boxes(lat, lon):
    n = int(round(1 / BOX))
    fs = []
    for i in range(n):
        for j in range(n):
            la, lo = lat + i * BOX, lon + j * BOX
            fs.append(ee.Feature(ee.Geometry.Rectangle([lo, la, lo + BOX, la + BOX], None, False),
                                 {"lat": round(la + BOX / 2, 3), "lon": round(lo + BOX / 2, 3)}))
    return ee.FeatureCollection(fs)


def day_boxes(day, cell, fc):
    d0 = ee.Date(day)
    col = ee.ImageCollection(CS).filterBounds(cell).filterDate(d0, d0.advance(1, "day"))
    nat = col.first().select("cs").projection().atScale(10)
    cloudy = col.select("cs_cdf").mosaic().lt(THR).setDefaultProjection(nat)
    bands = []
    for name, fp in SIZES.items():
        r = int(round(fp / 20))
        if 2 * r + 1 <= 511:
            frac = cloudy.reduceNeighborhood(ee.Reducer.mean(), ee.Kernel.square(r, "pixels", True),
                                             optimization="boxcar")
        else:   # Earth Engine kernels are at most 512 px wide: mean of 3 x 3 adjacent sub-window means (exact)
            rs = int(round((fp / 30 - 1) / 2))
            w = 2 * rs + 1
            sub = cloudy.reduceNeighborhood(ee.Reducer.mean(), ee.Kernel.square(rs, "pixels", True),
                                            optimization="boxcar")
            frac = ee.ImageCollection([sub.translate(dx * w, dy * w, "pixels", nat)
                                       for dx in (-1, 0, 1) for dy in (-1, 0, 1)]).mean()
        bands.append(frac.lt(AREA).rename(f"cf_{name}"))
    # "all" rule, as the OCO-3 window targets (every sounding clear): the window is clear when each of its nx x ny
    # adjacent ~2 km tiles is < 0.2 % cloudy (1x1 tile = the cf_1x1 flag; long axis north-south)
    f1 = bands[0]
    w = 2 * int(round(SIZES["1x1"] / 20)) + 1
    for name, (nx, ny) in TILES.items():
        offs = lambda n: [k * w - ((n - 1) * w) // 2 for k in range(n)]
        bands.append(ee.ImageCollection([f1.translate(dx, dy, "pixels", nat) for dx in offs(nx) for dy in offs(ny)])
                     .min().rename(f"cfall_{name}"))
    img = ee.Image.cat(bands)
    out = img.reduceRegions(fc, ee.Reducer.mean(), crs=nat, tileScale=16)
    valid = col.select("cs").mosaic().mask().rename("valid").setDefaultProjection(nat)
    out = valid.reduceRegions(out, ee.Reducer.mean().setOutputs(["valid"]), crs=nat.atScale(100))
    t = col.aggregate_mean("system:time_start")
    return out.map(lambda f: f.set({"date": day, "time_utc": ee.Date(t).format("HH:mm")}))


def name_of(lat, lon, year):
    return f"{PREFIX}_{lat:.1f}_{lon:.1f}_{year}".replace(".", "p").replace("-", "m")


def submit(a):
    for c in a.cells:
        lat, lon = map(float, c.split(","))
        stem = f"{lat:.1f}_{lon:.1f}".replace(".", "p").replace("-", "m")
        d = pd.read_csv(os.path.join(OUT, f"csplus_repro_{stem}_{a.year}{a.tag}.csv"))
        days = d.date[d.cf_2000_cdf > 0].tolist() if not a.all_dates else d.date.tolist()
        if a.max_days:
            days = days[:a.max_days]
        cell = cell_geom(lat, lon)
        fc = boxes(lat, lon)
        res = ee.FeatureCollection(ee.List(days).map(lambda dd: day_boxes(dd, cell, fc))).flatten()
        name = name_of(lat, lon, a.year) + (a.suffix or "")
        cols = ["date", "time_utc", "lat", "lon", "valid"] + [f"cf_{s}" for s in SIZES] + [f"cfall_{s}" for s in TILES]
        t = ee.batch.Export.table.toDrive(collection=res, description=name, folder=a.folder, fileNamePrefix=name,
                                          fileFormat="CSV", selectors=cols)
        t.start()
        print(f"submitted {name}: {len(days)} dates ({t.id})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("submit", "status", "fetch"))
    p.add_argument("--cells", nargs="+", default=[])
    p.add_argument("--year", default="2022")
    p.add_argument("--tag", default="_oco3", help="tag of the csplus_repro.py output that lists the dates")
    p.add_argument("--all-dates", action="store_true", help="also run dates whose cell cf_2000 is 0")
    p.add_argument("--max-days", type=int, default=0)
    p.add_argument("--suffix", default="")
    p.add_argument("--folder", default="geocarb_csplus")
    p.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    a = p.parse_args()
    if not a.project:
        sys.exit("give --project or set EE_PROJECT")
    ee.Initialize(project=a.project)
    if a.cmd == "submit":
        submit(a)
    else:
        import csplus_repro as R
        R.PREFIX = PREFIX
        a.overwrite = False
        {"status": R.status, "fetch": R.fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
