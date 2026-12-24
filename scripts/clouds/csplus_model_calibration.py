"""Same-day calibration of the hourly ABI cloud models against our 2022 Cloud Score+ cell values.

For each 1 deg cell with a results/clouds/csplus/csplus_repro_<lat>_<lon>_2022_oco3.csv (our reproduction of the
Frankenberg et al. 2024 method, cf_2000 from cs_cdf < 0.65), pair every Sentinel-2 date with the model's cell-mean
clear probability at the hour nearest 10:30 LST (Sentinel-2's overpass; dropped when no hour is within 0.5 h;
--hour-pick before/after takes the bracketing hour instead, to test the timing mismatch).
A Sentinel-2 date passes when cf_2000 > 0.02 (Frankenberg Fig. 4). For a grid of model thresholds we report the
model pass rate, the same-day hit rate, false-alarm ratio and Heidke skill, and pick (a) the threshold that matches
the Sentinel-2 pass rate and (b) the one with the highest Heidke skill. Cells with a land-only reproduction
(csplus_repro.py --land, *_2022_oco3land.csv) use it by default: in coastal cells a clear strip of sea otherwise
pushes cf_2000 past 0.02 while the land, which is all the ABI models see, is cloudy (pass rate 0.56 -> 0.19 at
5,-54; 0.32 -> 0.03 at 4,-53). Use --no-land with --exclude 5,-54 3,-52 4,-53 to leave those cells out instead.

Other years use the offline ~50 m Cloud Score+ values (csplus_cf50_fetch.py + csplus_scale_boxes_local.py
--cells-only --land) through --local; --fixed-thr then tests thresholds chosen on 2022 out of sample:

  python scripts/clouds/csplus_model_calibration.py --by-region
  python scripts/clouds/csplus_model_calibration.py --by-region --year 2023 \
      --local results/clouds/csplus/scale_boxes_2023_cells.csv --fixed-thr 0.006 0.014
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr

MODELS = ["clear_all_1x1_c02", "qf0_all_1x1_c02"]


def cell_of(path):
    m = re.search(r"csplus_repro_(m?\d+)p0_(m?\d+)p0_2022_oco3(?:land)?\.csv$", path)
    f = lambda s: -float(s[1:]) if s.startswith("m") else float(s)
    return f(m.group(1)), f(m.group(2))


def heidke(o, m):
    a = np.sum(o & m); b = np.sum(~o & m); c = np.sum(o & ~m); d = np.sum(~o & ~m)
    n = a + b + c + d
    e = ((a + b) * (a + c) + (c + d) * (b + d)) / n
    return (a + d - e) / (n - e) if n > e else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exclude", nargs="*", default=[], help="cells (lat,lon SW corner) to leave out")
    ap.add_argument("--s2-thr", type=float, default=0.02)
    ap.add_argument("--min-valid", type=float, default=0.0, help="drop Sentinel-2 dates with mosaic coverage below this")
    ap.add_argument("--out", help="paired table (default results/clouds/csplus_model_calibration_<year>.csv)")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--local", help="per-date cell CSV from csplus_scale_boxes_local.py --cells-only (cf_2000_50m, valid) "
                                    "instead of the csplus_repro batch tables")
    ap.add_argument("--fixed-thr", nargs=2, type=float, metavar=("SOUTH", "NORTH"),
                    help="also score the qf0 model at these thresholds (lat < 0 / lat >= 0)")
    ap.add_argument("--cell-hours-dir", default="results/clouds/cell_hours",
                    help="directory of abi_cell_hours_<year>-MM.nc (e.g. results/clouds/cell_hours_atlantic)")
    ap.add_argument("--fixed-model", default="qf0_all_1x1_c02")
    ap.add_argument("--land", action=argparse.BooleanOptionalAction, default=True,
                    help="use the land-only reproduction (csplus_repro.py --land, *_2022_oco3land.csv) for cells that have one")
    ap.add_argument("--hour-pick", choices=["nearest", "before", "after"], default="nearest",
                    help="ABI hour paired with the Sentinel-2 date: nearest 10:30 LST (within 0.5 h), or the last hour "
                         "at/before or first hour after 10:30 (within 1 h) - brackets the timing mismatch")
    ap.add_argument("--by-region", action="store_true",
                    help="also calibrate south (cell lat < 0) and north (lat >= 0) cells separately")
    a = ap.parse_args()

    a.out = a.out or f"results/clouds/csplus_model_calibration_{a.year}.csv"
    excl = {tuple(float(v) for v in c.split(",")) for c in a.exclude}
    if a.local:
        loc = pd.read_csv(a.local, parse_dates=["date"])
        loc = loc.rename(columns={"cf_2000_50m": "cf_2000_cdf", "valid": "valid_frac"})
        cells = {(float(la), float(lo)): g for (la, lo), g in loc.groupby(["cell_lat", "cell_lon"])
                 if (float(la), float(lo)) not in excl}
    else:
        files = sorted(glob.glob("results/clouds/csplus/csplus_repro_*_2022_oco3.csv"))
        cells = {cell_of(f): f for f in files if cell_of(f) not in excl}
    if a.land and not a.local:
        for f in sorted(glob.glob("results/clouds/csplus/csplus_repro_*_2022_oco3land.csv")):
            if cell_of(f) not in excl:
                cells[cell_of(f)] = f
                print("land-only:", os.path.basename(f))
    fs = sorted(glob.glob(f"{a.cell_hours_dir}/abi_cell_hours_{a.year}-??.nc"))
    ds = xr.concat([xr.open_dataset(f)[[f"p_{m}" for m in MODELS] + ["lst", "cell_lat", "cell_lon"]].load() for f in fs],
                   "date", data_vars="minimal", coords="minimal", compat="override")
    idx = {(float(la), float(lo)): i for i, (la, lo) in enumerate(zip(ds.cell_lat.values, ds.cell_lon.values))}
    dates = pd.DatetimeIndex(ds.date.values)

    rows = []
    for (la, lo), f in cells.items():
        c = idx[(la, lo)]
        d = f.copy() if a.local else pd.read_csv(f, parse_dates=["date"])
        d = d[d.valid_frac >= a.min_valid]
        for _, r in d.iterrows():
            if r.date not in dates:
                continue
            t = dates.get_loc(r.date)
            lst = ds.lst.values[t, :, c]
            off = np.nan_to_num(lst, nan=99.0) - 10.5
            if a.hour_pick == "nearest":
                dl = np.abs(off)
                lim = 0.5
            else:                                   # one-sided: hours on the wrong side never win
                dl = np.where(off <= 0, -off, np.inf) if a.hour_pick == "before" else np.where(off > 0, off, np.inf)
                lim = 1.0
            k = dl.argmin()
            if dl[k] > lim:
                continue
            rows.append(dict(lat=la, lon=lo, date=r.date, valid_frac=r.valid_frac, cf_2000=r.cf_2000_cdf,
                             lst=lst[k], **{m: ds[f"p_{m}"].values[t, k, c] for m in MODELS}))
    df = pd.DataFrame(rows).dropna(subset=MODELS + ["cf_2000"])
    df.to_csv(a.out, index=False)

    fx = a.fixed_thr
    report(df, a.s2_thr, "all cells", fx and np.where(df.lat < 0, fx[0], fx[1]), a.fixed_model)
    if a.by_region:
        report(df[df.lat < 0], a.s2_thr, "south (lat < 0)", fx and fx[0], a.fixed_model)
        report(df[df.lat >= 0], a.s2_thr, "north (lat >= 0)", fx and fx[1], a.fixed_model)
    o = df.cf_2000.values > a.s2_thr
    per = df.assign(s2=o).groupby(["lat", "lon"]).agg(n=("s2", "size"), s2_pass=("s2", "mean"),
                                                      **{f"{m}_mean": (m, "mean") for m in MODELS})
    print(per.round(3).to_string())


def report(df, s2_thr, label, fixed=None, fixed_model=None):
    if df.empty:
        print(f"== {label}: no cells, skipped")
        return
    o = df.cf_2000.values > s2_thr
    print(f"== {label}: {df[['lat', 'lon']].drop_duplicates().shape[0]} cells, {len(df)} same-day pairs; "
          f"Sentinel-2 pass rate {o.mean():.3f} (cf_2000 > {s2_thr})")
    for m in MODELS:
        p = df[m].values
        rho = pd.Series(p).corr(pd.Series(df.cf_2000.values), method="spearman")
        thr = np.unique(np.r_[np.linspace(0.001, 0.02, 20), np.linspace(0.025, 0.3, 56)])
        st = []
        for th in thr:
            mm = p > th
            st.append((th, mm.mean(), np.sum(o & mm) / max(o.sum(), 1), np.sum(~o & mm) / max(mm.sum(), 1), heidke(o, mm)))
        st = np.array(st)
        im = np.argmin(np.abs(st[:, 1] - o.mean())); ih = np.nanargmax(st[:, 4])
        print(f"  {m:20s} Spearman r(p, cf_2000) {rho:.2f}")
        for lab, i in (("rate-matched", im), ("best Heidke", ih)):
            th, pr, hit, far, hss = st[i]
            print(f"    {lab:12s} thr {th:.3f}: model pass {pr:.3f}, hit {hit:.2f}, false-alarm {far:.2f}, Heidke {hss:.2f}")
        for th0 in (0.02, 0.05, 0.007):
            mm = p > th0
            print(f"    thr {th0:.3f}: model pass {mm.mean():.3f}, Heidke {heidke(o, mm):.2f}")
        if fixed is not None and m == fixed_model:
            mm = p > fixed
            print(f"    FIXED thr (2022): model pass {mm.mean():.3f} vs Sentinel-2 {o.mean():.3f}, "
                  f"hit {np.sum(o & mm) / max(o.sum(), 1):.2f}, false-alarm {np.sum(~o & mm) / max(mm.sum(), 1):.2f}, "
                  f"Heidke {heidke(o, mm):.2f}")


if __name__ == "__main__":
    main()
