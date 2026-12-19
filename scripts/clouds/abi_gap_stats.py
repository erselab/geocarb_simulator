"""Frankenberg et al. (2024) Fig. 4 data-free-period statistic from the hourly ABI cloud models, vs Sentinel-2.

For each 1 deg cell (south-west-corner naming): a look "passes" when the model's mean clear probability over the cell
exceeds THR (Frankenberg: > 2 % of 2 km footprints cloud-free). Days pass if any look that day passes. Data-free
periods are the gaps (days) between consecutive passing days; the statistic is the mean of the 3 longest over the
whole record. Sampling schemes: Sentinel-2-like (one look at 10:30 LST every 5 days, averaged over the 5 phases),
daily at 10:30, three looks a day (9, 12, 15 LST) and hourly (8-16 LST). Sentinel-2 values come from the paper's
per-site files (results/clouds/frankenberg_s2, 2018-21, their cf_2000 > 0.02). The model thresholds can be set per
model; --thr 0.05 0.007 matches each model's 10:30 pass rate to Sentinel-2's (0.39) over the 505 Amazon cells.

  python scripts/clouds/abi_gap_stats.py --years 2022 2023 2024 2025 --thr 0.05 0.007 --out results/clouds/abi_gap_stats.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

S2_DIR = "results/clouds/frankenberg_s2"


def top3(days):
    """Mean of the 3 longest gaps (days) between consecutive passing days; NaN with < 4 passing days."""
    d = np.unique(np.asarray(days, "datetime64[D]"))
    if d.size < 4:
        return np.nan
    g = np.diff(d).astype(float)
    return float(np.sort(g)[-3:].mean())


def load(years, model):
    fs = sorted(f for y in years for f in glob.glob(f"results/clouds/cell_hours/abi_cell_hours_{y}-??.nc"))
    dss = [xr.open_dataset(f)[[f"p_{model}", "lst", "cell_lat", "cell_lon"]].load() for f in fs]
    ds = xr.concat(dss, "date", data_vars="minimal", coords="minimal", compat="override")
    return ds


def pick(lst, target, tol=0.5):
    """(date, cell) index of the hour whose LST is nearest target, masked where farther than tol hours."""
    d = np.abs(np.nan_to_num(lst, nan=99.0) - target)
    k = d.argmin(axis=1)
    ok = np.take_along_axis(d, k[:, None, :], 1)[:, 0, :] <= tol
    return k, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", nargs="+", default=["2022", "2023", "2024", "2025"])
    ap.add_argument("--models", nargs="+", default=["clear_all_1x1_c02", "qf0_all_1x1_c02"])
    ap.add_argument("--thr", type=float, nargs="+", default=[0.02],
                    help="model pass threshold on the cell-mean clear probability; one value, or one per --models")
    ap.add_argument("--thr-north", type=float, nargs="+",
                    help="separate threshold(s) for cells with lat >= 0 (one value, or one per --models); "
                         "--thr then applies to cells with lat < 0")
    ap.add_argument("--s2-thr", type=float, default=0.02, help="Sentinel-2 pass threshold on cf_2000 (paper: 0.02)")
    ap.add_argument("--out", default="results/clouds/abi_gap_stats.csv")
    a = ap.parse_args()

    thrs = dict(zip(a.models, a.thr * len(a.models) if len(a.thr) == 1 else a.thr))
    thrs_n = (dict(zip(a.models, a.thr_north * len(a.models) if len(a.thr_north) == 1 else a.thr_north))
              if a.thr_north else thrs)
    out = None
    for model in a.models:
        ds = load(a.years, model)
        p = ds[f"p_{model}"].values                   # (date, hour, cell)
        lst = ds["lst"].values
        dates = ds["date"].values
        th = np.where(ds.cell_lat.values >= 0, thrs_n[model], thrs[model])   # per cell
        ok = np.isfinite(p) & (p > th[None, None, :])
        rec = {}
        # one look at 10:30 LST
        k, near = pick(lst, 10.5)
        p1030 = np.take_along_axis(ok, k[:, None, :], 1)[:, 0, :] & near
        # three looks a day
        p3 = np.zeros_like(p1030)
        for t in (9.0, 12.0, 15.0):
            k, near = pick(lst, t)
            p3 |= np.take_along_axis(ok, k[:, None, :], 1)[:, 0, :] & near
        ph = (ok & (lst >= 7.5) & (lst <= 16.5)).any(axis=1)
        for c in range(p.shape[2]):
            five = np.nanmean([top3(dates[ph0::5][p1030[ph0::5, c]]) for ph0 in range(5)])
            rec[c] = dict(five_day=five, daily=top3(dates[p1030[:, c]]), three_daily=top3(dates[p3[:, c]]),
                          hourly=top3(dates[ph[:, c]]), pass_1030=p1030[:, c].mean())
        df = pd.DataFrame.from_dict(rec, orient="index").add_prefix(f"{model}:")
        if out is None:
            out = pd.DataFrame({"lat": ds.cell_lat.values.round(1), "lon": ds.cell_lon.values.round(1)})
        out = out.join(df)

    s2 = []
    for la, lo in zip(out.lat, out.lon):
        f = os.path.join(S2_DIR, f"S2_{la:.1f}_{lo:.1f}.csv")
        if not os.path.exists(f):
            s2.append((np.nan, np.nan)); continue
        d = pd.read_csv(f, parse_dates=["Date"])
        s2.append((top3(d.Date.values[d.cf_2000.values > a.s2_thr]), (d.cf_2000 > a.s2_thr).mean()))
    out["s2_five_day"], out["s2_pass"] = zip(*s2)
    out.to_csv(a.out, index=False)

    print(f"{len(out)} cells, {out.s2_five_day.notna().sum()} with Sentinel-2; years {a.years}; model thresholds {thrs}" + (f", north {thrs_n}" if a.thr_north else ""))
    q = lambda s: f"{s.median():5.0f} d ({s.quantile(.1):.0f}-{s.quantile(.9):.0f})"
    print(f"  Sentinel-2 (2018-21)                 5-day: {q(out.s2_five_day)}")
    for m in a.models:
        r = out[[f"{m}:five_day", "s2_five_day"]].dropna().corr().iloc[0, 1]
        print(f"  {m:22s} pass {out[f'{m}:pass_1030'].mean():.3f} (S2 {out.s2_pass.mean():.3f}) 5-day {q(out[f'{m}:five_day'])} | daily {q(out[f'{m}:daily'])} | "
              f"3/day {q(out[f'{m}:three_daily'])} | hourly {q(out[f'{m}:hourly'])} | r(5-day vs S2) {r:.2f}")


if __name__ == "__main__":
    main()
