#!/usr/bin/env python
"""Spatial checks of the ABI clear-sky models against Sentinel-2 Cloud Score+ on 0.05 deg boxes (same dates, same time).

Inputs
  results/clouds/csplus/scale_boxes_2022.csv          per box and date: Sentinel-2 clear-footprint shares
                                                       (csplus_scale_boxes_local.py)
  results/clouds/csplus/abi_cell_pixels_s2dates/*.csv  per 0.05 deg point and date: model P(clear) from the ABI scan
                                                       nearest the Sentinel-2 overpass (abi_cell_pixels.py)

Test 1, scale dependence: mean clear share against footprint size (1x1, 1x2, 2x2, 3x4 OCO-3 windows) for
  Sentinel-2 (Frankenberg rule cf_ and all-tiles rule cfall_) and for the models of the same size. If the models fall
  off with size like Sentinel-2 does, they carry the right clear-gap sizes.
Test 2, point level: (a) reliability, model P binned against the Sentinel-2 clear share of the same box;
  (b) per date, the rank correlation across the boxes of a cell (does the model put clear sky in the right places);
  (c) spatial autocorrelation of the clear field against lag, Sentinel-2 vs model (clear-region sizes).
Both split by region: south (cells below the equator) and north (Guiana Shield / northern Amazon).

  python scripts/clouds/csplus_spatial_tests.py
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CS = os.path.join(REPO, "results", "clouds", "csplus")
PLOTS = os.path.join(REPO, "plots", "clouds")
SIZES = {"1x1": 2.3 * 1.7, "1x2": 2.3 * 3.4, "2x2": 4.6 * 3.4, "3x4": 6.9 * 6.8}   # km^2, OCO-3 windows
MODEL = {("clear", "1x1"): "p_clear_all_1x1_c02", ("clear", "1x2"): "p_clear_all_1x2_c02",
         ("clear", "2x2"): "p_clear_all_2x2_c02", ("qf0", "1x1"): "p_qf0_all_1x1_c02",
         ("qf0", "1x2"): "p_qf0_all_1x2_c02", ("qf0", "2x2"): "p_qf0_all_2x2_c02", ("qf0", "3x4"): "p_qf0_all_c02"}
COL = {"s2": "#222222", "s2all": "#777777", "clear": "#E69F00", "qf0": "#0072B2"}
LAB = {"s2": "Sentinel-2, < 0.2 % of window cloudy (Frankenberg)", "s2all": "Sentinel-2, every 2 km tile clear",
       "clear": "model: A-band clear", "qf0": "model: QF = 0"}
REGIONS = {"south": lambda d: d.cell_lat < 0, "north": lambda d: d.cell_lat >= 0}


def load(min_valid):
    s2 = pd.read_csv(os.path.join(CS, "scale_boxes_2022.csv"))
    ab = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(CS, "abi_cell_pixels_s2dates", "*.csv"))])
    for d in (s2, ab):
        d["lat"] = d.lat.round(3)
        d["lon"] = d.lon.round(3)
    m = s2.merge(ab.drop(columns=["case"]), on=["cell_lat", "cell_lon", "date", "lat", "lon"])
    m = m[m.valid >= min_valid].copy()
    m["month"] = pd.to_datetime(m.date).dt.month
    return m


def test1(m, out):
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True)
    x = np.array(list(SIZES.values()))
    rows = []
    for c, (reg, sel) in enumerate(REGIONS.items()):
        d = m[sel(m)]
        ser = {"s2": [d[f"cf_{s}"].mean() for s in SIZES],
               "s2all": [d[f"cfall_{s}"].mean() if s != "1x1" else d["cf_1x1"].mean() for s in SIZES]}
        for k in ("clear", "qf0"):
            ser[k] = [d[MODEL[(k, s)]].mean() if (k, s) in MODEL else np.nan for s in SIZES]
        for k, y in ser.items():
            y = np.array(y)
            ax[0, c].plot(x, y, "o-", color=COL[k], lw=2, ms=6, label=LAB[k])
            ax[1, c].plot(x, y / y[0], "o-", color=COL[k], lw=2, ms=6)
            rows += [dict(region=reg, series=k, size=s, mean=v, rel_1x1=v / y[0]) for s, v in zip(SIZES, y)]
        n = d.groupby(["cell_lat", "cell_lon"]).ngroups
        ax[0, c].set_title(f"{reg}: {n} cells, {d.groupby(['cell_lat', 'cell_lon', 'date']).ngroups} cell-dates, {len(d):,} box-dates")
        ax[1, c].set_xscale("log")
        ax[1, c].set_xticks(x, [f"{s}\n{v:.0f} km²" for s, v in SIZES.items()])
        ax[1, c].minorticks_off()
        for a in ax[:, c]:
            a.grid(alpha=0.3)
    ax[0, 0].set_ylabel("mean clear share")
    ax[1, 0].set_ylabel("relative to 1x1")
    ax[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Clear share against footprint size, Sentinel-2 vs ABI models at the same box, date and time (2022)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return pd.DataFrame(rows)


def test2_reliability(m, out):
    bins = np.array([0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    rows = []
    for c, (reg, sel) in enumerate(REGIONS.items()):
        d = m[sel(m)]
        for k in ("clear", "qf0"):
            p = d[MODEL[(k, "1x1")]]
            g = d.groupby(pd.cut(p, bins, include_lowest=True), observed=True)
            r = pd.DataFrame({"p": g[MODEL[(k, "1x1")]].mean(), "s2": g["cf_1x1"].mean(), "n": g.size()})
            r = r[r.n >= 30]
            ax[c].plot(r.p, r.s2, "o-", color=COL[k], lw=2, ms=6, label=LAB[k])
            for _, q in r.iterrows():
                rows.append(dict(region=reg, model=k, p=q.p, s2=q.s2, n=q.n))
        ax[c].plot([0, 1], [0, 1], "k:", lw=1)
        ax[c].set_xlim(0, 0.8)
        ax[c].set_ylim(0, 0.8)
        ax[c].set_aspect("equal")
        ax[c].grid(alpha=0.3)
        ax[c].set_title(reg)
        ax[c].set_xlabel("model P(1x1 clear), binned")
    ax[0].set_ylabel("Sentinel-2 clear share of the 0.05° box (1x1)")
    ax[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Point-level reliability: above the diagonal = model conservative, below = optimistic")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return pd.DataFrame(rows)


def acf(field, maxlag):
    """Isotropic autocorrelation of a 20 x 20 field (NaNs allowed) at integer lags in boxes."""
    f = field - np.nanmean(field)
    v = np.nanmean(f * f)
    out = []
    for L in range(maxlag + 1):
        pr = []
        for di, dj in ((L, 0), (0, L)):
            a = f[:f.shape[0] - di, :f.shape[1] - dj]
            b = f[di:, dj:]
            pr.append(np.nanmean(a * b))
        out.append(np.nanmean(pr) / v if v > 0 else np.nan)
    return np.array(out)


def test2_spatial(m, out, maxlag=8):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
    rows = []
    for reg, sel in REGIONS.items():
        d = m[sel(m)]
        for (la, lo, day), g in d.groupby(["cell_lat", "cell_lon", "date"]):
            if len(g) < 200 or g.cf_1x1.std() < 0.05:
                continue   # needs a mostly covered cell with some structure
            r = dict(region=reg, cell_lat=la, cell_lon=lo, date=day, s2_mean=g.cf_1x1.mean())
            for k in ("clear", "qf0"):
                r[f"rho_{k}"] = spearmanr(g[MODEL[(k, "1x1")]], g.cf_1x1).statistic
            ii = np.rint((la + 1 - g.lat) / 0.05 - 0.5).astype(int)
            jj = np.rint((g.lon - lo) / 0.05 - 0.5).astype(int)
            for k, col in (("s2", "cf_1x1"), ("clear", MODEL[("clear", "1x1")]), ("qf0", MODEL[("qf0", "1x1")])):
                F = np.full((20, 20), np.nan)
                F[ii, jj] = g[col].values
                for L, v in enumerate(acf(F, maxlag)):
                    r[f"acf_{k}_{L}"] = v
            rows.append(r)
    R = pd.DataFrame(rows)
    for c, reg in enumerate(REGIONS):
        q = R[R.region == reg]
        for k in ("clear", "qf0"):
            ax[c].hist(q[f"rho_{k}"].dropna(), bins=np.linspace(-1, 1, 41), histtype="step", lw=2, color=COL[k],
                       label=f"{LAB[k]} (median {q[f'rho_{k}'].median():.2f})")
        ax[c].axvline(0, color="k", lw=0.8)
        ax[c].set_title(f"{reg}: per-date rank correlation ({len(q)} cell-dates)", fontsize=10)
        ax[c].set_xlabel("Spearman ρ, model P vs Sentinel-2 box clear share")
        ax[c].legend(fontsize=7, loc="upper left")
    lags = 0.05 * 111 * np.arange(maxlag + 1)
    for reg, ls in (("south", "-"), ("north", "--")):
        q = R[R.region == reg]
        for k in ("s2", "clear", "qf0"):
            y = q[[f"acf_{k}_{L}" for L in range(maxlag + 1)]].median()
            ax[2].plot(lags, y.values, ls, color=COL[k], lw=2, label=f"{reg}: {'Sentinel-2' if k == 's2' else LAB[k]}")
    ax[2].axhline(np.exp(-1), color="k", lw=0.8, ls=":")
    ax[2].set_xlabel("lag (km)")
    ax[2].set_ylabel("median autocorrelation of the clear field")
    ax[2].set_title("clear-field autocorrelation (1/e dotted)", fontsize=10)
    ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-valid", type=float, default=0.95)
    a = ap.parse_args()
    m = load(a.min_valid)
    print(f"{len(m):,} box-dates, {m.groupby(['cell_lat', 'cell_lon']).ngroups} cells, {m.date.nunique()} dates")
    t1 = test1(m, os.path.join(PLOTS, "csplus_scale_dependence.png"))
    print(t1.pivot_table(index=["region", "series"], columns="size", values="mean").round(3).to_string())
    t2 = test2_reliability(m, os.path.join(PLOTS, "csplus_point_reliability.png"))
    print(t2.round(3).to_string(index=False))
    R = test2_spatial(m, os.path.join(PLOTS, "csplus_spatial_pattern.png"))
    print(R.groupby("region")[["rho_clear", "rho_qf0"]].median().round(2).to_string())
    for f, d in (("csplus_scale_dependence_2022.csv", t1), ("csplus_point_reliability_2022.csv", t2),
                 ("csplus_spatial_pattern_2022.csv", R)):
        d.round(4).to_csv(os.path.join(CS, f), index=False)


if __name__ == "__main__":
    main()
