#!/usr/bin/env python
"""Natural experiment in Frankenberg et al. (2024)'s own Sentinel-2 data: does sampling more often shorten
the longest data-free periods?

Cells where two Sentinel-2 relative orbits overlap are seen on two 5-day phases (about every 2.5 days on
average) instead of one. For each such cell (2018-21, the paper's per-site cf_2000 files) we compare the
statistic of their Fig. 4 (mean of the 3 longest gaps between passing days, cf_2000 > 0.02) using all dates
with the same statistic using one track only (mean over the two tracks). No model is involved.

The ABI QF=0 model is then sampled the same way in the same cells (2022-25, one 10:30 LST look on the cell's
two Sentinel-2 phases vs one), with the same-day-calibrated thresholds (0.006 south, 0.014 north), to check
that it responds to the extra looks as the observations do.

  python scripts/clouds/s2_two_track_experiment.py
"""
import argparse
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from abi_gap_stats import S2_DIR, load, pick, top3  # noqa: E402

MODEL = "qf0_all_1x1_c02"


def phase(dates):
    return np.asarray(dates, "datetime64[D]").astype(int) % 5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thr", type=float, default=0.006, help="model threshold, cells with lat < 0")
    ap.add_argument("--thr-north", type=float, default=0.014, help="model threshold, cells with lat >= 0")
    ap.add_argument("--years", nargs="+", default=["2022", "2023", "2024", "2025"])
    ap.add_argument("--out", default="results/clouds/s2_two_track_experiment.csv")
    ap.add_argument("--fig", default="plots/clouds/s2_two_track_experiment.png")
    a = ap.parse_args()

    ds = load(a.years, MODEL)
    p = ds[f"p_{MODEL}"].values
    k, near = pick(ds["lst"].values, 10.5)
    p1030 = np.take_along_axis(np.isfinite(p) & (p > -1), k[:, None, :], 1)[:, 0, :] & near   # look exists
    pv = np.take_along_axis(np.nan_to_num(p, nan=-1.0), k[:, None, :], 1)[:, 0, :]
    mdates = ds["date"].values
    mph = phase(mdates)

    rows = []
    for c, (la, lo) in enumerate(zip(ds.cell_lat.values.round(1), ds.cell_lon.values.round(1))):
        f = os.path.join(S2_DIR, f"S2_{la:.1f}_{lo:.1f}.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, parse_dates=["Date"]).drop_duplicates("Date")
        ph = phase(d.Date.values)
        vc = pd.Series(ph).value_counts()
        if len(vc) < 2 or vc.iloc[1] < 0.3 * vc.iloc[0]:
            continue                                    # one track only
        ka, kb = vc.index[:2]
        ok = d.cf_2000.values > 0.02
        s_full = top3(d.Date.values[ok & np.isin(ph, [ka, kb])])
        s_one = np.nanmean([top3(d.Date.values[ok & (ph == kk)]) for kk in (ka, kb)])
        th = a.thr_north if la >= 0 else a.thr
        mok = p1030[:, c] & (pv[:, c] > th)
        m_full = top3(mdates[mok & np.isin(mph, [ka, kb])])
        m_one = np.nanmean([top3(mdates[mok & (mph == kk)]) for kk in (ka, kb)])
        rows.append(dict(lat=la, lon=lo, n_s2=len(d), offset=int((kb - ka) % 5), s2_both=s_full, s2_one=s_one,
                         model_both=m_full, model_one=m_one, s2_pass=ok.mean()))
    r = pd.DataFrame(rows)
    r["s2_ratio"] = r.s2_both / r.s2_one
    r["model_ratio"] = r.model_both / r.model_one
    r.to_csv(a.out, index=False)

    n = len(r)
    print(f"{n} two-track cells (Sentinel-2 2018-21; model {a.years[0]}-{a.years[-1]}, thr {a.thr} S / {a.thr_north} N)")
    for src in ("s2", "model"):
        print(f"  {src:6s} one track {r[f'{src}_one'].median():5.0f} d  both tracks {r[f'{src}_both'].median():5.0f} d  "
              f"ratio median {r[f'{src}_ratio'].median():.2f}  shorter in {(r[f'{src}_ratio'] < 1).mean():.0%} of cells")
    rr = r[["s2_ratio", "model_ratio"]].dropna()
    print(f"  per-cell r(ratio S2, ratio model) {rr.corr().iloc[0, 1]:.2f}")

    # figure
    S2C, MC = "#333333", "#d95f02"
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw=dict(width_ratios=[1.15, 1]))
    lim = np.nanpercentile(r[["s2_one", "model_one"]].values, 99) * 1.08
    ax[0].plot([0, lim], [0, lim], color="#bbbbbb", lw=1, zorder=0)
    ax[0].scatter(r.s2_one, r.s2_both, s=14, color=S2C, alpha=0.7, lw=0,
                  label=f"Sentinel-2, Frankenberg et al. 2024 (median ratio {r.s2_ratio.median():.2f})")
    ax[0].scatter(r.model_one, r.model_both, s=14, color=MC, alpha=0.6, lw=0,
                  label=f"Model, OCO-3 QF=0, 10:30 LST (median ratio {r.model_ratio.median():.2f})")
    ax[0].set(xlim=(0, lim), ylim=(0, lim), xlabel="One Sentinel-2 track, every 5 days (days)",
              ylabel="Both tracks, ~every 2.5 days (days)")
    ax[0].set_title(f"Mean of the 3 longest data-free periods, {n} two-track cells", loc="left", fontsize=11)
    ax[0].legend(frameon=False, fontsize=9, loc="upper left")
    bins = np.linspace(0.3, 1.3, 26)
    ax[1].hist(r.s2_ratio.dropna(), bins=bins, color=S2C, alpha=0.75, label="Sentinel-2 (2018-21)")
    ax[1].hist(r.model_ratio.dropna(), bins=bins, histtype="step", lw=2, color=MC, label="Model (2022-25)")
    ax[1].axvline(1, color="#bbbbbb", lw=1)
    ax[1].set(xlabel="Both tracks / one track", ylabel="Cells")
    ax[1].set_title("A second look shortens the longest gaps", loc="left", fontsize=11)
    ax[1].legend(frameon=False, fontsize=9, loc="upper right")
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, textwrap.fill("Cells where two Sentinel-2 relative orbits overlap, from the paper's own per-site files "
             "(cf_2000 > 0.02 passes). Model sampled on each cell's two Sentinel-2 5-day phases; "
             f"thresholds {a.thr} south / {a.thr_north} north of the equator.", 200), fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(a.fig, dpi=150)
    print("wrote", a.fig)


if __name__ == "__main__":
    main()
