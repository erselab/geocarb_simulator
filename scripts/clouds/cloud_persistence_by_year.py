#!/usr/bin/env python
"""Year-to-year stability of the hourly-record persistence results.

Reads the monthly stats_record_YYYY-MM.npz files written by cloud_persistence.py and, for each year,
scores damped persistence with rho fitted on the OTHER years (as skill_cv in cloud_persistence_summary.py),
pooled over local hours. Also reports the yearly mean of the variable, so a level shift (e.g. the
GOES-16 -> GOES-19 switch in April 2025) shows up separately from a change in persistence.

  python scripts/clouds/cloud_persistence_by_year.py [--out results/clouds/persistence] [--tag ""]

Writes <out>/by_year_record.csv and plots/clouds/persistence_by_year{tag}_<var>.png.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cloud_persistence_summary as cps

REGS = ["All land", "Forest (EBF>=70%)", "Western Amazon", "Eastern Amazon", "Guiana Shield", "Atlantic Forest",
        "Cerrado", "Southern S. America"]
LAGS_MIN = [60, 120, 180]
SCALE = 0.25


def by_year(meta, S):
    years = sorted({y for y, _ in S})
    Y = {y: sum(S[k] for k in S if k[0] == y).sum(axis=3) for y in years}  # pool local hours
    tot = sum(Y.values())
    rows = []
    for y in years:
        sy, so = Y[y], tot - Y[y]
        with np.errstate(invalid="ignore", divide="ignore"):
            rho = so[..., 5] / so[..., 3]
            mse = (rho ** 2 * sy[..., 3] - 2 * rho * sy[..., 5] + sy[..., 4])
            skill = 1 - mse / sy[..., 4]
            mean = sy[..., 7] / sy[..., 0]
        for iv, v in enumerate(meta["vars"]):
            for isc, sc in enumerate(meta["scales"]):
                for ir, rg in enumerate(meta["regions"]):
                    for il, lg in enumerate(meta["lags"]):
                        rows.append(dict(var=v, scale=float(sc), region=rg, year=y,
                                         lag_min=24 * 60 if lg == -1 else lg * meta["step"],
                                         n=float(sy[iv, isc, ir, il, 0]), rho_other=float(rho[iv, isc, ir, il]),
                                         skill_cv=float(skill[iv, isc, ir, il]), mean=float(mean[iv, isc, ir, il])))
    return pd.DataFrame(rows)


def fig(df, var, tag):
    d = df[(df["var"] == var) & np.isclose(df.scale, SCALE)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cols = plt.cm.tab10(np.arange(len(REGS)))
    for c, rg in zip(cols, REGS):
        r = d[d.region == rg]
        if r.empty:
            continue
        for lg, ls in zip(LAGS_MIN, ["-", "--", ":"]):
            q = r[r.lag_min == lg].sort_values("year")
            ax[0].plot(q.year, q.skill_cv, ls, color=c, marker="o", ms=3, label=rg if lg == 60 else None)
        q = r[r.lag_min == LAGS_MIN[0]].sort_values("year")
        ax[1].plot(q.year, q["mean"], "-", color=c, marker="o", ms=3)
    for a in ax:
        a.axvspan(2024.75, 2025.25, color="0.9", zorder=0)
        a.set_xticks(sorted(d.year.unique()))
        a.set_xlabel("year")
        a.grid(alpha=0.3)
    ax[0].set_ylabel(f"damped-persistence skill ({SCALE}°, rho from other years)")
    ax[0].set_title("solid 1 h, dashed 2 h, dotted 3 h", fontsize=9)
    ax[1].set_ylabel("yearly mean")
    ax[1].set_title(cps.VLABEL.get(var, var) + "  (shading: GOES-19 from Apr 2025)", fontsize=9)
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    f = os.path.join(cps.PLOTS, f"persistence_by_year{tag}_{var}.png")
    fig.savefig(f, dpi=150)
    plt.close(fig)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cps.OUT = a.out or cps.OUT
    meta, S, _, nf = cps.load("record")
    df = by_year(meta, S)
    df.to_csv(os.path.join(cps.OUT, "by_year_record.csv"), index=False)
    for v in meta["vars"]:
        print(fig(df, v, a.tag))
    print(f"{nf} months -> by_year_record.csv")


if __name__ == "__main__":
    main()
