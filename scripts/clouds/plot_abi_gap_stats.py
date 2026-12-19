"""Plot abi_gap_stats.py output: plots/clouds/abi_gap_sampling.png (longest data-free periods vs sampling)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import argparse

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--csv", default="results/clouds/abi_gap_stats.csv")
ap.add_argument("--out", default="plots/clouds/abi_gap_sampling.png")
ap.add_argument("--thr", nargs="+", default=["0.05", "0.007"],
                help="threshold labels, one per model present in --csv (A-band clear, QF=0 order)")
ap.add_argument("--note", default="thresholds set so each model's 10:30 pass rate matches Sentinel-2's (0.39)")
a = ap.parse_args()
d = pd.read_csv(a.csv)
INK, MUTED, BLUE, VERM, GREY = "#222222", "#666666", "#0072B2", "#D55E00", "#333333"
M = [(m, n, c) for m, n, c in (("clear_all_1x1_c02", "Model: A-band clear, ~2 km", BLUE),
                                ("qf0_all_1x1_c02", "Model: OCO-3 QF=0, ~2 km", VERM)) if f"{m}:five_day" in d]
M = [(m, f"{n} (threshold {t})", c) for (m, n, c), t in zip(M, a.thr)]
S = [("five_day", "Every 5 days\nat 10:30"), ("daily", "Daily\nat 10:30"),
     ("three_daily", "3 a day\n9, 12, 15 h"), ("hourly", "Hourly\n8-16 h")]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#BBBBBB", "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
x = np.arange(len(S))
s2 = d.s2_five_day
ax.errorbar(-0.25, s2.median(), yerr=[[s2.median() - s2.quantile(.1)], [s2.quantile(.9) - s2.median()]],
            fmt="s", color=GREY, ms=8, capsize=4, lw=1.6, label="Sentinel-2, Frankenberg et al. 2024 (2018-21)")
ax.annotate(f"{s2.median():.0f} d", (-0.25, s2.median()), xytext=(-30, 0), textcoords="offset points",
            va="center", ha="right", color=INK, fontsize=9)
for j, (m, lab, c) in enumerate(M):
    med = [d[f"{m}:{k}"].median() for k, _ in S]
    lo = [d[f"{m}:{k}"].quantile(.1) for k, _ in S]
    hi = [d[f"{m}:{k}"].quantile(.9) for k, _ in S]
    xx = x + (j * 0.25 if True else 0)
    ax.errorbar(xx, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt="o", color=c, ms=7, capsize=4,
                lw=1.6, label=lab)
    for xi, v in zip(xx, med):
        ax.annotate(f"{v:.0f} d", (xi, v), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
ax.set_xticks(x + 0.0)
ax.set_xticklabels([s for _, s in S])
ax.set_xlim(-0.7, len(S) - 0.3)
ax.set_ylabel("Mean of the 3 longest data-free periods (days)")
ax.set_ylim(0, 260)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
ax.set_title("Revisit shortens the longest data-free periods\n505 Amazon 1\u00b0 cells, median and 10th\u201390th percentile, 4-year records",
             loc="left", fontsize=10, color=INK)
for m, lab, c in M:
    r = d[[f"{m}:five_day", "s2_five_day"]].corr().iloc[0, 1]
    bx.scatter(d.s2_five_day, d[f"{m}:five_day"], s=9, color=c, alpha=0.55, lw=0, label=f"{lab.split(',')[0]} (r = {r:.2f})")
lim = [0, 300]
bx.plot(lim, lim, color="#BBBBBB", lw=1, zorder=0)
bx.set_xlim(lim); bx.set_ylim(lim)
bx.set_xlabel("Sentinel-2, 2018-21 (days)")
bx.set_ylabel("Model, 5-day sampling at 10:30, 2022-25 (days)")
bx.set_title("Same statistic per cell at Sentinel-2 sampling", loc="left", fontsize=10, color=INK)
bx.legend(frameon=False, fontsize=8.5, loc="upper left")
import textwrap
fig.text(0.01, 0.01, textwrap.fill("A look passes when the cell-mean clear probability exceeds the threshold; " + a.note +
         ". Different years: Sentinel-2 2018-21, ABI models 2022-25.", 190), fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(a.out, dpi=150)
