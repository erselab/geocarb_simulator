"""Simplified Sentinel-2 comparison: fully cloud-free 2 km footprints (Frankenberg et al. 2024) lie between OCO-3
'A-band clear' and OCO-3 QF=0 for single (~2 km) soundings over forest at 10-11 LST.

Reads results/clouds/frankenberg_comparison.csv (frankenberg_comparison.py). Left: Eastern Amazon by month.
Right: every forest region-month with >= MIN_DAYS OCO-3 overpass days, OCO-3 A-band clear and QF=0 vs Sentinel-2.
Writes plots/clouds/sentinel2_bracket.png.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MIN_DAYS = 5
C_AB, C_QF, C_S2, C_ABI = "#0072B2", "#009E73", "black", "0.55"

T = pd.read_csv(os.path.join(REPO, "results", "clouds", "frankenberg_comparison.csv"))
T = T[T.s2_cf2000.notna()]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(width_ratios=[1.45, 1]),
                             constrained_layout=True)

e = T[T.region == "Eastern Amazon"].set_index("month").sort_index()
ok = e.oco3_1x1_days >= MIN_DAYS
m = e.index.values
a1.fill_between(m, 100 * e.oco3_qf0_2km, 100 * e.oco3_1x1, color=C_AB, alpha=0.08, lw=0)
for col, c, ls, mk, lab in (("oco3_1x1", C_AB, "-", "o", "OCO-3 A-band clear"),
                            ("abi_coinc_2km", C_ABI, "--", "D", "ABI 2 km pixel clear"),
                            ("s2_cf2000", C_S2, "-", "s", "Sentinel-2 2 km cloud-free"),
                            ("oco3_qf0_2km", C_QF, "-", "o", "OCO-3 QF = 0")):
    y = 100 * e[col]
    a1.plot(m, y, ls=ls, color=c, lw=2.2 if c != C_ABI else 1.5, zorder=3, marker=mk, ms=6, label=lab)
    if col == "s2_cf2000":
        a1.plot(m, y, mk, color=c, ms=6, zorder=4)
    else:  # filled markers: >= MIN_DAYS OCO-3 overpass days in that month; open: fewer
        a1.plot(m[ok], y[ok], mk, color=c, ms=6, zorder=4)
        a1.plot(m[~ok], y[~ok], mk, color=c, mfc="white", ms=6, zorder=4)
a1.set_xticks(range(1, 13), list("JFMAMJJASOND"))
a1.set_xlim(0.6, 12.4)
a1.set_ylim(0, 80)
a1.set_ylabel("% of ~2 km footprints passing / cloud-free")
a1.set_title("Eastern Amazon forest, 10–11 LST, by month")
a1.grid(alpha=0.3)
a1.legend(loc="upper left", frameon=False, fontsize=10, title="open markers: < 5 OCO-3 overpass days",
          title_fontsize=9, alignment="left")

r = T[T.oco3_1x1_days >= MIN_DAYS]
a2.plot([0, 80], [0, 80], color="0.5", lw=1, ls=":")
a2.scatter(100 * r.s2_cf2000, 100 * r.oco3_1x1, s=30, color=C_AB, label="OCO-3 A-band clear", zorder=3,
           edgecolor="white", lw=0.5)
a2.scatter(100 * r.s2_cf2000, 100 * r.oco3_qf0_2km, s=30, color=C_QF, label="OCO-3 QF = 0", zorder=3,
           edgecolor="white", lw=0.5)
above = (r.oco3_1x1 > r.s2_cf2000).mean()
below = (r.oco3_qf0_2km < r.s2_cf2000).mean()
a2.text(0.03, 0.97, f"A-band clear above Sentinel-2: {100 * above:.0f} %\nQF = 0 below Sentinel-2: {100 * below:.0f} %"
        f"\n({len(r)} region-months, 6 forest regions)", transform=a2.transAxes, va="top", fontsize=10)
a2.set_xlim(0, 45)
a2.set_ylim(0, 80)
a2.set_xlabel("Sentinel-2 2 km cloud-free (%)")
a2.set_ylabel("OCO-3 single soundings passing (%)")
a2.set_title("All forest regions and months")
a2.legend(loc="lower right", frameon=False, fontsize=10)
a2.grid(alpha=0.3)
a2.annotate("1:1", (42, 42), xytext=(-4, -12), textcoords="offset points", fontsize=9, color="0.4")

out = os.path.join(REPO, "plots", "clouds", "sentinel2_bracket.png")
fig.savefig(out, dpi=200)
print(out, f"n={len(r)} above={above:.2f} below={below:.2f}",
      "median QF0/S2", round(float(np.nanmedian(r.oco3_qf0_2km / r.s2_cf2000)), 2),
      "median AB/S2", round(float(np.nanmedian(r.oco3_1x1 / r.s2_cf2000)), 2))
