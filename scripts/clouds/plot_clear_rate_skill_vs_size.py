"""Summary figure: observed pass rate and Brier skill of the window screening models vs footprint size.

Numbers are the cross-validated results recorded in docs/CLOUD_EXPERIMENTS.md:
- pass rates: E17 reliability run (OCO-3 Dec 2021-Sep 2026, GOES-16+19), plots/clouds/reliability_window_models.png;
- Brier skill: E22 "complete texture CV" table (ABI only vs ABI + band-2 texture).
Writes plots/clouds/clear_rate_skill_vs_size.png.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SIZE = [2, 3, 4, 7]  # km: OCO-3 1x1, 1x2, 2x2, 3x4 windows
TARGETS = ["A-band clear", "selected", "QF = 0"]
COL = {"A-band clear": "#0072B2", "selected": "#E69F00", "QF = 0": "#009E73"}

RATE = {  # % of windows passing; (all land, forest EBF >= 70 %)
    "A-band clear": ([39.5, 36.7, 33.8, 29.2], [31.3, 26.7, 22.0, 15.8]),
    "selected": ([24.6, 22.5, 20.6, 17.5], [9.0, 7.3, 5.9, 4.3]),
    "QF = 0": ([15.3, 12.8, 10.3, 6.5], [4.3, 3.3, 2.6, 1.6]),
}
BSS = {  # (ABI only, + texture), all land then forest
    "all": {"A-band clear": ([.652, .654, .659, .657], [.684, .688, .697, .699]),
            "selected": ([.637, .635, .632, .606], [.669, .671, .671, .645]),
            "QF = 0": ([.529, .487, .435, .345], [.572, .530, .480, .387])},
    "forest": {"A-band clear": ([.603, .598, .603, .617], [.663, .666, .680, .707]),
               "selected": ([.458, .460, .468, .471], [.534, .540, .556, .557]),
               "QF = 0": ([.428, .414, .400, .350], [.513, .499, .488, .432])},
}

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
for t in TARGETS:
    a, f = RATE[t]
    ax[0].plot(SIZE, a, "-o", color=COL[t], lw=2, ms=7)
    ax[0].plot(SIZE, f, "--s", color=COL[t], lw=2, ms=6, mfc="white")
    ax[0].annotate(t, (7, a[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10)
ax[0].set(title="Windows passing (observed OCO-3)", ylabel="% of land windows", ylim=(0, 42))
ax[0].legend(handles=[Line2D([], [], color="0.3", ls="-", marker="o", label="all land"),
                      Line2D([], [], color="0.3", ls="--", marker="s", mfc="white", label="forest (EBF ≥ 70 %)")],
             frameon=False, loc="upper right", fontsize=9)
for k, (zone, title) in enumerate([("all", "Brier skill, all land"), ("forest", "Brier skill, forest")]):
    for t in TARGETS:
        abi, tex = BSS[zone][t]
        ax[k + 1].plot(SIZE, abi, ":o", color=COL[t], lw=1.5, ms=6, mfc="white")
        ax[k + 1].plot(SIZE, tex, "-o", color=COL[t], lw=2, ms=7)
        ax[k + 1].annotate(t, (7, tex[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10)
    ax[k + 1].set(title=title, ylabel="Brier skill score", ylim=(0.3, 0.75))
ax[1].legend(handles=[Line2D([], [], color="0.3", ls="-", marker="o", label="ABI mask + 0.5 km texture"),
                      Line2D([], [], color="0.3", ls=":", marker="o", mfc="white", label="ABI mask only")],
             frameon=False, loc="lower left", fontsize=9)
for a_ in ax:
    a_.set_xticks(SIZE, ["~2", "~3", "~4", "~7"])
    a_.set_xlim(1.5, 9.3)
    a_.set_xlabel("footprint size (km)")
    a_.grid(alpha=0.3)
out = os.path.join(REPO, "plots", "clouds", "clear_rate_skill_vs_size.png")
fig.savefig(out, dpi=200)
print(out)

# Pass rate alone (for the slide that pairs with plots/clouds/sharpness_vs_size.png)
fig2, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
for t in TARGETS:
    a, f = RATE[t]
    ax.plot(SIZE, a, "-o", color=COL[t], lw=2, ms=7)
    ax.plot(SIZE, f, "--s", color=COL[t], lw=2, ms=6, mfc="white")
    ax.annotate(t, (7, a[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10)
ax.set(title="Windows passing (observed OCO-3, Dec 2021–Sep 2026)", ylabel="% of land windows", ylim=(0, 42))
ax.legend(handles=[Line2D([], [], color="0.3", ls="-", marker="o", label="all land"),
                   Line2D([], [], color="0.3", ls="--", marker="s", mfc="white", label="forest (EBF ≥ 70 %)")],
          frameon=False, loc="upper right", fontsize=9)
ax.set_xticks(SIZE, ["~2", "~3", "~4", "~7"])
ax.set_xlim(1.5, 9.3)
ax.set_xlabel("footprint size (km)")
ax.grid(alpha=0.3)
out2 = os.path.join(REPO, "plots", "clouds", "clear_rate_vs_size.png")
fig2.savefig(out2, dpi=200)
print(out2)
