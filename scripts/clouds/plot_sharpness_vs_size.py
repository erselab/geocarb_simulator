"""How decisive (sharp) the screening models are at each footprint size, from held-out (day-grouped CV) predictions
of the final texture models (ABI mask + band-2 texture, GOES-16+19).

a) QF=0 and b) A-band clear: where the windows that actually passed fall in predicted probability.
c) expected / observed number of passing windows (sum of P over sum of passes) for both targets.
Prints the same numbers for forest (EBF >= 70 %) and the Brier skill score as a check.
Writes plots/clouds/sharpness_vs_size.png.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PRED = os.path.join(REPO, "results", "clouds", "predictor")
SIZES = [("1x1", "~2 km"), ("1x2", "~3 km"), ("2x2", "~4 km"), ("3x4", "~7 km")]
TARGETS = [("qf0_all", "QF = 0"), ("abp", "A-band clear")]
EDGES = [0, 0.2, 0.5, 0.8, 1.0001]
BANDS = ["P < 0.2", "0.2–0.5", "0.5–0.8", "P ≥ 0.8"]
COLS = ["#DCE9F5", "#9DC3E6", "#3E86C4", "#0B4F8A"]
C_T = {"qf0_all": "#009E73", "abp": "#0072B2"}


def path(tgt, sh):
    if sh == "3x4":
        name = {"qf0_all": "qf0_all", "abp": "abp12"}[tgt]
        return f"{PRED}/window_inst_inst_g16g19_c02_{name}_cv_predictions.parquet"
    name = {"qf0_all": "qf0_all", "abp": "abp_all"}[tgt]
    return f"{PRED}/window_inst_{sh}_inst_g16g19_c02_{name}_cv_predictions.parquet"


def stats(y, p):
    share = np.histogram(p[y == 1], EDGES)[0] / max(1, (y == 1).sum())
    bs = np.mean((p - y) ** 2)
    return dict(share=share, ratio=p.sum() / y.sum(), rate=y.mean(), bss=1 - bs / (y.mean() * (1 - y.mean())),
                hit50=share[2:].sum())


R = {}
for tgt, _ in TARGETS:
    for sh, _ in SIZES:
        d = pd.read_parquet(path(tgt, sh), columns=["y", "pred", "modis_ebf_pct"])
        y, p = d.y.values.astype(float), d.pred.values.astype(float)
        f = d.modis_ebf_pct.values >= 70
        R[tgt, sh] = stats(y, p)
        R[tgt, sh, "forest"] = stats(y[f], p[f])
        a, b = R[tgt, sh], R[tgt, sh, "forest"]
        print(f"{tgt:8s} {sh}: n={len(y):,} rate {a['rate']:.3f} BSS {a['bss']:.3f} P>=0.5 among passes "
              f"{a['hit50']:.2f} sumP/obs {a['ratio']:.3f} | forest rate {b['rate']:.3f} BSS {b['bss']:.3f} "
              f"P>=0.5 {b['hit50']:.2f} sumP/obs {b['ratio']:.3f}")

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw=dict(width_ratios=[1, 1, 0.75]),
                         constrained_layout=True)
for ax, (tgt, tname) in zip(axes[:2], TARGETS):
    for k, (sh, lab) in enumerate(SIZES):
        left = 0.0
        for j, s in enumerate(R[tgt, sh]["share"]):
            ax.barh(k, 100 * s, left=100 * left, color=COLS[j], height=0.62, edgecolor="white", lw=1.5,
                    label=BANDS[j] if k == 0 else None)
            if s >= 0.08:
                ax.text(100 * (left + s / 2), k, f"{100 * s:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if j >= 2 else "0.15")
            left += s
    ax.set_yticks(range(4), [lab for _, lab in SIZES])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of windows that passed")
    ax.set_title(f"{'ab'[TARGETS.index((tgt, tname))]}) {tname}: predicted P of windows that passed", fontsize=11)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(1.05, -0.2), frameon=False, fontsize=10,
               title="held-out predicted probability", title_fontsize=10)

ax = axes[2]
for i, (tgt, tname) in enumerate(TARGETS):
    r = [R[tgt, sh]["ratio"] for sh, _ in SIZES]
    ax.plot(r, np.arange(4) + (i - 0.5) * 0.18, "o", color=C_T[tgt], ms=8, label=tname)
ax.axvline(1, color="0.4", lw=1, ls=":")
ax.set_yticks(range(4), [lab for _, lab in SIZES])
ax.invert_yaxis()
ax.set_xlim(0.9, 1.1)
ax.set_xlabel("ΣP / observed passes")
ax.set_title("c) Totals: expected vs observed", fontsize=11)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=10, ncol=2)
ax.grid(axis="x", alpha=0.3)

out = os.path.join(REPO, "plots", "clouds", "sharpness_vs_size.png")
fig.savefig(out, dpi=200)
print(out)
