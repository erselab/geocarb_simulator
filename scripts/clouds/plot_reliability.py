"""Reliability diagrams for the cross-validated window models (standard or pure-land).

Reads the out-of-fold CV predictions written by prototype_window_predictor.py and plots
observed clear rate against mean predicted probability in 20 equal-width bins, for
each target (A-band clear, selected, QF=0) and footprint size, for all windows and for
forest windows (MODIS evergreen broadleaf >= 70%). The lower strip of each panel shows
the share of windows in each bin (log scale). Also writes the binned table and the
expected calibration error (ECE, window-weighted mean |obs - pred|) per model.

    python scripts/clouds/plot_reliability.py [--pure-land]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = "/gpfs/fs2/scratch/scrowel3_lab/geocarb_simulator"
PRED = f"{ROOT}/results/clouds/predictor"
SIZES = [("1x1", "~2 km"), ("1x2", "~3 km"), ("2x2", "~4 km"), ("3x4", "~7 km")]
TARGETS = [("abp", "A-band clear"), ("clear", "Selected for retrieval"), ("qf0", "QF = 0")]
COLORS = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]
EDGES = np.linspace(0, 1, 21)


def fname(shape, stage, pl):
    tgt = {"abp": "abp12", "clear": "clear12", "qf0": "qf0_all"}[stage] if shape == "3x4" else f"{stage}_all"
    sh = "" if shape == "3x4" else f"_{shape}"
    return f"{PRED}/window_inst{sh}_inst_g16g19{pl}_{tgt}_cv_predictions.parquet"


def binned(y, p):
    k = np.clip(np.digitize(p, EDGES) - 1, 0, len(EDGES) - 2)
    n = np.bincount(k, minlength=20)
    sp = np.bincount(k, p, minlength=20)
    sy = np.bincount(k, y, minlength=20)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n, sp / n, sy / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pure-land", action="store_true")
    a = ap.parse_args()
    pl = "_pureland" if a.pure_land else ""
    rows = []
    fig = plt.figure(figsize=(14, 9.6))
    gs = fig.add_gridspec(4, 3, height_ratios=[3, 1, 3, 1], hspace=0.08, wspace=0.18)
    for j, (stage, tlabel) in enumerate(TARGETS):
        for r, (subset, slabel) in enumerate([("all", "All windows"), ("forest", "Forest (EBF ≥ 70%)")]):
            ax = fig.add_subplot(gs[2 * r, j])
            axh = fig.add_subplot(gs[2 * r + 1, j], sharex=ax)
            ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", zorder=0)
            for (shape, slab), c in zip(SIZES, COLORS):
                f = fname(shape, stage, pl)
                if not os.path.exists(f):
                    print("missing", f)
                    continue
                t = pq.read_table(f, columns=["y", "pred", "modis_ebf_pct"]).to_pandas()
                if subset == "forest":
                    t = t[t.modis_ebf_pct >= 70]
                y, p = t.y.to_numpy(float), t.pred.to_numpy(float)
                n, mp, oy = binned(y, p)
                ok = n >= 200
                ece = np.nansum(n * np.abs(oy - mp)) / n.sum()
                ax.plot(mp[ok], oy[ok], "o-", color=c, ms=3.5, lw=1.4,
                        label=f"{slab}  (obs {y.mean()*100:.1f}%, pred {p.mean()*100:.1f}%, ECE {ece*100:.2f})")
                axh.step(EDGES[:-1], n / n.sum(), where="post", color=c, lw=1.2)
                for b in range(20):
                    rows.append(dict(target=stage, size=shape, subset=subset, bin_lo=EDGES[b], n=int(n[b]),
                                     pred=mp[b], obs=oy[b]))
                rows.append(dict(target=stage, size=shape, subset=subset, bin_lo=-1, n=int(n.sum()),
                                 pred=p.mean(), obs=y.mean(), ece=ece))
                print(stage, shape, subset, f"n={len(y)} ECE={ece*100:.2f} pts", flush=True)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("auto")
            ax.grid(alpha=0.3); ax.tick_params(labelbottom=False)
            ax.legend(fontsize=7, loc="upper left", frameon=False)
            if r == 0:
                ax.set_title(tlabel, fontsize=12)
            if j == 0:
                ax.set_ylabel(f"{slabel}\nobserved rate")
                axh.set_ylabel("share", fontsize=8)
            axh.set_yscale("log"); axh.set_ylim(1e-4, 1); axh.grid(alpha=0.3)
            if r == 1:
                axh.set_xlabel("predicted probability")
            else:
                axh.tick_params(labelbottom=False)
    kind = "pure-land" if a.pure_land else "standard"
    fig.suptitle(f"Reliability of cross-validated window models ({kind}; GOES-16+19, OCO-3 Dec 2021–Sep 2026, "
                 "grouped by day)\nbins with ≥ 200 windows; ECE = window-weighted mean |obs − pred| in points",
                 fontsize=11)
    out = f"{ROOT}/plots/clouds/reliability_window_models{pl}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    pd.DataFrame(rows).to_csv(f"{ROOT}/results/clouds/reliability_window_models{pl}.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
