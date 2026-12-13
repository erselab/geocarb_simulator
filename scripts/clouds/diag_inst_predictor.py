#!/usr/bin/env python
"""Diagnostics of the instantaneous-ABI window predictor (prototype_window_predictor.py --features inst).

1. Diurnal / seasonal fidelity: observed OCO-3 vs out-of-fold predicted clear fraction by local solar hour and season,
   for all land and for tropical Americas forest (EBF >= 70%, lat -30..25), with the number of overpass days per point
   and the bias of using ABI directly.
2. Transfer across periods: train on one period (Dec 2021-Nov 2022) and test on the other (Dec 2022-Dec 2024), and the
   reverse, to check that the ABI -> OCO-3 relation does not depend on the year it was learned from.

Outputs: plots/clouds/diag_inst_<target>.png, results/clouds/predictor/diag_inst_<target>_{hourly.csv,transfer.json}
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, os.path.dirname(__file__))
from prototype_qf_predictor import SEASON_NAME, SEASON_OF  # noqa: E402

COL = {1: "#1f77b4", 4: "#2ca02c", 7: "#d62728", 10: "#ff7f0e"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="clear12", choices=["clear12", "clear10", "abp12", "abp10"])
    ap.add_argument("--min-days", type=int, default=8)
    a = ap.parse_args()
    d = "results/clouds/predictor"
    P = pd.read_parquet(f"{d}/window_inst_inst_{a.target}_cv_predictions.parquet")
    abicol = [c for c in P if c.startswith("inst_")][0]
    P["hour"] = np.floor(P.lst).astype(int)
    P["season"] = P.month.map(SEASON_OF)
    forest = (P.modis_ebf_pct >= 70) & P.lat.between(-30, 25)

    # ------------------------------------------------------------ 1. hourly by season
    rows = []
    for name, q in (("all land", P), ("forest", P[forest])):
        g = q.groupby(["season", "hour"]).agg(n=("y", "size"), days=("day", "nunique"), obs=("y", "mean"),
                                              pred=("pred", "mean"), abi=(abicol, "mean")).reset_index()
        g["set"] = name
        rows.append(g)
    H = pd.concat(rows, ignore_index=True)
    H.to_csv(f"{d}/diag_inst_{a.target}_hourly.csv", index=False)
    ok = H.days >= a.min_days
    for name in ("all land", "forest"):
        q = H[ok & (H.set == name)]
        w = q.n / q.n.sum()
        print(f"{name}: hourly bias pred-obs mean {100 * np.sum(w * (q.pred - q.obs)):+.2f} pts, "
              f"RMS {100 * np.sqrt(np.sum(w * (q.pred - q.obs) ** 2)):.2f} pts, max |bias| "
              f"{100 * np.max(np.abs(q.pred - q.obs)):.1f} pts; ABI-direct RMS "
              f"{100 * np.sqrt(np.sum(w * (q.abi - q.obs) ** 2)):.1f} pts")

    # ------------------------------------------------------------ 2. transfer across periods
    W = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/windows_inst/windows_3x4_????-??.parquet"))],
                  ignore_index=True)
    W = W[W.inst_all3.notna()].reset_index(drop=True)
    W["cos_sza"] = np.cos(np.radians(W.sza))
    W["y"] = (W["n_abp_clear" if a.target.startswith("abp") else "n_clear"] >= int(a.target[-2:])).astype(int)
    feats = (["sza", "cos_sza", "lst", "month", "glint", "land_min"]
             + [c for c in W if c.startswith(("modis_", "alb_", "sig_", "inst_")) and c != "inst_dt_min"])
    first = W.tai93 < (pd.Timestamp("2022-12-01") - pd.Timestamp("1993-01-01")).total_seconds()
    fw = (W.modis_ebf_pct >= 70) & W.lat.between(-30, 25)
    out = {}
    for name, tr in (("train 2021-12..2022-11, test 2022-12..2024-12", first),
                     ("train 2022-12..2024-12, test 2021-12..2022-11", ~first)):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100,
                                           l2_regularization=1.0, categorical_features=[feats.index("month")],
                                           random_state=0)
        m.fit(W.loc[tr, feats].astype(np.float32), W.y[tr])
        te = ~tr
        p = m.predict_proba(W.loc[te, feats].astype(np.float32))[:, 1]
        y = W.y[te].values
        f = fw[te].values
        r = dict(n_test=int(te.sum()), auc=roc_auc_score(y, p),
                 brier_skill=1 - brier_score_loss(y, p) / brier_score_loss(y, np.full(len(y), y.mean())),
                 obs=float(y.mean()), pred=float(p.mean()),
                 forest_auc=roc_auc_score(y[f], p[f]), forest_obs=float(y[f].mean()), forest_pred=float(p[f].mean()))
        out[name] = r
        print(name, {k: round(v, 4) for k, v in r.items()})
    json.dump(out, open(f"{d}/diag_inst_{a.target}_transfer.json", "w"), indent=1)

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(2, 4, figsize=(19, 8), sharex=True)
    for r, name in enumerate(("all land", "forest")):
        for c, se in enumerate(SEASON_NAME):
            ax = axes[r, c]
            q = H[(H.set == name) & (H.season == se)]
            good = q.days >= a.min_days
            ax.plot(q.hour + 0.5, 100 * q.obs, "o", color="k", mfc="none", label="OCO-3 observed")
            ax.plot(q.hour[good] + 0.5, 100 * q.pred[good], "-", color=COL[se], lw=2, label="model (out-of-fold)")
            ax.plot(q.hour[good] + 0.5, 100 * q.abi[good], ":", color="0.4", label=f"ABI direct ({abicol})")
            for _, z in q.iterrows():
                ax.text(z.hour + 0.5, 0.97, int(z.days), transform=ax.get_xaxis_transform(), ha="center",
                        va="top", fontsize=6.5, color="k" if z.days >= a.min_days else "0.6")
            ax.set(title=f"{name}: {SEASON_NAME[se]}", xlim=(6, 18.5), ylim=(0, None))
            ax.grid(alpha=0.3)
            if c == 0:
                ax.set_ylabel(f"% windows {'all 12' if a.target.endswith('12') else '≥10 of 12'} clear")
            if r == 1:
                ax.set_xlabel("local solar time (h)")
    axes[0, 0].legend(fontsize=7.5, loc="center left")
    tr_txt = "; ".join(f"{k}: AUC {v['auc']:.3f}, skill {v['brier_skill']:.2f}, obs {100 * v['obs']:.1f}% "
                       f"pred {100 * v['pred']:.1f}%" for k, v in out.items())
    fig.suptitle(f"Instantaneous-ABI window predictor ({a.target}), Dec 2021-Dec 2024: diurnal fidelity by season "
                 f"(numbers: overpass days; model shown where ≥ {a.min_days})\n{tr_txt}", fontsize=9.5)
    fig.tight_layout()
    o = f"plots/clouds/diag_inst_{a.target}.png"
    fig.savefig(o, dpi=130)
    print("wrote", o)


if __name__ == "__main__":
    main()
