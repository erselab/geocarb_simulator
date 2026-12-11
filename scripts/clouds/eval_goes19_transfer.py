#!/usr/bin/env python
"""Does the screening model trained on GOES-16 (Dec 2021-Dec 2024) work on GOES-19 (GOES-East since April 2025)?

Applies the saved models (results/clouds/models/window_inst_<target>.joblib, fit_window_model.py) to the coincident
OCO-3/ABI windows of later months (oco3_abi_matchups.py output for 2025-2026, which uses GOES-19) and compares the
scores with the GOES-16 period-transfer test (diag_inst_predictor.py): AUC, Brier skill, observed vs predicted clear
fraction overall, over forest, by month and by local hour, and reliability.

Output: results/clouds/predictor/goes19_transfer.json, plots/clouds/goes19_transfer.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", default="2026-02,2026-03,2026-04,2026-05,2026-06,2026-07,2026-08,2026-09")
    ap.add_argument("--targets", default="abp12,abp10,clear12,clear10")
    ap.add_argument("--inst-dir", default="results/clouds/predictor/windows_inst")
    a = ap.parse_args()
    files = [f for m in a.months.split(",") for f in glob.glob(os.path.join(a.inst_dir, f"windows_3x4_{m}.parquet"))]
    W = pd.concat([pd.read_parquet(f).assign(ym=os.path.basename(f)[12:19]) for f in sorted(files)], ignore_index=True)
    W = W[W.inst_all3.notna()].reset_index(drop=True)
    W["cos_sza"] = np.cos(np.radians(W.sza))
    forest = (W.modis_ebf_pct >= 70) & W.lat.between(-30, 25)
    print(f"{len(W):,} GOES-19 windows from {W.ym.nunique()} months, {W.day.nunique()} days", flush=True)
    res, P = {}, {}
    for t in a.targets.split(","):
        d = joblib.load(f"results/clouds/models/window_inst_{t}.joblib")
        y = (W["n_abp_clear" if t.startswith("abp") else "n_clear"] >= int(t[-2:])).astype(int).values
        p = d["model"].predict_proba(W[d["features"]].astype(np.float32))[:, 1]
        P[t] = (y, p)
        r = dict(n=int(len(W)), auc=roc_auc_score(y, p),
                 brier_skill=1 - brier_score_loss(y, p) / brier_score_loss(y, np.full(len(y), y.mean())),
                 obs=float(y.mean()), pred=float(p.mean()),
                 forest_auc=roc_auc_score(y[forest], p[forest]) if 0 < y[forest].mean() < 1 else None,
                 forest_obs=float(y[forest].mean()), forest_pred=float(p[forest].mean()))
        g = pd.DataFrame(dict(ym=W.ym, y=y, p=p)).groupby("ym").agg(obs=("y", "mean"), pred=("p", "mean"))
        r["by_month"] = {k: dict(obs=float(v.obs), pred=float(v.pred)) for k, v in g.iterrows()}
        tr = json.load(open(f"results/clouds/predictor/diag_inst_{t}_transfer.json"))
        r["goes16_transfer_auc"] = [v["auc"] for v in tr.values()]
        r["goes16_transfer_skill"] = [v["brier_skill"] for v in tr.values()]
        res[t] = r
        print(f"{t}: AUC {r['auc']:.3f} (GOES-16 transfer {min(r['goes16_transfer_auc']):.3f}-"
              f"{max(r['goes16_transfer_auc']):.3f}), skill {r['brier_skill']:.2f}, obs {100 * r['obs']:.1f}% pred "
              f"{100 * r['pred']:.1f}%; forest obs {100 * r['forest_obs']:.1f}% pred {100 * r['forest_pred']:.1f}%",
              flush=True)
    json.dump(res, open("results/clouds/predictor/goes19_transfer.json", "w"), indent=1, default=float)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for t, (y, p) in P.items():
        b = np.digitize(p, np.linspace(0, 1, 11))
        c = pd.DataFrame(dict(b=b, y=y, p=p)).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        axes[0].plot(c.p, c.y, "o-", label=t)
        g = pd.DataFrame(dict(ym=W.ym, y=y, p=p)).groupby("ym").agg(obs=("y", "mean"), pred=("p", "mean"))
        axes[1].plot(range(len(g)), 100 * g.obs, "o", mfc="none", color=axes[0].lines[-1].get_color())
        axes[1].plot(range(len(g)), 100 * g.pred, "-", color=axes[0].lines[-1].get_color(), label=t)
        axes[1].set_xticks(range(len(g)), g.index, rotation=45, fontsize=8)
        h = pd.DataFrame(dict(h=np.floor(W.lst), y=y, p=p, f=forest)).query("f").groupby("h").agg(
            obs=("y", "mean"), pred=("p", "mean"), n=("y", "size"))
        h = h[h.n >= 200]
        axes[2].plot(h.index + 0.5, 100 * h.obs, "o", mfc="none", color=axes[0].lines[-1].get_color())
        axes[2].plot(h.index + 0.5, 100 * h.pred, "-", color=axes[0].lines[-1].get_color(), label=t)
    axes[0].plot([0, 1], [0, 1], "k:")
    axes[0].set(xlabel="predicted", ylabel="observed", title="Reliability on GOES-19 windows")
    axes[1].set(ylabel="% clear", title="By month: observed (o), predicted (—)")
    axes[2].set(xlabel="local solar time (h)", ylabel="% clear", title="Forest by local hour", xlim=(6, 18))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Screening model trained on GOES-16 (Dec 2021-Dec 2024) applied to GOES-19 OCO-3 windows "
                 f"({', '.join(sorted(W.ym.unique()))})", fontsize=11)
    fig.tight_layout()
    fig.savefig("plots/clouds/goes19_transfer.png", dpi=120)
    print("wrote plots/clouds/goes19_transfer.png")


if __name__ == "__main__":
    main()
