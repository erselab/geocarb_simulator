#!/usr/bin/env python
"""Summarise the 1D GERT retrievals (geocarb_1d_retrieval.py).

For every footprint size x integration time: median posterior sigma (XCO2 ppm, XCH4 ppb, XCO ppb), the
standard deviation of the actual errors, and the distribution of normalised errors z = (retrieved - truth) /
posterior sigma (mean, SD, kurtosis excess, fraction |z| > 3). Converged retrievals only.

Outputs (results dir)/summary_1d.csv and plots/clouds/geocarb_1d_{sigma,zdist}.png.
  python scripts/clouds/summarize_geocarb_1d.py [--dir results/clouds/geocarb_1d]
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from scipy import stats  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SIZES = ["3x4", "2x2", "1x2", "1x1"]
LABEL = {"3x4": "7 km (47 km²)", "2x2": "4 km (16 km²)", "1x2": "3 km (8 km²)", "1x1": "2 km (4 km²)"}
GASES = [("xco2", "XCO₂", "ppm"), ("xch4", "XCH₄", "ppb"), ("xco", "XCO", "ppb")]


def load(d):
    fs = sorted(glob.glob(os.path.join(d, "ret_*.nc")))
    keep = ["size", "tint", "converged", "chisq", "iters", "sza", "forest_pct", "tau_o2a_true", "dof"]
    keep += [f"{g}_{s}" for g, _, _ in GASES for s in ("sig", "err", "true")]
    dfs = []
    for f in fs:
        with xr.open_dataset(f) as ds:
            df = ds[keep].to_dataframe().reset_index(drop=True)
            df["file"] = os.path.basename(f)
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(REPO, "results", "clouds", "geocarb_1d"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    df = load(a.dir)
    df["size"] = df["size"].astype(str)
    n_all = len(df)
    conv = df[df.converged.astype(bool)].copy()
    print(f"{n_all} retrievals, {len(conv)} converged ({len(conv) / n_all:.1%}); "
          f"chi2 median {conv.chisq.median():.3f}, iterations median {conv.iters.median():.0f}")

    rows = []
    for (s, t), g in conv.groupby(["size", "tint"]):
        r = dict(size=s, tint=t, n=len(g), n_total=int(((df["size"] == s) & (df.tint == t)).sum()),
                 chi2_med=g.chisq.median(), dof_med=g.dof.median())
        for k, _, _ in GASES:
            z = g[f"{k}_err"] / g[f"{k}_sig"]
            r.update({f"{k}_sig_med": g[f"{k}_sig"].median(), f"{k}_err_sd": g[f"{k}_err"].std(),
                      f"{k}_err_mean": g[f"{k}_err"].mean(), f"{k}_z_mean": z.mean(), f"{k}_z_sd": z.std(),
                      f"{k}_z_kurt": stats.kurtosis(z), f"{k}_z_gt3": float((z.abs() > 3).mean())})
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ["size"] = pd.Categorical(summ["size"], SIZES, ordered=True)
    summ = summ.sort_values(["size", "tint"])
    out_csv = os.path.join(a.dir, f"summary_1d{a.tag}.csv")
    summ.to_csv(out_csv, index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(summ[["size", "tint", "n", "n_total", "chi2_med", "xco2_sig_med", "xco2_err_sd", "xco2_z_sd",
                    "xco2_z_kurt", "xch4_sig_med", "xch4_err_sd", "xch4_z_sd", "xco_sig_med", "xco_err_sd",
                    "xco_z_sd"]].to_string(index=False, float_format="%.3g"))

    os.makedirs(os.path.join(REPO, "plots", "clouds"), exist_ok=True)
    cols = ["#1f4e79", "#2e86c1", "#85c1e9", "#d4ac0d"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (k, nm, u) in zip(axs, GASES):
        for c, s in zip(cols, SIZES):
            g = summ[summ["size"] == s]
            if len(g):
                ax.plot(g.tint, g[f"{k}_sig_med"], "o-", color=c, lw=2, label=LABEL[s])
                ax.plot(g.tint, g[f"{k}_err_sd"], "x", color=c, ms=7)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([5, 10, 20, 40], ["5", "10", "20", "40"])
        ax.set_xlabel("integration time (s)"); ax.set_ylabel(f"{nm} ({u})")
        ax.set_title(f"{nm}: median posterior σ (o), SD of actual error (x)", fontsize=9)
        ax.grid(alpha=.3, which="both")
    axs[0].legend(fontsize=8)
    fig.suptitle("GeoCarb 1D retrievals (single scattering, no keystone), converged soundings")
    fig.tight_layout()
    fig.savefig(os.path.join(REPO, "plots", "clouds", f"geocarb_1d_sigma{a.tag}.png"), dpi=150)

    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    xx = np.linspace(-5, 5, 200)
    for j, (k, nm, u) in enumerate(GASES):
        z = (conv[f"{k}_err"] / conv[f"{k}_sig"]).replace([np.inf, -np.inf], np.nan).dropna()
        ax = axs[0, j]
        ax.hist(z.clip(-6, 6), bins=60, density=True, color="#2e86c1", alpha=.7)
        ax.plot(xx, stats.norm.pdf(xx), "k-", lw=1.5, label="N(0,1)")
        ax.set_title(f"{nm}: z = error / posterior σ  (mean {z.mean():+.2f}, SD {z.std():.2f}, "
                     f"|z|>3 {np.mean(np.abs(z) > 3):.1%})", fontsize=9)
        ax.set_xlabel("z"); ax.legend(fontsize=8)
        ax = axs[1, j]
        for c, s in zip(cols, SIZES):
            zs = (conv.loc[conv["size"] == s, f"{k}_err"] / conv.loc[conv["size"] == s, f"{k}_sig"]).dropna()
            if len(zs) > 3:
                q = np.sort(zs.values)
                p = stats.norm.ppf((np.arange(1, q.size + 1) - .5) / q.size)
                ax.plot(p, q, ".", color=c, ms=3, label=LABEL[s])
        ax.plot([-4, 4], [-4, 4], "k-", lw=1)
        ax.set_xlim(-4, 4); ax.set_ylim(-6, 6)
        ax.set_xlabel("normal quantile"); ax.set_ylabel("z quantile"); ax.set_title(f"{nm} Q–Q", fontsize=9)
        ax.grid(alpha=.3)
    axs[1, 0].legend(fontsize=8, markerscale=3)
    fig.tight_layout()
    fig.savefig(os.path.join(REPO, "plots", "clouds", f"geocarb_1d_zdist{a.tag}.png"), dpi=150)
    print("wrote", out_csv)


if __name__ == "__main__":
    main()
