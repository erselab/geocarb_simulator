#!/usr/bin/env python
"""Paired comparison of two 1D GERT retrieval runs (geocarb_1d_retrieval.py) on the same soundings.

Rows are matched by file and position (same date/chunk, sounding, size, integration time; checked). Reports per run:
convergence rate; then on retrievals converged in BOTH runs: median posterior sigma, SD and mean of the actual error,
z = error / sigma (SD, |z| > 3), and the paired sigma ratio B/A by footprint size and by true O2A aerosol optical depth.

  python scripts/clouds/compare_geocarb_1d.py --a results/clouds/geocarb_1d --b results/clouds/geocarb_1d_scatter \
      --labels "no scattering" "scattering" --tag scatter_vs_noscatter
Outputs (b dir)/compare_<tag>.csv and plots/clouds/geocarb_1d_compare_<tag>.png.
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

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SIZES = ["1x1", "1x2", "2x2", "3x4"]
LABEL = {"1x1": "~2 km", "1x2": "~3 km", "2x2": "~4 km", "3x4": "~7 km"}
GASES = [("xco2", "XCO₂", "ppm"), ("xch4", "XCH₄", "ppb"), ("xco", "XCO", "ppb")]
KEEP = ["sounding", "size", "tint", "converged", "chisq", "iters", "tau_o2a_true", "aod550", "forest_pct"]
KEEP += [f"{g}_{s}" for g, _, _ in GASES for s in ("sig", "err")]
TAU_BINS = [0, 0.02, 0.05, 0.1, 0.2, 10]


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "ret_*.nc"))):
        with xr.open_dataset(f) as ds:
            df = ds[KEEP].to_dataframe().reset_index(drop=True)
        df["size"] = df["size"].astype(str)
        out[os.path.basename(f)] = df
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    common = sorted(set(A) & set(B))
    rows = []
    for f in common:
        x, y = A[f], B[f]
        if len(x) != len(y) or not ((x.sounding.values == y.sounding.values).all()
                                    and (x["size"].values == y["size"].values).all()
                                    and (x.tint.values == y.tint.values).all()):
            raise SystemExit(f"rows do not match in {f}")
        m = x.add_suffix("_a").join(y.drop(columns=["sounding", "size", "tint", "tau_o2a_true", "aod550",
                                                    "forest_pct"]).add_suffix("_b"))
        m["file"] = f
        rows.append(m)
    M = pd.concat(rows, ignore_index=True).rename(columns={"size_a": "size", "tint_a": "tint",
                                                           "tau_o2a_true_a": "tau", "aod550_a": "aod550",
                                                           "forest_pct_a": "forest_pct"})
    la, lb = a.labels
    ca, cb = M.converged_a.astype(bool), M.converged_b.astype(bool)
    print(f"{len(common)} files, {len(M)} paired retrievals; converged: {la} {ca.mean():.1%}, {lb} {cb.mean():.1%}, "
          f"both {(ca & cb).mean():.1%}")
    print(f"iterations median ({la} / {lb}): {M.iters_a.median():.0f} / {M.iters_b.median():.0f}; "
          f"chi2 median {M.chisq_a[ca].median():.3f} / {M.chisq_b[cb].median():.3f}")
    for lab, c in ((la, ca), (lb, cb)):
        nc = M[~c].groupby(pd.cut(M.tau[~c], TAU_BINS)).size() / M.groupby(pd.cut(M.tau, TAU_BINS)).size()
        print(f"  {lab}: non-converged share by true O2A tau: " +
              ", ".join(f"{iv}: {v:.1%}" for iv, v in nc.items()))
    P = M[ca & cb].copy()

    out = []
    for s in SIZES + ["all"]:
        g = P if s == "all" else P[P["size"] == s]
        r = dict(size=s, n=len(g))
        for k, _, _ in GASES:
            for suf in ("a", "b"):
                z = g[f"{k}_err_{suf}"] / g[f"{k}_sig_{suf}"]
                r[f"{k}_sig_med_{suf}"] = g[f"{k}_sig_{suf}"].median()
                r[f"{k}_err_sd_{suf}"] = g[f"{k}_err_{suf}"].std()
                r[f"{k}_err_mean_{suf}"] = g[f"{k}_err_{suf}"].mean()
                r[f"{k}_z_sd_{suf}"] = z.std()
                r[f"{k}_z_gt3_{suf}"] = float((z.abs() > 3).mean())
            r[f"{k}_sig_ratio_med"] = (g[f"{k}_sig_b"] / g[f"{k}_sig_a"]).median()
        out.append(r)
    T = pd.DataFrame(out)
    csv = os.path.join(a.b, f"compare_{a.tag}.csv")
    T.to_csv(csv, index=False, float_format="%.4g")
    with pd.option_context("display.width", 220, "display.max_columns", 60):
        for k, nm, u in GASES:
            print(f"\n{nm} ({u}), converged in both:")
            print(T[["size", "n", f"{k}_sig_med_a", f"{k}_sig_med_b", f"{k}_sig_ratio_med", f"{k}_err_sd_a",
                     f"{k}_err_sd_b", f"{k}_err_mean_a", f"{k}_err_mean_b", f"{k}_z_sd_a", f"{k}_z_sd_b",
                     f"{k}_z_gt3_a", f"{k}_z_gt3_b"]].to_string(index=False, float_format="%.3g"))
    P["tau_bin"] = pd.cut(P.tau, TAU_BINS)
    print("\nmedian sigma ratio B/A by true O2A aerosol optical depth (all sizes, all times):")
    tb = P.groupby("tau_bin", observed=True).agg(n=("tau", "size"), **{
        f"{k}": (f"{k}_sig_b", lambda v, k=k: np.median(v / P.loc[v.index, f"{k}_sig_a"])) for k, _, _ in GASES})
    print(tb.to_string(float_format="%.3f"))

    # figure: row 1 paired sigma (B vs A), coloured by true tau; row 2 actual-error SD and median sigma by size
    fig, axs = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for j, (k, nm, u) in enumerate(GASES):
        ax = axs[0, j]
        sc = ax.scatter(P[f"{k}_sig_a"], P[f"{k}_sig_b"], c=np.log10(P.tau.clip(1e-3)), s=4, cmap="viridis",
                        vmin=-2.5, vmax=-0.5, rasterized=True)
        lo, hi = np.nanpercentile(np.r_[P[f"{k}_sig_a"], P[f"{k}_sig_b"]], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], "k-", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"posterior σ, {la} ({u})"); ax.set_ylabel(f"posterior σ, {lb} ({u})")
        ax.set_title(f"{nm}: median ratio {lb}/{la} = {T.iloc[-1][f'{k}_sig_ratio_med']:.2f}", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax = axs[1, j]
        xs = np.arange(4)
        for suf, lab, col, off in (("a", la, "#7F8C8D", -0.12), ("b", lb, "#0072B2", 0.12)):
            v = T.set_index("size").loc[SIZES]
            ax.plot(xs + off, v[f"{k}_sig_med_{suf}"], "o", color=col, ms=8, label=f"{lab}: median σ")
            ax.plot(xs + off, v[f"{k}_err_sd_{suf}"], "x", color=col, ms=9, mew=2, label=f"{lab}: SD of error")
        ax.set_xticks(xs, [LABEL[s] for s in SIZES]); ax.set_yscale("log")
        ax.set_ylabel(f"{nm} ({u})"); ax.grid(alpha=0.3, which="both")
        ax.set_title(f"{nm}: all integration times pooled", fontsize=10)
    axs[1, 0].legend(fontsize=8)
    fig.colorbar(sc, ax=axs[0, :], label="log₁₀ true O₂A aerosol optical depth", shrink=0.8)
    fig.suptitle(f"GeoCarb 1D retrievals, paired: {lb} vs {la} ({len(P):,} retrievals converged in both)")
    png = os.path.join(REPO, "plots", "clouds", f"geocarb_1d_compare_{a.tag}.png")
    fig.savefig(png, dpi=150)
    print("wrote", csv, png)


if __name__ == "__main__":
    main()
