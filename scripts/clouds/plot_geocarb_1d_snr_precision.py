#!/usr/bin/env python
"""Posterior sigma vs continuum SNR for the 1D GERT retrievals (geocarb_1d_retrieval.py output).

Rows: one per run directory (default: scale-factor and profile state vectors, the no-scatter runs).
Columns: XCO2 (vs CO2_weak continuum SNR), XCH4 and XCO (vs CH4_CO continuum SNR).
Points are converged retrievals coloured by footprint size; black line = median sigma in log-SNR bins;
the fitted log-log slope is printed in each panel (a purely noise-limited retrieval gives -1;
prior-limited retrievals flatten towards 0).

Usage: plot_geocarb_1d_snr_precision.py [--dirs DIR1,DIR2] [--labels L1,L2] [--tag TAG]
"""
import argparse, glob
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = ["3x4", "2x2", "1x2", "1x1"]
SIZE_LAB = {"3x4": "7 km", "2x2": "4 km", "1x2": "3 km", "1x1": "2 km"}
SIZE_COL = {"3x4": "#08306b", "2x2": "#2171b5", "1x2": "#4292c6", "1x1": "#9ecae1"}   # one hue, dark = large
GASES = [("xco2", "XCO$_2$", "ppm", "CO2_weak"),
         ("xch4", "XCH$_4$", "ppb", "CH4_CO"),
         ("xco", "XCO", "ppb", "CH4_CO")]


def load(d):
    keep = ["size", "tint", "converged", "cont_snr", "median_snr", "xco2_sig", "xch4_sig", "xco_sig",
            "xco2_err", "xch4_err", "xco_err"]
    parts = [xr.open_dataset(f)[keep].load() for f in sorted(glob.glob(f"{d}/ret_*.nc"))]
    ds = xr.concat(parts, "ret")
    return ds.isel(ret=ds.converged.values.astype(bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="results/clouds/geocarb_1d,results/clouds/geocarb_1d_profile")
    ap.add_argument("--labels", default="scale-factor state,profile state")
    ap.add_argument("--tag", default="noscatter")
    a = ap.parse_args()
    dirs, labels = a.dirs.split(","), a.labels.split(",")

    fig, axes = plt.subplots(len(dirs), 3, figsize=(13, 4.2 * len(dirs)), squeeze=False)
    print(f"{'run':22s} {'gas':5s} {'slope':>6s}  {'sigma*SNR/100 (median)':>22s}")
    scat = set()                                  # aerosol_scatter attribute of each run, for the title
    for r, (d, lab) in enumerate(zip(dirs, labels)):
        ds = load(d)
        scat.add(int(ds.attrs.get("aerosol_scatter", 0)))
        sizes = ds["size"].values
        for c, (g, glab, unit, band) in enumerate(GASES):
            ax = axes[r, c]
            snr = ds.cont_snr.sel(band=band).values
            sig = ds[f"{g}_sig"].values
            ok = np.isfinite(snr) & np.isfinite(sig) & (sig > 0)
            for s in SIZES:
                m = ok & (sizes == s)
                ax.scatter(snr[m], sig[m], s=3, alpha=0.25, color=SIZE_COL[s], edgecolor="none",
                           rasterized=True, label=SIZE_LAB[s])
            ls, lg = np.log10(snr[ok]), np.log10(sig[ok])
            edges = np.linspace(np.percentile(ls, 0.5), np.percentile(ls, 99.5), 16)
            idx = np.digitize(ls, edges)
            cen, med, lo, hi = [], [], [], []
            for i in range(1, len(edges)):
                m = idx == i
                if m.sum() < 20:
                    continue
                cen.append(10 ** (0.5 * (edges[i - 1] + edges[i])))
                q = np.percentile(sig[ok][m], [10, 50, 90])
                lo.append(q[0]); med.append(q[1]); hi.append(q[2])
            ax.plot(cen, med, color="black", lw=2, label="bin median")
            ax.plot(cen, lo, color="black", lw=0.8, ls=":")
            ax.plot(cen, hi, color="black", lw=0.8, ls=":", label="10–90%")
            b, a0 = np.polyfit(ls, lg, 1)
            # 1/SNR reference through the median point
            x0, y0 = np.median(snr[ok]), np.median(sig[ok])
            xr_ = np.array([snr[ok].min(), snr[ok].max()])
            ax.plot(xr_, y0 * x0 / xr_, color="#E69F00", lw=1.5, ls="--", label="$\\propto$ 1/SNR")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.text(0.97, 0.95, f"fitted slope {b:.2f}\nn = {ok.sum()}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
            ax.set_xlabel(f"{band} continuum SNR")
            ax.set_ylabel(f"{glab} posterior σ ({unit})")
            ax.set_title(f"{glab}: {lab}", fontsize=11)
            ax.grid(True, which="major", color="0.9", lw=0.6)
            print(f"{lab:22s} {g:5s} {b:6.2f}  {np.median(sig[ok] * snr[ok] / 100):22.3f}")
            # by size: slope within each size (only tint and scene vary)
            for s in SIZES:
                m = ok & (sizes == s)
                bs = np.polyfit(np.log10(snr[m]), np.log10(sig[m]), 1)[0]
                print(f"{'':22s}   {SIZE_LAB[s]:5s} slope {bs:5.2f}  median σ {np.median(sig[m]):.3g}")
    from matplotlib.lines import Line2D
    h, l = axes[0, 0].get_legend_handles_labels()
    h[:4] = [Line2D([], [], ls="", marker="o", ms=6, color=SIZE_COL[s]) for s in SIZES]   # proxies, not the plotted points
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    aer = {frozenset({0}): "no aerosol scattering", frozenset({1}): "with aerosol scattering"}.get(
        frozenset(scat), "mixed aerosol settings")
    fig.suptitle(f"1D GERT retrievals, {aer}: posterior σ vs SNR "
                 "(all integration times 5–40 s, converged only)", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = f"plots/clouds/geocarb_1d_snr_precision_{a.tag}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
