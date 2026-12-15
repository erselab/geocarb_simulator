"""Fit sigma = a / (1 + b SNR^c) to the 1D GERT retrievals and compare with the E13 (Moore/O'Brien) curves.

Each run's posterior sigma (converged, all sizes and integration times) is fitted in log space against the band
continuum SNR the E13 curve uses (1.61 um for XCO2, 2.32 um for XCH4 and XCO). Where the data never reach the
low-SNR plateau the fit collapses to a power law k SNR^-c (a, b -> large, a/b = k); the printout gives both.

Output: plots/clouds/geocarb_1d_snr_fits.png and results/clouds/geocarb_1d_snr_fits.csv.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_geocarb_1d_snr_precision import load  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GASES = [("xco2", "XCO$_2$", "ppm", "CO2_weak", "1.61 µm"),
         ("xch4", "XCH$_4$", "ppb", "CH4_CO", "2.32 µm"),
         ("xco", "XCO", "ppb", "CH4_CO", "2.32 µm")]
E13 = {"xco2": (10.0, 0.068, 0.915), "xch4": (100.0, 0.36, 0.852)}
RUNS = [("profile_ginput_v3", "profile, ginput prior", "#0072B2"),
        ("profile_scatter_v3", "profile, median prior", "#56B4E9"),
        ("ginput_v3", "scale factor, ginput prior", "#D55E00"),
        ("scatter_v3", "scale factor, median prior", "#E69F00")]
# the two scale-factor fits agree to <1 %: plot one, labelled for both (both are fitted and written to the CSV)
PLOT = {"profile_ginput_v3": "profile, ginput prior", "profile_scatter_v3": "profile, median prior",
        "ginput_v3": "scale factor (either prior)"}
REF = RUNS[0][0]


def logmodel(s, la, lb, c):
    return la - np.log1p(np.exp(lb) * s**c)


def fit(snr, sig):
    p, _ = curve_fit(logmodel, snr, np.log(sig), p0=[np.log(50.0), np.log(0.2), 0.9], maxfev=50000)
    return p


def binned(snr, sig, nb=14):
    ls = np.log10(snr)
    e = np.linspace(np.percentile(ls, 1), np.percentile(ls, 99), nb + 1)
    i = np.digitize(ls, e)
    c, m = [], []
    for k in range(1, nb + 1):
        w = i == k
        if w.sum() >= 30:
            c.append(10 ** np.median(ls[w])); m.append(np.median(sig[w]))
    return np.array(c), np.array(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="plots/clouds/geocarb_1d_snr_fits.png")
    a = ap.parse_args()

    data = {r: load(os.path.join(REPO, "results/clouds", f"geocarb_1d_{r}")) for r, _, _ in RUNS}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2), sharex="col",
                             gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.06, wspace=0.25))
    rows, fits = [], {}
    for j, (g, glab, unit, band, wl) in enumerate(GASES):
        top, bot = axes[0, j], axes[1, j]
        eqs = []
        for r, lab, col in RUNS:
            ds = data[r]
            snr = ds.cont_snr.sel(band=band).values; sig = ds[f"{g}_sig"].values
            ok = np.isfinite(snr) & np.isfinite(sig) & (sig > 0) & (snr > 0)
            snr, sig = snr[ok], sig[ok]
            p = fit(snr, sig); fits[(r, g)] = p
            A, B, C = np.exp(p[0]), np.exp(p[1]), p[2]
            pl = np.polyfit(np.log(snr), np.log(sig), 1)
            rms = float(np.std(np.log(sig) - logmodel(snr, *p)))
            lo, hi = np.percentile(snr, [1, 99])
            rows.append(dict(run=r, gas=g, snr_band=band, a=A, b=B, c=C, a_over_b=A / B,
                             power_k=np.exp(pl[1]), power_c=-pl[0], rms_log=rms, snr_p1=lo, snr_p99=hi,
                             n=len(snr)))
            if r not in PLOT:
                continue
            s = np.geomspace(lo, hi, 200)
            top.plot(s, np.exp(logmodel(s, *p)), color=col, lw=2, label=PLOT[r], zorder=3)
            bc, bm = binned(snr, sig)
            top.plot(bc, bm, ls="none", marker="o", ms=5, mfc="white", mec=col, mew=1.4, zorder=4)
            eq = (f"{A:.3g}/(1+{B:.3g} SNR$^{{{C:.2f}}}$)" if A < 1e3     # finite plateau
                  else f"{A / B:.3g} SNR$^{{-{C:.3f}}}$")
            eqs.append((eq, col))
        if g in E13:
            ea, eb, ec = E13[g]
            s = np.geomspace(10, 1000, 200)
            top.plot(s, ea / (1 + eb * s**ec), color="0.15", lw=1.6, ls="--",
                     label="E13 curve (Moore et al. 2018 / O'Brien et al. 2016)")
        # bottom: each curve relative to the profile/ginput fit
        pr = fits[(REF, g)]
        for k, (eq, col) in enumerate(eqs + ([(f"{ea:g}/(1+{eb:g} SNR$^{{{ec:g}}}$)", "0.15")] if g in E13 else [])):
            top.text(0.97, 0.97 - 0.075 * k, eq, transform=top.transAxes, ha="right", va="top", fontsize=9.5,
                     color=col)
        for r, lab, col in RUNS:
            if r not in PLOT:
                continue
            row = [x for x in rows if x["run"] == r and x["gas"] == g][0]
            s = np.geomspace(row["snr_p1"], row["snr_p99"], 200)
            bot.plot(s, np.exp(logmodel(s, *fits[(r, g)]) - logmodel(s, *pr)), color=col, lw=2)
        if g in E13:
            ref = [x for x in rows if x["run"] == REF and x["gas"] == g][0]
            s = np.geomspace(ref["snr_p1"], ref["snr_p99"], 200)
            bot.plot(s, (ea / (1 + eb * s**ec)) / np.exp(logmodel(s, *pr)), color="0.15", lw=1.6, ls="--")
        bot.axhline(1, color="0.6", lw=0.8)
        for ax in (top, bot):
            ax.set_xscale("log"); ax.grid(True, which="both", color="0.92", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        top.set_yscale("log")
        top.set_title(f"{glab}", fontsize=12)
        top.set_ylabel(f"posterior σ ({unit})")
        bot.set_ylabel("ratio to profile,\nginput-prior fit")
        bot.set_xlabel(f"continuum SNR, {wl}")
    axes[1, 0].set_ylim(0.3, 2.6); axes[1, 1].set_ylim(0.3, 2.6); axes[1, 2].set_ylim(0.3, 2.6)
    h, l = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="0.4", mew=1.4)); l.append("binned median of retrievals")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.045), fontsize=10)
    fig.suptitle("SNR → random-error precision: fits to the 1D GERT retrievals vs the E13 curve "
                 "(converged, all sizes and 5–40 s pooled)", fontsize=12)
    out = os.path.join(REPO, a.out)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    csv = os.path.join(REPO, "results/clouds/geocarb_1d_snr_fits.csv")
    pd.DataFrame(rows).to_csv(csv, index=False, float_format="%.6g")
    print(pd.DataFrame(rows)[["run", "gas", "a", "b", "c", "a_over_b", "power_k", "power_c", "rms_log"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("wrote", out, csv, sep="\n")


if __name__ == "__main__":
    main()
