#!/usr/bin/env python
"""Posterior CO2 / CH4 / CO profiles from the profile-state 1D retrievals (aerosol tau + centroid height retrieved).

Figures (plots/clouds/):
  geocarb_1d_profiles_examples<tag>.png  three soundings (clean, aerosol-loaded, dark surface): prior +/- sigma_prior,
                                         truth, posterior +/- sigma_post for the 7 km (3x4) and 2 km (1x1) footprints
  geocarb_1d_profiles_stats<tag>.png     all converged retrievals: sigma_post / sigma_prior and posterior-minus-truth
                                         (mean, SD) per level vs sigma = p / p_surf, by footprint size
  geocarb_1d_profiles_aerosol<tag>.png   retrieved vs true aerosol optical depth (O2A) and layer centroid pressure
Truth profiles are uniform at the scene column (median-prior run) or read from <gas>_true_lev (ginput-prior run).
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from geocarb_1d_retrieval import reference_atmosphere  # noqa: E402

GASES = (("co2", 1e6, "xco2", "CO$_2$ (ppm)"), ("ch4", 1e9, "xch4", "CH$_4$ (ppb)"), ("co", 1e9, "xco", "CO (ppb)"))
SIZES = ["3x4", "2x2", "1x2", "1x1"]
SIZE_LAB = {"3x4": "7 km", "2x2": "4 km", "1x2": "3 km", "1x1": "2 km"}
SIZE_COL = {"3x4": "#08306b", "2x2": "#2171b5", "1x2": "#4292c6", "1x1": "#9ecae1"}   # one hue, dark = large
PAIR_COL = {"3x4": "#0072B2", "1x1": "#E69F00"}                                    # Okabe-Ito blue / orange
PRIOR_COL, TRUTH_COL, TEXT = "#9a9a9a", "#111111", "#333333"


def load(d):
    keep = ["size", "tint", "sounding", "ps_true", "aod550", "tau_o2a_true", "sza", "albedo_true", "converged",
            "x_ret", "x_prior", "sig_post", "sig_prior", "xco2_true", "xch4_true", "xco_true"]
    parts = []
    for f in sorted(glob.glob(os.path.join(d, "ret_*.nc"))):
        ds = xr.open_dataset(f)
        extra = [v for v in ds.data_vars if v.endswith("_true_lev")]
        x = ds[keep + extra].load()
        x = x.assign(date=("ret", np.full(ds.sizes["ret"], ds.attrs["date"])),
                     chunk=("ret", np.full(ds.sizes["ret"], int(ds.attrs["chunk"]))))
        parts.append(x); ds.close()
    return xr.concat(parts, "ret")


def levels(ds, gas):
    names = list(ds.sv.values.astype(str))
    return [names.index(f"{gas}_level_{i}") for i in range(20)]


def truth_levels(ds, gas, fac, key):
    if f"{gas}_true_lev" in ds:
        return ds[f"{gas}_true_lev"].values
    return np.repeat(ds[f"{key}_true"].values[:, None] / fac, 20, axis=1)


def style(ax):
    ax.grid(True, color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(REPO, "results/clouds/geocarb_1d_profile"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--tint", type=float, default=10.0)
    a = ap.parse_args()
    ds = load(a.dir)
    ds = ds.isel(ret=np.flatnonzero(ds.converged.values.astype(bool)))
    sig = reference_atmosphere(p_surface_pa=1e5).p_levels / 1e5
    os.makedirs(os.path.join(REPO, "plots/clouds"), exist_ok=True)
    size = ds["size"].values.astype(str); tint = ds.tint.values

    # ---------- examples: clean / aerosol-loaded / dark surface (chosen on the 7 km, tint retrievals) ----------
    base = np.flatnonzero((size == "3x4") & (tint == a.tint))
    tau = ds.tau_o2a_true.values[base]; alb = ds.albedo_true.values[base, 2]
    picks = {"clean (lowest AOD)": base[np.argmin(tau)], "aerosol-loaded (highest AOD)": base[np.argmax(tau)],
             "dark surface (lowest 2.1 $\\mu$m albedo)": base[np.argmin(np.where(alb > 0, alb, np.inf))]}
    fig, axes = plt.subplots(3, 3, figsize=(11, 11.5), sharey="row")
    for r, (lab, i3) in enumerate(picks.items()):
        key = (ds["date"].values[i3], ds["chunk"].values[i3], ds.sounding.values[i3])
        same = np.flatnonzero((ds["date"].values == key[0]) & (ds["chunk"].values == key[1]) &
                              (ds.sounding.values == key[2]) & (tint == a.tint))
        p = sig * float(ds.ps_true.values[i3]) / 100.0
        for c, (gas, fac, k, xl) in enumerate(GASES):
            ax = axes[r, c]; style(ax); idx = levels(ds, gas)
            xp, sp = ds.x_prior.values[i3, idx] * fac, ds.sig_prior.values[i3, idx] * fac
            ax.fill_betweenx(p, xp - sp, xp + sp, color=PRIOR_COL, alpha=0.18, lw=0, label="prior $\\pm1\\sigma$")
            ax.plot(xp, p, color=PRIOR_COL, lw=1.5)
            ax.plot(truth_levels(ds.isel(ret=[i3]), gas, fac, k)[0] * fac, p, color=TRUTH_COL, lw=1.5, ls="--",
                    label="truth")
            for j in same:
                s = size[j]
                if s not in PAIR_COL:
                    continue
                xr_, sr = ds.x_ret.values[j, idx] * fac, ds.sig_post.values[j, idx] * fac
                ax.fill_betweenx(p, xr_ - sr, xr_ + sr, color=PAIR_COL[s], alpha=0.22, lw=0)
                ax.plot(xr_, p, color=PAIR_COL[s], lw=2, marker="o", ms=3,
                        label=f"posterior {SIZE_LAB[s]} $\\pm1\\sigma$")
            ax.set_ylim(p.max() * 1.01, 0)
            if r == 2:
                ax.set_xlabel(xl, color=TEXT, fontsize=9)
            if c == 0:
                ax.set_ylabel("pressure (hPa)", color=TEXT, fontsize=9)
        axes[r, 0].set_title(f"{lab}: {key[0]}  SZA {float(ds.sza.values[i3]):.0f}$^\\circ$, "
                             f"$\\tau_{{O2A}}$ {float(ds.tau_o2a_true.values[i3]):.2f}, "
                             f"albedo 0.86/1.6/2.1 $\\mu$m {ds.albedo_true.values[i3, 0]:.2f}/"
                             f"{ds.albedo_true.values[i3, 1]:.2f}/{ds.albedo_true.values[i3, 2]:.2f}",
                             loc="left", fontsize=9, color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"1D profile retrievals (aerosol $\\tau$ and height in the state), {a.tint:g} s", y=0.995,
                 fontsize=11, color=TEXT)
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.972), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    f1 = os.path.join(REPO, f"plots/clouds/geocarb_1d_profiles_examples{a.tag}.png"); fig.savefig(f1, dpi=150)
    plt.close(fig)

    # ---------- statistics over all converged retrievals at tint ----------
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.5), sharey=True)
    for c, (gas, fac, k, xl) in enumerate(GASES):
        idx = levels(ds, gas)
        for s in SIZES:
            m = np.flatnonzero((size == s) & (tint == a.tint))
            sub = ds.isel(ret=m)
            ratio = np.median(sub.sig_post.values[:, idx] / sub.sig_prior.values[:, idx], axis=0)
            err = (sub.x_ret.values[:, idx] - truth_levels(sub, gas, fac, k)) * fac
            axes[0, c].plot(ratio, sig, color=SIZE_COL[s], lw=2, label=SIZE_LAB[s])
            axes[1, c].plot(err.mean(0), sig, color=SIZE_COL[s], lw=2, label=f"{SIZE_LAB[s]} mean")
            if s in ("3x4", "1x1"):
                axes[1, c].plot(err.std(0), sig, color=SIZE_COL[s], lw=1.2, ls=":", label=f"{SIZE_LAB[s]} SD")
        axes[0, c].axvline(1, color=PRIOR_COL, lw=1)
        axes[1, c].axvline(0, color=PRIOR_COL, lw=1)
        axes[0, c].set_xlabel(f"median $\\sigma_{{post}}/\\sigma_{{prior}}$, {xl.split(' ')[0]}", color=TEXT, fontsize=9)
        axes[1, c].set_xlabel(f"posterior $-$ truth, {xl}", color=TEXT, fontsize=9)
        for r in (0, 1):
            style(axes[r, c]); axes[r, c].set_ylim(1.02, 0)
    axes[0, 0].set_ylabel("$\\sigma = p / p_{surf}$", color=TEXT, fontsize=9)
    axes[1, 0].set_ylabel("$\\sigma = p / p_{surf}$", color=TEXT, fontsize=9)
    axes[0, 2].legend(frameon=False, fontsize=8, loc="lower left")
    axes[1, 2].legend(frameon=False, fontsize=8, loc="lower right")
    n = int(((size == "3x4") & (tint == a.tint)).sum())
    fig.suptitle(f"Posterior profiles, all converged retrievals ({n} soundings per footprint, {a.tint:g} s)",
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    f2 = os.path.join(REPO, f"plots/clouds/geocarb_1d_profiles_stats{a.tag}.png"); fig.savefig(f2, dpi=150)
    plt.close(fig)

    # ---------- aerosol parameters ----------
    names = list(ds.sv.values.astype(str)); ih = names.index("height_aerosol")
    log_tau = "log_tau_aerosol" in names                                    # --log-tau runs store ln(tau)
    it = names.index("log_tau_aerosol" if log_tau else "tau_aerosol")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for s in ("3x4", "1x1"):
        m = np.flatnonzero((size == s) & (tint == a.tint))
        sub = ds.isel(ret=m)
        tau_ret = np.exp(sub.x_ret.values[:, it]) if log_tau else sub.x_ret.values[:, it]
        axes[0].scatter(sub.tau_o2a_true.values, tau_ret, s=9, alpha=0.5, color=PAIR_COL[s],
                        edgecolor="none", label=SIZE_LAB[s])
        dp = (sub.ps_true.values - sub.x_ret.values[:, ih]) / 100.0          # retrieved centroid, hPa above surface
        axes[1].scatter(sub.tau_o2a_true.values, dp, s=9, alpha=0.5, color=PAIR_COL[s], edgecolor="none",
                        label=SIZE_LAB[s])
    mx = float(ds.tau_o2a_true.values.max()) * 1.05
    axes[0].plot([0, mx], [0, mx], color=TRUTH_COL, lw=1, ls="--", label="1:1")
    axes[0].axhline(0.05, color=PRIOR_COL, lw=1, label="prior 0.05")
    axes[1].axhline(150, color=TRUTH_COL, lw=1, ls="--", label="truth (150 hPa)")
    axes[1].axhline(200, color=PRIOR_COL, lw=1, label="prior (200 hPa)")
    axes[0].set_xlabel("true $\\tau$ (O2A)", color=TEXT); axes[0].set_ylabel("retrieved $\\tau$", color=TEXT)
    axes[1].set_xlabel("true $\\tau$ (O2A)", color=TEXT)
    axes[1].set_ylabel("retrieved centroid height above surface (hPa)", color=TEXT)
    for ax in axes:
        style(ax); ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Aerosol state elements in the profile retrievals ({a.tint:g} s)", fontsize=11, color=TEXT)
    fig.tight_layout()
    f3 = os.path.join(REPO, f"plots/clouds/geocarb_1d_profiles_aerosol{a.tag}.png"); fig.savefig(f3, dpi=150)
    print("wrote", f1, f2, f3, sep="\n")


if __name__ == "__main__":
    main()
