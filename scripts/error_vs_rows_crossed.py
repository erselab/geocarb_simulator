"""Retrieval error vs local keystone amplitude ("rows crossed"), matched 1 km albedo-correlation runs (2026-11-24).

Four arms, all 4 bands, realistic prior, albedo correlation 1 km, noise seed 1, lmfast:
  joint-block 3-row bins, no keystone / keystone; single-row per-row, no keystone / keystone.

x-axis: rows crossed (gd_polynomials.rows_crossed -- how many physical rows a detector row's dispersion trace spans
across its columns) evaluated at each retrieved position eta, for each FPA, then the MAX over the four FPAs. The
keystone null sits at a different eta in every band (FPA0/1 near eta 0.1-0.2, FPA2 near -0.95, FPA3 near -0.5), so
no position is keystone-free in all bands; the worst band is the relevant measure of how mixed a tile is. The
no-keystone arms are plotted on the same axis as controls (their keystone is off; the axis is just position).
y: RMSE vs truth in bins of rows crossed (quantile bins of the per-row keystone arm's positions).
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/scratch/scrowel3_lab/gert")
from geocarb_gert.gd_polynomials import rows_crossed, xy_to_wavelength_slit, eta_of_s, N_PX  # noqa: E402

# reuse file lists / collect() / truth from the posterior-sigma comparison without running its report
_src = (REPO / "scripts/posterior_sigma_comparison.py").read_text().split("data = {}")[0]
_ns = {"__file__": str(REPO / "scripts/posterior_sigma_comparison.py"), "__name__": "psc"}
exec(_src, _ns)
collect, ARMS_ALL = _ns["collect"], _ns["ARMS"]

ARMS = [  # (label, key in posterior_sigma_comparison.ARMS, color, linestyle)
    ("joint-block 3-row, no keystone", "jb rowbins3 albL1km (noise1)", "#2a78d6", "--"),
    ("joint-block 3-row, keystone", "KS jb g3 albL1km (noise1)", "#2a78d6", "-"),
    ("per-row 1-row, no keystone", "per-row 1row albL1km (noise1)", "#eb6834", "--"),
    ("per-row 1-row, keystone", "KS per-row albL1km (noise1)", "#eb6834", "-"),
]
FIELDS = [("co2_ppm", "CO$_2$ [ppm]"), ("ch4_ppb", "CH$_4$ [ppb]"), ("co_ppb", "CO [ppb]"),
          ("p_surface_hpa", "surface pressure [hPa]"), ("h2o_surface_vmr", "H$_2$O [vmr]"), ("t_offset_k", "T offset [K]")]
BAND_NAMES = ["FPA0 O$_2$A", "FPA1 CO$_2$ weak", "FPA2 CO$_2$ strong", "FPA3 CH$_4$/CO"]
BAND_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def rc_curves():
    """Per FPA: eta (ascending) and rows crossed of the detector row at that eta (long-wavelength reference column,
    the same column that defines eta in gd_polynomials.slit_eta_reference)."""
    rows = np.arange(N_PX, dtype=float)
    out = []
    for f in range(4):
        lam, _ = xy_to_wavelength_slit(f, np.array([0.0, N_PX - 1.0]), np.full(2, N_PX / 2 - 0.5))
        col = 0.0 if lam[0] > lam[1] else N_PX - 1.0
        _, s = xy_to_wavelength_slit(f, np.full(N_PX, col), rows)
        eta = eta_of_s(f, s)
        o = np.argsort(eta)
        out.append((eta[o], rows_crossed(f, rows)[o]))
    return out


CURVES = rc_curves()


def rc_max(eta):
    return np.max([np.interp(eta, e, r) for e, r in CURVES], axis=0)


data = {}
for label, key, _, _ in ARMS:
    files, per_row = ARMS_ALL[key]
    data[label] = collect(files, per_row)
    print(f"{label}: {len(files)} tiles")

edges = np.quantile(rc_max(data[ARMS[3][0]]["co2_ppm"]["eta"]), np.linspace(0, 1, 7))
edges[0] -= 1e-9
edges[-1] += 1e-9
mid = 0.5 * (edges[1:] + edges[:-1])

fig, axs = plt.subplots(2, 4, figsize=(16, 7.6))
axs = axs.ravel()
print(f"\nrows-crossed bin edges: {np.round(edges, 2)}")
for k, (name, lab) in enumerate(FIELDS):
    ax = axs[k]
    print(f"\n{name}  RMSE per rows-crossed bin")
    for label, _, col, ls in ARMS:
        d = data[label][name]
        rc = rc_max(d["eta"])
        idx = np.digitize(rc, edges) - 1
        rmse = np.array([np.sqrt(np.mean(d["err"][idx == i] ** 2)) if np.any(idx == i) else np.nan
                         for i in range(len(mid))])
        cnt = np.bincount(idx, minlength=len(mid))[:len(mid)]
        ax.plot(mid, rmse, ls=ls, color=col, lw=2, marker="o", ms=5, label=label)
        print(f"  {label:32s} " + " ".join(f"{v:9.4g}" for v in rmse) + "   n=" + ",".join(map(str, cnt)))
    ax.set_title(lab, fontsize=11)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("rows crossed (max over bands)")
    ax.grid(alpha=0.25, lw=0.6)
    if k % 4 == 0:
        ax.set_ylabel("RMSE vs truth")

ax = axs[6]
for (e, r), lab, col in zip(CURVES, BAND_NAMES, BAND_COLORS):
    ax.plot(e, r, color=col, lw=1.6, label=lab)
eg = np.linspace(-1, 1, 401)
ax.plot(eg, rc_max(eg), color="#0b0b0b", lw=2.2, ls=":", label="max over bands (x-axis)")
ax.set_xlabel("slit position $\\eta$")
ax.set_ylabel("rows crossed")
ax.set_title("keystone amplitude along the slit", fontsize=11)
ax.grid(alpha=0.25, lw=0.6)
ax.legend(fontsize=8, loc="upper center")

axs[7].axis("off")
h, l = axs[0].get_legend_handles_labels()
axs[7].legend(h, l, loc="center", fontsize=10, frameon=False,
              title="blue = joint-block, orange = per-row\nsolid = keystone, dashed = no keystone", title_fontsize=9)
fig.suptitle("Retrieval error vs keystone amplitude: 4 bands, realistic prior, 1 km albedo correlation, noise seed 1 "
             "(6 bins of equal per-row-keystone count)", fontsize=12)
fig.tight_layout()
out = REPO / "plots/error_vs_rows_crossed_jb3_vs_perrow_keystone_albL1km_noise1.png"
fig.savefig(out, dpi=140)
print(f"\nsaved {out}")
