import glob, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/gpfs/fs2/scratch/scrowel3_lab/geocarb_simulator")
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/scratch/scrowel3_lab/gert")
from geocarb_gert import along_slit_scene as als
from geocarb_gert.multiband_geometry import geomcfg_tag

DIR = REPO / "results/realistic_prior/multiband"
BASE = "mb_fpa0-1-2-3_r0-*_r1-*_r2-*_r3-*_free-co2-ch4-co-p-h2o-t-albedo"
SUF = "_cover_g1.0_etaslit_prior-realistic"

GEOMCFG_TAIL = "_free-co2-ch4-co-p-h2o-t-albedo" + SUF + "_geomcfg-{tag}{noise}_nokeystone_lmfast.pkl"


def geomcfg_files(cfg_name, noise):
    """Exact per-tile file list from a geometry config. Needed because the joint-block and per-row
    no-keystone sweeps share one filename pattern and differ only in their row-range tags."""
    import json
    tiles = json.load(open(REPO / cfg_name))["tiles"]
    names = []
    for t in tiles:
        rr = "_".join(f"r{f}-{lo}-{hi}" for f, (lo, hi) in sorted(t["rows_by_fpa"].items(), key=lambda kv: int(kv[0])))
        names.append(str(DIR / ("mb_fpa0-1-2-3_" + rr + GEOMCFG_TAIL.format(tag=geomcfg_tag(cfg_name), noise=noise))))
    return names


JB_CFG = "geometry_config_fpa0-1-2-3_realistic_nokeystone.json"
PR_CFG = "geometry_config_fpa0-1-2-3_realistic_per_row_nokeystone.json"          # rows widened to keystone ground footprint (2-12 rows)
PR1_CFG = "geometry_config_fpa0-1-2-3_realistic_per_row_nokeystone_1row.json"    # exactly one row per band per tile
ARMS = {
    "keystone-ful (noise0)": f"{DIR}/{BASE}{SUF}.pkl",
    "keystone-ful (noise1)": f"{DIR}/{BASE}{SUF}_noise1.pkl",
    "keystone-ful (noise2)": f"{DIR}/{BASE}{SUF}_noise2.pkl",
    "keystone-ful (noise3)": f"{DIR}/{BASE}{SUF}_noise3.pkl",
    "no-keystone (noise0)":  geomcfg_files(JB_CFG, ""),
    "no-keystone (noise1)":  geomcfg_files(JB_CFG, "_noise1"),
    "NK per-row wide (noise1)": geomcfg_files(PR_CFG, "_noise1"),
    "NK per-row 1row (noise1)": geomcfg_files(PR1_CFG, "_noise1")[:508],   # tile 508 duplicates 507's row (slit end)
}
PER_ROW_ARMS = {"NK per-row wide (noise1)", "NK per-row 1row (noise1)"}

SHARED_ROWS = [("co2_ppm", "CO2 [ppm]"), ("ch4_ppb", "CH4 [ppb]"), ("co_ppb", "CO [ppb]"),
               ("p_surface_hpa", "p [hPa]"), ("h2o_surface_vmr", "h2o (vmr)"), ("t_offset_k", "T [K]")]
ALBEDO_ROWS = [("albedo_O2_A", "O2_A", "albedo O2_A"), ("albedo_CO2_weak", "CO2_weak", "albedo CO2_weak"),
               ("albedo_CO2_strong", "CO2_strong", "albedo CO2_strong"), ("albedo_CH4_CO", "CH4_CO", "albedo CH4/CO")]
ALL_ROWS = [(n, lab) for n, lab in SHARED_ROWS] + [(n, lab) for n, _, lab in ALBEDO_ROWS]
LABEL_OF_ALBEDO = {n: lbl for n, lbl, _ in ALBEDO_ROWS}


def truth_of(name, x_km, label=None):
    if label:
        return np.asarray(als.SURFACE_FIELDS["albedo"](x_km, label))
    if name in als.SURFACE_FIELDS:
        return np.asarray(als.SURFACE_FIELDS[name](x_km))
    return np.asarray(als.STATE_FIELDS[name](x_km))


def load(spec):
    if isinstance(spec, list):
        missing = [f for f in spec if not Path(f).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} expected files missing, e.g. {missing[0]}")
        return spec
    return sorted(glob.glob(spec))


def build_frame(files, per_row=False):
    """Pool (eta, error=retrieved-truth, prior_error=prior-truth) across all tiles, per field.
    Edge bins ([0] and [-1]) dropped -- same convention as plot_mb4_state_summary.py (boundary/padding
    artifacts at a tile's own edge, not representative interior behavior).
    per_row=True: each tile is one retrieval bin, so every field is scored once at that bin center
    (albedo, whose anchors span the overlapping row footprint, is interpolated there) -> one
    independent sample per tile rather than heavily duplicated overlapping albedo anchors."""
    out = {name: {"eta": [], "err": [], "prior_err": []} for name, _ in ALL_ROWS}
    n_tiles = 0
    for f in files:
        d = pickle.load(open(f, "rb"))
        params = d["joint"]["params"]
        n_tiles += 1
        for name, _ in ALL_ROWS:
            if name not in params:
                continue
            p = params[name]
            eta = np.asarray(p["positions"], dtype=float)
            v = np.asarray(p["values"], dtype=float)
            pr = np.asarray(p["prior"], dtype=float)
            if per_row:
                bc = np.asarray(d["bin_centers"], dtype=float)
                if eta.size == 1:
                    eta_i, v_i, pr_i = eta, v, pr
                else:
                    eta_i, v_i, pr_i = bc, np.interp(bc, eta, v), np.interp(bc, eta, pr)
            elif eta.size <= 2:
                continue
            else:
                eta_i, v_i, pr_i = eta[1:-1], v[1:-1], pr[1:-1]
            x_km = eta_i * als.SLIT_HALF_KM
            t = truth_of(name, x_km, LABEL_OF_ALBEDO.get(name))
            out[name]["eta"].append(eta_i)
            out[name]["err"].append(v_i - t)
            out[name]["prior_err"].append(pr_i - t)
    for name in out:
        for k in ("eta", "err", "prior_err"):
            out[name][k] = np.concatenate(out[name][k]) if out[name][k] else np.array([])
    return out, n_tiles


arm_data = {}
for arm, pat in ARMS.items():
    files = load(pat)
    data, n = build_frame(files, per_row=arm in PER_ROW_ARMS)
    arm_data[arm] = data
    print(f"{arm}: {n} tiles matched")

LABELS = {n: lab for n, lab in SHARED_ROWS}
LABELS.update({n: lab for n, _, lab in ALBEDO_ROWS})
rows_present = [n for n, _ in ALL_ROWS if any(arm_data[a][n]["eta"].size for a in arm_data)]

# ---------------------------------------------------------------- (a) keystone-ful vs no-keystone, noise1
fig, axs = plt.subplots(1, len(rows_present), figsize=(2.2 * len(rows_present), 4.2), sharex=True)
for ax, name in zip(np.atleast_1d(axs), rows_present):
    for arm, color in [("keystone-ful (noise1)", "#d1495b"), ("no-keystone (noise1)", "#1baf7a")]:
        d = arm_data[arm][name]
        if d["eta"].size:
            ax.scatter(d["eta"], d["err"], s=4, alpha=0.35, color=color, label=arm)
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_title(LABELS[name], fontsize=9)
    ax.set_xlabel("eta")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
np.atleast_1d(axs)[0].set_ylabel("retrieved - truth")
np.atleast_1d(axs)[0].legend(fontsize=7, loc="upper right")
fig.suptitle("Keystone-ful vs no-keystone bias vs along-slit position (noise_seed=1, no aerosol, realistic prior)", fontsize=11)
fig.tight_layout()
out = REPO / "plots/truth_bias_keystone_vs_nokeystone_noise1.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)
print("saved", out)

# ---------------------------------------------------------------- (b) noise-seed sensitivity, keystone-ful
fig, axs = plt.subplots(1, len(rows_present), figsize=(2.2 * len(rows_present), 4.2), sharex=True)
noise_colors = {"keystone-ful (noise0)": "#333333", "keystone-ful (noise1)": "#d1495b",
                "keystone-ful (noise2)": "#2a6ebb", "keystone-ful (noise3)": "#e9a227"}
for ax, name in zip(np.atleast_1d(axs), rows_present):
    for arm, color in noise_colors.items():
        d = arm_data[arm][name]
        if d["eta"].size:
            ax.scatter(d["eta"], d["err"], s=3, alpha=0.3, color=color, label=arm.replace("keystone-ful ", ""))
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_title(LABELS[name], fontsize=9)
    ax.set_xlabel("eta")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
np.atleast_1d(axs)[0].set_ylabel("retrieved - truth")
np.atleast_1d(axs)[0].legend(fontsize=7, loc="upper right")
fig.suptitle("Keystone-ful: bias across 4 noise-seed realizations (no aerosol, realistic prior)", fontsize=11)
fig.tight_layout()
out = REPO / "plots/truth_bias_noise_sensitivity_keystoneful.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)
print("saved", out)

def overlay(pairs, title, fname, s_pt=4):
    fig, axs = plt.subplots(1, len(rows_present), figsize=(2.2 * len(rows_present), 4.2), sharex=True)
    for ax, name in zip(np.atleast_1d(axs), rows_present):
        for arm, color in pairs:
            d = arm_data[arm][name]
            if d["eta"].size:
                ax.scatter(d["eta"], d["err"], s=s_pt, alpha=0.35, color=color, label=arm)
        ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
        ax.set_title(LABELS[name], fontsize=9)
        ax.set_xlabel("eta")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    np.atleast_1d(axs)[0].set_ylabel("retrieved - truth")
    np.atleast_1d(axs)[0].legend(fontsize=7, loc="upper right", markerscale=2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out = REPO / "plots" / fname
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


# (d) systematic error with zero noise: no-keystone noise0 vs noise1, and vs keystone-ful noise0
overlay([("no-keystone (noise1)", "#bbbbbb"), ("no-keystone (noise0)", "#0b6e4f")],
        "No-keystone joint-block: systematic (noise0) vs noise1 bias (no aerosol, realistic prior)",
        "truth_bias_nokeystone_noise0_vs_noise1.png")
overlay([("keystone-ful (noise0)", "#333333"), ("no-keystone (noise0)", "#0b6e4f")],
        "Noise-free systematic bias: keystone-ful vs no-keystone joint-block (no aerosol, realistic prior)",
        "truth_bias_keystone_vs_nokeystone_noise0.png")
# (e) per-row vs joint-block, no-keystone noise1
overlay([("no-keystone (noise1)", "#1baf7a"), ("NK per-row wide (noise1)", "#8e44ad")],
        "No-keystone noise1: joint-block vs per-row tiles with widened (2-12) rows, bias vs along-slit position",
        "truth_bias_nokeystone_perrow_vs_jointblock_noise1.png", s_pt=6)
overlay([("no-keystone (noise1)", "#1baf7a"), ("NK per-row 1row (noise1)", "#c0392b")],
        "No-keystone noise1: joint-block vs single-row per-row tiles, bias vs along-slit position",
        "truth_bias_nokeystone_perrow1row_vs_jointblock_noise1.png", s_pt=6)
overlay([("NK per-row wide (noise1)", "#8e44ad"), ("NK per-row 1row (noise1)", "#c0392b")],
        "No-keystone noise1 per-row: widened rows vs single row",
        "truth_bias_nokeystone_perrow_wide_vs_1row_noise1.png", s_pt=6)

# ---------------------------------------------------------------- (c) summary mean|bias| / RMSE table-plot
summary_rows = []
for arm in ARMS:
    for name, _ in ALL_ROWS:
        d = arm_data[arm][name]
        if d["err"].size == 0:
            continue
        mabs = np.mean(np.abs(d["err"]))
        rmse = np.sqrt(np.mean(d["err"] ** 2))
        summary_rows.append((arm, name, mabs, rmse, d["err"].size))

fig, axs = plt.subplots(1, len(rows_present), figsize=(2.3 * len(rows_present), 4.0), sharey=False)
arms_order = list(ARMS.keys())
for ax, name in zip(np.atleast_1d(axs), rows_present):
    rmses = [np.sqrt(np.mean(arm_data[a][name]["err"] ** 2)) if arm_data[a][name]["err"].size else np.nan for a in arms_order]
    ax.barh(range(len(arms_order)), rmses, color=["#333333", "#d1495b", "#2a6ebb", "#e9a227", "#0b6e4f", "#1baf7a", "#8e44ad", "#c0392b"])
    ax.set_yticks(range(len(arms_order)))
    ax.set_yticklabels([a.replace("keystone-ful ", "KF ").replace("no-keystone ", "NK-JB ") for a in arms_order], fontsize=7)
    ax.set_title(LABELS[name], fontsize=9)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
fig.suptitle("RMSE (retrieved vs. truth) by arm, no aerosol realistic prior", fontsize=11)
fig.tight_layout()
out = REPO / "plots/truth_rmse_summary_by_arm.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)
print("saved", out)

print("\n=== summary table (field, arm, mean|bias|, rmse, n_bins) ===")
for arm, name, mabs, rmse, n in summary_rows:
    print(f"{name:18s} {arm:26s} mean|bias|={mabs:10.4g}  rmse={rmse:10.4g}  n={n}")
