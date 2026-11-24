"""Posterior uncertainty vs actual error: no-keystone joint-block vs per-row (single-row and widened) tiles,
no aerosol, realistic prior (2026-11-21).

Question: per-row tiles retrieve gases ~3x closer to truth than joint-block bins even with ONE detector row per
tile. Is the joint-block posterior sigma also ~3x larger (the joint-block setup leaves each bin poorly
constrained), or is its sigma comparable while its actual error is larger (posterior miscalibrated)?

Per arm and field: median posterior sigma, RMSE vs truth, RMS(err/sigma) (~1 if calibrated), and for joint-block
the median posterior correlation between adjacent bins (strongly negative = neighbor see-saw).

Covariance is in packed state units (geocarb_gert/joint_state.py `apply`): kind="scale" value = prior*x,
"log" value = prior*exp(x), "absolute" value = x. Converted to physical units by the per-position Jacobian
d(value)/dx (prior, value, or 1). Joint-block: interior bins (edge bins dropped, as in truth_comparison.py).
Per-row: each field evaluated at the tile's bin center; for albedo (anchors across the row footprint) the linear
interpolation weights w give var = (w*J)^T C (w*J).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/scratch/scrowel3_lab/gert")
from geocarb_gert import along_slit_scene as als  # noqa: E402
from geocarb_gert.multiband_geometry import geomcfg_tag  # noqa: E402

DIR = REPO / "results/realistic_prior/multiband"
TAIL = "_free-co2-ch4-co-p-h2o-t-albedo_cover_g1.0_etaslit_prior-realistic_geomcfg-{tag}{noise}_nokeystone_lmfast{suffix}.pkl"


def files_for(cfg, noise, drop_last=False, suffix=""):
    tiles = json.load(open(REPO / cfg))["tiles"]
    if drop_last:
        tiles = tiles[:-1]
    out = []
    for t in tiles:
        rr = "_".join(f"r{f}-{lo}-{hi}" for f, (lo, hi) in sorted(t["rows_by_fpa"].items(), key=lambda kv: int(kv[0])))
        out.append(DIR / ("mb_fpa0-1-2-3_" + rr + TAIL.format(tag=geomcfg_tag(cfg), noise=noise, suffix=suffix)))
    return out


JB = "geometry_config_fpa0-1-2-3_realistic_nokeystone.json"
PRW = "geometry_config_fpa0-1-2-3_realistic_per_row_nokeystone.json"
PR1 = "geometry_config_fpa0-1-2-3_realistic_per_row_nokeystone_1row.json"
RB = "geometry_config_fpa0-1-2-3_nokeystone_rowbins_w32.json"   # one bin per FPA0 row, uniform 32-row tiles
RB3 = "geometry_config_fpa0-1-2-3_nokeystone_rowbins3_w33.json"  # one bin per 3 FPA0 rows (g_ratio 3), 33-row tiles
PARTIAL = "--partial" in sys.argv   # use whichever tiles exist (e.g. while a sweep is still running)
ARMS = {  # name: (files, per_row)
    "joint-block rowbins (noise1)": (files_for(RB, "_noise1"), False),
    "joint-block rowbins3 (noise1)": (files_for(RB3, "_noise1"), False),
    "jb rowbins3 albL1km (noise1)": (files_for(RB3, "_noise1", suffix="_albcorr1"), False),
    "joint-block (noise1)": (files_for(JB, "_noise1"), False),
    "joint-block (noise0)": (files_for(JB, ""), False),
    "per-row 1row (noise1)": (files_for(PR1, "_noise1", drop_last=True), True),  # tile 508 duplicates 507 (slit end)
    "per-row wide (noise1)": (files_for(PRW, "_noise1"), True),
    # matched 1 km albedo-correlation reruns (2026-11-24): keystone joint-block g_ratio 3 (driver's own tiling),
    # no-keystone single-row per-row, keystone single-row per-row
    "KS jb g3 albL1km (noise1)": (sorted(DIR.glob("*g3.0_etaslit_prior-realistic_noise1_lmfast_albcorr1.pkl")), False),
    "per-row 1row albL1km (noise1)": (files_for(PR1, "_noise1", drop_last=True, suffix="_albcorr1"), True),
    "KS per-row albL1km (noise1)": (sorted(DIR.glob("*geomcfg-fpa0-1-2-3_realistic_per_row_noise1_lmfast_albcorr1.pkl")), True),
}
FIELDS = [("co2_ppm", "CO2 [ppm]"), ("ch4_ppb", "CH4 [ppb]"), ("co_ppb", "CO [ppb]"), ("p_surface_hpa", "p [hPa]"),
          ("h2o_surface_vmr", "h2o [vmr]"), ("t_offset_k", "T [K]"), ("albedo_O2_A", "albedo O2_A"),
          ("albedo_CO2_weak", "albedo CO2_weak")]
ALB = {"albedo_O2_A": "O2_A", "albedo_CO2_weak": "CO2_weak", "albedo_CO2_strong": "CO2_strong", "albedo_CH4_CO": "CH4_CO"}


def truth_of(name, x_km):
    if name in ALB:
        return np.asarray(als.SURFACE_FIELDS["albedo"](x_km, ALB[name]))
    if name in als.SURFACE_FIELDS:
        return np.asarray(als.SURFACE_FIELDS[name](x_km))
    return np.asarray(als.STATE_FIELDS[name](x_km))


def phys_jac(p, x_sub):
    kind = p["kind"]
    prior = np.asarray(p["prior"], float)
    if kind == "scale":
        return prior
    if kind == "log":
        return np.asarray(p["values"], float)
    if kind == "absolute":
        return np.ones_like(prior)
    raise ValueError(kind)


def interp_weights(pos, at):
    """Linear interpolation weights (clamped) of `at` on `pos` -- one row per query point."""
    pos = np.asarray(pos, float)
    W = np.zeros((len(at), len(pos)))
    for k, e in enumerate(at):
        if e <= pos[0]:
            W[k, 0] = 1.0
        elif e >= pos[-1]:
            W[k, -1] = 1.0
        else:
            i = np.searchsorted(pos, e) - 1
            t = (e - pos[i]) / (pos[i + 1] - pos[i])
            W[k, i], W[k, i + 1] = 1 - t, t
    return W


def collect(files, per_row):
    out = {n: {"eta": [], "sig": [], "err": [], "prior_sig": [], "lag1": []} for n, _ in FIELDS}
    for f in files:
        d = pickle.load(open(f, "rb"))
        j = d["joint"]
        C = np.asarray(j["cov"], float)
        x = np.asarray(j["x"], float)
        for name, _ in FIELDS:
            p = j["params"][name]
            a, b = j["slices"][name]
            Cb = C[a:b, a:b]
            J = phys_jac(p, x[a:b])
            pos = np.asarray(p["positions"], float)
            vals = np.asarray(p["values"], float)
            psig = np.asarray(p["sigma"], float) * np.ones(pos.size)
            if per_row:
                bc = np.asarray(d["bin_centers"], float)
                if pos.size == 1:
                    W = np.ones((1, 1))
                else:
                    W = interp_weights(pos, bc)
                A = W * J[None, :]
                sig = np.sqrt(np.einsum("ki,ij,kj->k", A, Cb, A))
                eta, v = bc, W @ vals
                ps = np.sqrt(np.einsum("ki,ij,kj->k", W * J[None, :], np.diag(psig ** 2), W * J[None, :]))
            else:
                if pos.size <= 2:
                    continue
                s = np.sqrt(np.diag(Cb)) * np.abs(J)
                sl = slice(1, -1)
                eta, v, sig = pos[sl], vals[sl], s[sl]
                ps = (psig * np.abs(J))[sl]
                sd = np.sqrt(np.diag(Cb))
                corr = Cb / np.outer(sd, sd)
                out[name]["lag1"].append(np.diag(corr, 1)[1:-1])
            out[name]["eta"].append(eta)
            out[name]["sig"].append(sig)
            out[name]["err"].append(v - truth_of(name, eta * als.SLIT_HALF_KM))
            out[name]["prior_sig"].append(ps)
    for name in out:
        for k in out[name]:
            out[name][k] = np.concatenate(out[name][k]) if out[name][k] else np.array([])
    return out


data = {}
for arm, (files, per_row) in ARMS.items():
    missing = [f for f in files if not f.exists()]
    if missing and PARTIAL:
        print(f"{arm}: --partial, skipping {len(missing)} missing tiles")
        files = [f for f in files if f.exists()]
    elif missing:
        sys.exit(f"{arm}: {len(missing)} files missing, e.g. {missing[0].name}")
    data[arm] = collect(files, per_row)
    print(f"{arm}: {len(files)} tiles")

print("\nfield            arm                      med_sigma   rmse_err   rms(err/sig)  med_prior_sig  med_lag1_corr")
for name, _ in FIELDS:
    for arm in ARMS:
        d = data[arm][name]
        z = d["err"] / d["sig"]
        lag = f"{np.median(d['lag1']):+.2f}" if d["lag1"].size else "   -"
        print(f"{name:16s} {arm:30s} {np.median(d['sig']):10.4g} {np.sqrt(np.mean(d['err']**2)):10.4g} "
              f"{np.sqrt(np.mean(z**2)):10.3g}    {np.median(d['prior_sig']):10.4g}    {lag}")
    print()

# ---- figure: top = posterior sigma vs eta, bottom = err/sigma histograms (noise1 arms)
show = [("joint-block (noise1)", "#1baf7a"), ("joint-block rowbins (noise1)", "#2c6fbb"),
        ("joint-block rowbins3 (noise1)", "#e08a1e"),
        ("jb rowbins3 albL1km (noise1)", "#7b3fa0"), ("per-row 1row (noise1)", "#c0392b")]
fig, axs = plt.subplots(2, len(FIELDS), figsize=(2.4 * len(FIELDS), 6.4))
zz = np.linspace(-5, 5, 201)
for c, (name, lab) in enumerate(FIELDS):
    ax = axs[0, c]
    for arm, col in show:
        d = data[arm][name]
        ax.scatter(d["eta"], d["sig"], s=4, alpha=0.4, color=col, label=arm)
    ax.set_yscale("log")
    ax.set_title(lab, fontsize=9)
    ax.set_xlabel("eta")
    ax = axs[1, c]
    for arm, col in show:
        d = data[arm][name]
        z = d["err"] / d["sig"]
        ax.hist(np.clip(z, -5, 5), bins=41, range=(-5, 5), density=True, histtype="step", color=col, lw=1.4,
                label=f"{arm.split(' (')[0]}: rms {np.sqrt(np.mean(z**2)):.2f}")
    ax.plot(zz, np.exp(-zz ** 2 / 2) / np.sqrt(2 * np.pi), "k--", lw=0.8)
    ax.set_xlabel("(retrieved - truth) / posterior sigma")
    ax.legend(fontsize=6, loc="upper left")
axs[0, 0].set_ylabel("posterior sigma (log)")
axs[1, 0].set_ylabel("density")
axs[0, 0].legend(fontsize=7, markerscale=2)
fig.suptitle("No-keystone noise1: posterior sigma and error/sigma, joint-block (keystone bins / 1-row bins / 3-row bins) vs single-row per-row "
             "(no aerosol, realistic prior; dashed = N(0,1))", fontsize=11)
fig.tight_layout()
out = REPO / "plots/posterior_sigma_jointblock_rowbins1-3_albL1km_vs_perrow1row_noise1.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)
print("saved", out)
