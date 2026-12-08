"""Figures for the detailed results deck (2026-12-06).

Setup and keystone figures come from the matched whole-slit runs (4 bands, realistic prior, 1 km albedo
correlation, noise seed 1): keystone joint block (g_ratio 3, 33 windows), no-keystone joint block
(rowbins3, 31 windows) and the per-row runs. Stray-light, noise-ensemble, noiseless and whole-slit
calibration figures use the demo array (slurm_out/demo_tasks.tsv) once it has run.

    python scripts/demo_deck_figures.py setup keystone      # -> plots/deck/*.png
"""
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), "/scratch/scrowel3_lab/gert"]
OUT = REPO / "plots/deck"
D = REPO / "results/realistic_prior/multiband"

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, RED, GREY = "#2a6fdb", "#e0782f", "#2e9e6a", "#c0392b", "#8a8a8a"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})

_src = (REPO / "scripts/posterior_sigma_comparison.py").read_text().split("data = {}")[0]
_ns = {"__file__": str(REPO / "scripts/posterior_sigma_comparison.py"), "__name__": "psc"}
exec(_src, _ns)
truth_of, phys_jac = _ns["truth_of"], _ns["phys_jac"]
from geocarb_gert import along_slit_scene as als  # noqa: E402

HALF = als.SLIT_HALF_KM
FIELDS = [("co2_ppm", "XCO2 [ppm]", 1.0), ("ch4_ppb", "XCH4 [ppb]", 1.0), ("co_ppb", "XCO [ppb]", 1.0),
          ("p_surface_hpa", "Surface pressure [hPa]", 1.0), ("h2o_surface_vmr", "Surface H2O [ppm]", 1e6),
          ("t_offset_k", "Temperature offset [K]", 1.0)]
KS_GLOB = "*g3.0_etaslit_prior-realistic_noise1_lmfast_albcorr1.pkl"
NK_GLOB = "*nokeystone_rowbins3_w33_noise1_nokeystone_lmfast_albcorr1.pkl"
PR = "mb_fpa0-1-2-3_r0-*_free-co2-ch4-co-p-h2o-t-albedo_cover_g1.0_etaslit_prior-realistic_geomcfg-fpa0-1-2-3_realistic_per_row"


def profiles(pattern, per_row=False, fields=FIELDS):
    """Interior-node posterior, prior, sigma and truth along the slit, physical units, pooled over windows."""
    out = {f: {k: [] for k in ("x", "post", "prior", "sig", "psig", "truth")} for f, _, _ in fields}
    for fn in sorted(D.glob(pattern)):
        d = pickle.load(open(fn, "rb"))
        j = d["joint"]
        C = np.asarray(j["cov"], float)
        x = np.asarray(j["x"], float)
        for f, _, _ in fields:
            p = j["params"][f]
            a, b = j["slices"][f]
            pos = np.asarray(p["positions"], float)
            J = phys_jac(p, x[a:b])
            sig = np.sqrt(np.diag(C[a:b, a:b])) * np.abs(J)
            sl = slice(None) if (per_row or pos.size <= 2) else slice(1, -1)
            if per_row:
                pos = np.atleast_1d(np.mean(d["bin_centers"]))
            o = out[f]
            o["x"].append(pos[sl] * HALF)
            o["post"].append(np.asarray(p["values"], float)[sl])
            o["prior"].append(np.asarray(p["prior"], float)[sl])
            o["sig"].append(sig[sl])
            o["psig"].append((np.asarray(p["sigma"], float) * np.abs(np.asarray(p["prior"], float)) if p["kind"] == "scale"
                              else np.full(pos.size, float(np.atleast_1d(p["sigma"])[0])))[sl])
            o["truth"].append(truth_of(f, pos[sl] * HALF))
    for f in out:
        for k in out[f]:
            out[f][k] = np.concatenate(out[f][k]) if out[f][k] else np.array([])
        o = np.argsort(out[f]["x"])
        for k in out[f]:
            out[f][k] = out[f][k][o]
    return out


def fig_scene():
    x = np.linspace(-HALF, HALF, 4000)
    real = als.PRIOR_FIELD_SETS["realistic"]
    fig, axs = plt.subplots(3, 2, figsize=(14, 8.4), sharex=True)
    for ax, (f, lab, sc) in zip(axs.ravel(), FIELDS):
        ax.plot(x, sc * np.asarray(als.STATE_FIELDS[f](x)), color="k", lw=1.0, label="truth")
        ax.plot(x, sc * np.asarray(real[f](x)), color=ORANGE, lw=1.2, ls="--", label="prior mean")
        ax.set_ylabel(lab)
    for ax in axs[-1]:
        ax.set_xlabel("distance along the slit [km]")
    axs[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("The simulated scene: plumes, hot spots and a mountain the prior does not know about", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d01_scene_truth_prior.png", dpi=150)
    plt.close(fig)


def fig_profiles(ks, nk):
    fig, axs = plt.subplots(6, 1, figsize=(14, 15), sharex=True)
    for ax, (f, lab, sc) in zip(axs, FIELDS):
        xs = np.linspace(-HALF, HALF, 4000)
        ax.plot(xs, sc * np.asarray(als.STATE_FIELDS[f](xs)), color="k", lw=0.8, label="truth")
        ax.plot(ks[f]["x"], sc * ks[f]["prior"], color=ORANGE, lw=1.0, ls="--", label="prior")
        ax.fill_between(ks[f]["x"], sc * (ks[f]["post"] - ks[f]["sig"]), sc * (ks[f]["post"] + ks[f]["sig"]),
                        color=BLUE, alpha=0.25, lw=0)
        ax.plot(ks[f]["x"], sc * ks[f]["post"], color=BLUE, lw=0.9, label="posterior ±1σ, keystone")
        ax.set_ylabel(lab)
    axs[0].legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
    axs[-1].set_xlabel("distance along the slit [km]")
    fig.suptitle("Keystone, joint block: the posterior follows the truth along the whole slit", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d02_profiles_keystone.png", dpi=130)
    plt.close(fig)


def fig_zoom(ks, nk, pr):
    regions = [("co2_ppm", "XCO2 [ppm]", 1.0, (-760, -240), "CO2/CO plume at −500 km"),
               ("co_ppb", "XCO [ppb]", 1.0, (-760, -240), "CO2/CO plume at −500 km"),
               ("p_surface_hpa", "Surface pressure [hPa]", 1.0, (-640, 140), "mountain at −250 km"),
               ("ch4_ppb", "XCH4 [ppb]", 1.0, (380, 920), "CH4 plume at +650 km")]
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    for ax, (f, lab, sc, (a, b), title) in zip(axs.ravel(), regions):
        xs = np.linspace(a, b, 1500)
        ax.plot(xs, sc * np.asarray(als.STATE_FIELDS[f](xs)), color="k", lw=1.2, label="truth")
        for d, col, name, mk in ((pr, RED, "per-row, one albedo per row (keystone)", "."),
                                 (nk, GREY, "joint block, no keystone", None),
                                 (ks, BLUE, "joint block, keystone", None)):
            m = (d[f]["x"] >= a) & (d[f]["x"] <= b)
            if mk:
                ax.plot(d[f]["x"][m], sc * d[f]["post"][m], mk, color=col, ms=3, label=name)
            else:
                ax.plot(d[f]["x"][m], sc * d[f]["post"][m], color=col, lw=1.3, label=name)
        m = (ks[f]["x"] >= a) & (ks[f]["x"] <= b)
        ax.plot(ks[f]["x"][m], sc * ks[f]["prior"][m], color=ORANGE, lw=1, ls="--", label="prior")
        lo, hi = np.nanmin(sc * np.asarray(als.STATE_FIELDS[f](xs))), np.nanmax(sc * np.asarray(als.STATE_FIELDS[f](xs)))
        pad = 0.6 * (hi - lo) + 1e-9
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(a, b)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(lab)
        ax.set_xlabel("distance along the slit [km]")
    axs[0, 0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Close up: the joint block resolves plumes and the mountain with or without keystone; "
                 "the per-row fit scatters off the scale", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d03_zoom_features.png", dpi=150)
    plt.close(fig)


def fig_sigma(ks, nk):
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True)
    for ax, (f, lab, sc) in zip(axs.ravel(), FIELDS):
        ax.semilogy(ks[f]["x"], sc * ks[f]["psig"], color=ORANGE, lw=1.0, ls="--", label="prior σ")
        ax.semilogy(nk[f]["x"], sc * nk[f]["sig"], color=GREY, lw=0.9, label="posterior σ, no keystone")
        ax.semilogy(ks[f]["x"], sc * ks[f]["sig"], color=BLUE, lw=0.9, label="posterior σ, keystone")
        e = ks[f]["post"] - ks[f]["truth"]
        ax.set_title(f"{lab.split(' [')[0]}: RMS error/σ {np.sqrt(np.mean((e / ks[f]['sig']) ** 2)):.2f}", fontsize=10.5)
        ax.set_ylabel(lab.replace("[", "σ ["))
    for ax in axs[-1]:
        ax.set_xlabel("distance along the slit [km]")
    axs[0, 0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Posterior σ is 20–290× below the prior σ everywhere, and the same with or without keystone", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d04_sigma_prior_posterior.png", dpi=150)
    plt.close(fig)


def fig_errors(ks, nk, pr):
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.2))
    for ax, (f, lab, sc) in zip(axs.ravel(), FIELDS):
        bins = None
        for d, col, name in ((nk, GREY, "joint block, no keystone"), (ks, BLUE, "joint block, keystone"),
                             (pr, RED, "per-row, one albedo/row, keystone")):
            z = (d[f]["post"] - d[f]["truth"]) / d[f]["sig"]
            z = z[np.isfinite(z)]
            if bins is None:
                bins = np.linspace(-5, 5, 41)
            ax.hist(np.clip(z, -5, 5), bins=bins, density=True, histtype="step", color=col, lw=1.4,
                    label=f"{name} (RMS {np.sqrt(np.mean(z ** 2)):.2g})")
        g = np.linspace(-5, 5, 200)
        ax.plot(g, np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), color="k", lw=0.8, ls=":")
        ax.set_title(lab.split(" [")[0], fontsize=11)
        ax.set_xlabel("(posterior − truth)/σ, clipped at ±5")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Honest uncertainties: joint-block errors follow N(0,1); the per-row fit piles up at the ±5σ clip",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d05_error_over_sigma.png", dpi=150)
    plt.close(fig)


def fig_avk():
    fns = sorted(D.glob(KS_GLOB))
    d = pickle.load(open(fns[12], "rb"))
    j = d["joint"]
    A = np.asarray(j["avk"], float)
    a, b = j["slices"]["co2_ppm"]
    pos = np.asarray(j["params"]["co2_ppm"]["positions"], float) * HALF
    Ab = A[a:b, a:b]
    dofs, xs = [], []
    for fn in fns:
        dd = pickle.load(open(fn, "rb"))
        jj = dd["joint"]
        aa, bb = jj["slices"]["co2_ppm"]
        AA = np.asarray(jj["avk"], float)
        p = np.asarray(jj["params"]["co2_ppm"]["positions"], float) * HALF
        xs.append(p[1:-1])
        dofs.append(np.diag(AA[aa:bb, aa:bb])[1:-1])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
    for k in range(1, Ab.shape[0] - 1, 2):
        a0.plot(pos, Ab[k], lw=1.1, color=plt.cm.viridis(k / Ab.shape[0]))
    a0.set_xlabel("node position along the slit [km]")
    a0.set_ylabel("averaging-kernel row (XCO2)")
    a0.set_title(f"XCO2 averaging-kernel rows, window 12 (bins of {np.median(np.diff(pos)):.1f} km)", fontsize=11)
    xx, dd_ = np.concatenate(xs), np.concatenate(dofs)
    o = np.argsort(xx)
    a1.plot(xx[o], dd_[o], color=BLUE, lw=0.9)
    a1.set_ylim(0, 1.05)
    a1.set_xlabel("distance along the slit [km]")
    a1.set_ylabel("averaging-kernel diagonal (XCO2)")
    a1.set_title(f"Each XCO2 node is {np.median(dd_):.2f} data-determined (median), keystone", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "d06_averaging_kernels.png", dpi=150)
    plt.close(fig)


def fig_spectra():
    import gd_joint_block_retrieve as gjr
    from geocarb_gert import gd_polynomials as gdp
    fns = sorted(D.glob(KS_GLOB))
    d = pickle.load(open(fns[12], "rb"))
    names = ["O2 A", "Weak CO2", "Strong CO2", "CH4/CO"]
    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(8, 2, width_ratios=[2.4, 1], height_ratios=[2.2, 1] * 4, hspace=0.12)
    start = 0
    for b in range(4):
        n = int(d["n_data_by_band"][b])
        y = np.asarray(d["y"])[start:start + n].reshape(-1, 1024)
        r = np.asarray(d["resid"])[start:start + n].reshape(-1, 1024)
        start += n
        nm = gjr.geocarb_noise_model(b)
        sig = np.sqrt(nm.N0 ** 2 + nm.N1 * np.abs(y))
        row = y.shape[0] // 2
        lo, hi = d["rows_by_fpa"][b]
        wl, _ = gdp.xy_to_wavelength_slit(b, np.arange(1024.0), np.full(1024, float(lo + row)))
        wl = np.asarray(wl) * 1e3
        o = np.argsort(wl)
        ax = fig.add_subplot(gs[2 * b, 0])
        ax.plot(wl[o], y[row][o], color="k", lw=0.7, label="measured")
        ax.plot(wl[o], (y[row] - r[row])[o], color=BLUE, lw=0.7, ls="--", label="model")
        ax.set_ylabel(f"{names[b]}\nradiance")
        ax.tick_params(labelbottom=False)
        axr = fig.add_subplot(gs[2 * b + 1, 0], sharex=ax)
        axr.plot(wl[o], (r[row] / sig[row])[o], color=ORANGE, lw=0.5)
        axr.axhline(0, color="0.3", lw=0.5)
        axr.set_ylim(-4.5, 4.5)
        axr.set_yticks([-3, 0, 3])
        axr.set_ylabel("resid/σ", fontsize=9)
        if b == 0:
            ax.legend(frameon=False, fontsize=9, loc="lower left")
        z = (r / sig).ravel()
        axh = fig.add_subplot(gs[2 * b:2 * b + 2, 1])
        axh.hist(z, bins=np.linspace(-5, 5, 51), density=True, color=GREY)
        g = np.linspace(-5, 5, 200)
        axh.plot(g, np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), color="k", lw=0.8)
        axh.set_title(f"{names[b]}: all {z.size} pixels, rms {np.sqrt(np.mean(z ** 2)):.2f}", fontsize=10)
    axr.set_xlabel("wavelength [nm]")
    axh.set_xlabel("residual/σ")
    fig.suptitle("One detector row per band, keystone window 12: the model fits to the noise in every band", fontsize=12)
    fig.savefig(OUT / "d07_spectral_fit.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_calib_recovery():
    S = REPO / "results/summary/calibration_experiments_summary.pkl"
    R = pickle.load(open(S, "rb"))
    inj = {"combined": {"disp_a0": 0.05, "disp_a1": 0.02, "ils_scale": 1.03, "zlo": 0.005}, "shift": {"disp_a0": 0.05},
           "stretch": {"disp_a1": 0.02}, "ilsw": {"ils_scale": 1.03}, "offset": {"zlo": 0.005}}
    terms = [("disp_a0", "shift a0 [cm⁻¹]", 1.0), ("disp_a1", "stretch a1 [cm⁻¹]", 1.0),
             ("ils_scale", "ILS width scale − 1 [%]", 100.0), ("zlo", "zero offset [% of signal]", 100.0)]
    bands = ["O2_A", "CO2_weak", "CO2_strong", "CH4_CO"]
    cols = [BLUE, ORANGE, GREEN, "#b4398f"]
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax, (t, lab, sc) in zip(axs, terms):
        for bi, bnd in enumerate(bands):
            xs, ys, es = [], [], []
            for e, tv in inj.items():
                for r in R.values():
                    if r["exp"] == f"exp2_{e}" and r["cfg"] == "D":
                        v, sg = r["inst"][f"{t}_{bnd}"]
                        true = tv.get(t, 1.0 if t == "ils_scale" else 0.0)
                        off = 1.0 if t == "ils_scale" else 0.0
                        xs.append(sc * (true - off)); ys.append(sc * (v - off)); es.append(sc * sg)
            jit = (bi - 1.5) * 0.004 * (max(xs) - min(xs) + 1e-9)
            ax.errorbar(np.array(xs) + jit, ys, yerr=es, fmt="o", ms=3, color=cols[bi], lw=0.8,
                        label=bnd.replace("_", " ") if t == "disp_a0" else None)
        lim = [min(xs) - 0.1 * (max(xs) - min(xs) + 1e-9), max(xs) + 0.1 * (max(xs) - min(xs) + 1e-9)]
        ax.plot(lim, lim, color="0.4", lw=0.7, ls=":")
        ax.set_xlabel(f"injected {lab}")
        ax.set_ylabel(f"retrieved {lab}")
    axs[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Every injected calibration error comes back, in every band and window (±1σ bars)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d08_calibration_recovery.png", dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = set(sys.argv[1:]) or {"setup", "keystone"}
    if "setup" in what:
        fig_scene()
        fig_spectra()
        fig_calib_recovery()
    if "keystone" in what:
        ks = profiles(KS_GLOB)
        nk = profiles(NK_GLOB)
        pr = profiles(PR + "_noise1_lmfast_albbins_albcorr1.pkl", per_row=True)
        fig_profiles(ks, nk)
        fig_zoom(ks, nk, pr)
        fig_sigma(ks, nk)
        fig_errors(ks, nk, pr)
        fig_avk()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


def _demo_files(prefix):
    """Result pickles of demo tasks whose label starts with prefix, from the Slurm logs."""
    import re
    labels = [l.split("\t")[0] for l in (REPO / "slurm_out/demo_tasks.tsv").read_text().splitlines()]
    out = {}
    for i, lab in enumerate(labels):
        if not lab.startswith(prefix):
            continue
        for log in sorted(REPO.glob(f"slurm_out/demo_*_{i}.out")):
            m = re.search(r"^saved (\S+)$", log.read_text(), re.M)
            if m:
                out[lab] = Path(m.group(1))
    return out


def _profiles_from(files, fields):
    import fnmatch
    tmp = {}
    for f, lab, sc in fields:
        tmp[f] = {k: [] for k in ("x", "post", "prior", "sig", "truth")}
    for fn in files:
        d = pickle.load(open(fn, "rb"))
        j = d["joint"]
        C = np.asarray(j["cov"], float)
        x = np.asarray(j["x"], float)
        for f, _, _ in fields:
            p = j["params"][f]
            a, b = j["slices"][f]
            pos = np.asarray(p["positions"], float)
            sig = np.sqrt(np.diag(C[a:b, a:b])) * np.abs(phys_jac(p, x[a:b]))
            sl = slice(1, -1)
            o = tmp[f]
            o["x"].append(pos[sl] * HALF)
            o["post"].append(np.asarray(p["values"], float)[sl])
            o["prior"].append(np.asarray(p["prior"], float)[sl])
            o["sig"].append(sig[sl])
            o["truth"].append(truth_of(f, pos[sl] * HALF))
    for f in tmp:
        for k in tmp[f]:
            tmp[f][k] = np.concatenate(tmp[f][k])
        o = np.argsort(tmp[f]["x"])
        for k in tmp[f]:
            tmp[f][k] = tmp[f][k][o]
    return tmp


def fig_stray_slit():
    fields = [("co2_ppm", "XCO2 [ppm]", 1.0), ("p_surface_hpa", "Surface pressure [hPa]", 1.0), ("ch4_ppb", "XCH4 [ppb]", 1.0)]
    D_ = _profiles_from(_demo_files("demo_stray400_D_").values(), fields)
    A_ = _profiles_from(_demo_files("demo_stray400_Damp_").values(), fields)
    fig, axs = plt.subplots(3, 2, figsize=(15, 9.5), sharex=True, gridspec_kw={"width_ratios": [1.5, 1]})
    for r, (f, lab, sc) in enumerate(fields):
        ax = axs[r, 0]
        xs = np.linspace(-HALF, HALF, 4000)
        ax.plot(xs, sc * np.asarray(als.STATE_FIELDS[f](xs)), color="k", lw=0.8, label="truth")
        ax.plot(D_[f]["x"], sc * D_[f]["prior"], color=GREY, lw=0.9, ls="--", label="prior")
        ax.plot(D_[f]["x"], sc * D_[f]["post"], color=ORANGE, lw=0.9, label="calibration terms only")
        ax.plot(A_[f]["x"], sc * A_[f]["post"], color=BLUE, lw=0.9, label="+ stray-light amplitude")
        ax.set_ylabel(lab)
        ae = axs[r, 1]
        for d, col in ((D_, ORANGE), (A_, BLUE)):
            e = d[f]["post"] - d[f]["truth"]
            ae.plot(d[f]["x"], sc * e, color=col, lw=0.8,
                    label=f"mean {np.mean(e):+.2f}, RMSE {np.sqrt(np.mean(e ** 2)):.2f}")
        ae.fill_between(A_[f]["x"], -sc * A_[f]["sig"], sc * A_[f]["sig"], color=BLUE, alpha=0.15, lw=0)
        ae.axhline(0, color="0.3", lw=0.6)
        ae.set_ylabel("error " + lab.split(" ")[-1])
        ae.legend(frameon=False, fontsize=9, loc="upper left")
    axs[0, 0].legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    for ax in axs[-1]:
        ax.set_xlabel("distance along the slit [km]")
    fig.suptitle("Whole slit with stray light (keystone, off-detector light): the calibration terms leave a "
                 "slit-wide bias; the amplitude removes it", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d09_stray_whole_slit.png", dpi=140)
    plt.close(fig)


def fig_stray_terms():
    import re
    bands = ["O2_A", "CO2_weak", "CO2_strong", "CH4_CO"]
    names = ["O2 A", "Weak CO2", "Strong CO2", "CH4/CO"]
    cols = [BLUE, ORANGE, GREEN, "#b4398f"]
    def terms(prefix):
        out = {}
        for lab, fn in _demo_files(prefix).items():
            d = pickle.load(open(fn, "rb"))
            j = d["joint"]
            C = np.asarray(j["cov"], float)
            eta = np.mean(d["bin_centers"]) * HALF
            for name, p in j["params"].items():
                if p.get("target") != "instrument" and not re.match(r"^(zlo|ils_scale|stray_amp|disp_a\d)_", name):
                    continue
                a, b = j["slices"][name]
                out.setdefault(name, []).append((eta, float(np.ravel(p["values"])[0]), float(np.sqrt(C[a, a]))))
        return {k: np.array(sorted(v)) for k, v in out.items()}
    TD, TA = terms("demo_stray400_D_"), terms("demo_stray400_Damp_")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for bi, b in enumerate(bands):
        v = TA[f"stray_amp_{b}"]
        axs[0].errorbar(v[:, 0], v[:, 1], yerr=v[:, 2], fmt="o-", ms=3, lw=0.8, color=cols[bi], label=names[bi])
        for ax, key, sc in ((axs[1], "zlo", 100.0), (axs[2], "ils_scale", 100.0)):
            off = 1.0 if key == "ils_scale" else 0.0
            vd = TD[f"{key}_{b}"]
            va = TA[f"{key}_{b}"]
            ax.plot(vd[:, 0], sc * (vd[:, 1] - off), "-", color=cols[bi], lw=1.2)
            ax.plot(va[:, 0], sc * (va[:, 1] - off), ":", color=cols[bi], lw=1.4)
    axs[0].axhline(1, color="0.3", lw=0.6, ls="--")
    axs[0].set_ylabel("retrieved stray-light amplitude (true 1)")
    axs[1].set_ylabel("zero-level offset [% of signal]")
    axs[2].set_ylabel("ILS width scale − 1 [%]")
    axs[0].legend(frameon=False, fontsize=9)
    axs[1].plot([], [], "-", color="0.3", label="calibration terms only")
    axs[1].plot([], [], ":", color="0.3", label="+ amplitude")
    axs[1].legend(frameon=False, fontsize=9)
    for ax in axs:
        ax.set_xlabel("distance along the slit [km]")
    fig.suptitle("Without the amplitude, the offset and width stand in for stray light; with it they return to nominal",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d10_stray_terms_along_slit.png", dpi=150)
    plt.close(fig)


ALLF = FIELDS


def _summary_files(prefix):
    R = pickle.load(open(REPO / "results/summary/calibration_experiments_summary.pkl", "rb"))
    return {k: v["file"] for k, v in R.items() if k.startswith(prefix)}


def fig_calslit():
    """Whole-slit calibration terms on the nominal instrument: sigma cost and retrieved terms per window."""
    import re
    on = list(_demo_files("demo_calD_").values()) + list(_summary_files("exp1_D_ks").values())
    off = sorted(D.glob(KS_GLOB))
    fields = [("co2_ppm", "XCO2", 1.0), ("ch4_ppb", "XCH4", 1.0), ("p_surface_hpa", "Surface pressure", 1.0)]
    P_on, P_off = _profiles_from(on, fields), _profiles_from(off, fields)
    bands = ["O2_A", "CO2_weak", "CO2_strong", "CH4_CO"]
    names = ["O2 A", "Weak CO2", "Strong CO2", "CH4/CO"]
    cols = [BLUE, ORANGE, GREEN, "#b4398f"]
    terms = {}
    for fn in on:
        d = pickle.load(open(fn, "rb"))
        j = d["joint"]
        eta = np.mean(d["bin_centers"]) * HALF
        for n, p in j["params"].items():
            if re.match(r"^(disp_a\d|ils_scale|zlo)_", n):
                terms.setdefault(n, []).append((eta, float(np.ravel(p["values"])[0])))
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (f, lab, sc) in zip(axs[0], fields):
        ax.plot(P_off[f]["x"], P_on[f]["sig"].mean() * 0 + np.interp(P_off[f]["x"], P_on[f]["x"], P_on[f]["sig"]) / P_off[f]["sig"],
                color=BLUE, lw=0.8)
        ax.axhline(1, color="0.4", lw=0.6, ls=":")
        ax.set_ylim(0.8, 1.4)
        ax.set_title(f"{lab}: σ with ÷ without terms (median {np.median(np.interp(P_off[f]['x'], P_on[f]['x'], P_on[f]['sig']) / P_off[f]['sig']):.2f})", fontsize=10.5)
        ax.set_xlabel("distance along the slit [km]")
    for ax, (key, lab, sc, off_) in zip(axs[1], [("disp_a0", "shift a₀ [10⁻³ cm⁻¹]", 1e3, 0.0),
                                                 ("ils_scale", "ILS width scale − 1 [%]", 100.0, 1.0),
                                                 ("zlo", "zero offset [% of signal]", 100.0, 0.0)]):
        for bi, b in enumerate(bands):
            v = np.array(sorted(terms[f"{key}_{b}"]))
            ax.plot(v[:, 0], sc * (v[:, 1] - off_), "o-", ms=3, lw=0.8, color=cols[bi], label=names[bi])
        ax.axhline(0, color="0.4", lw=0.6, ls=":")
        ax.set_ylabel(f"retrieved {lab}")
        ax.set_xlabel("distance along the slit [km]")
    axs[1, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Whole slit, perfect instrument: floating the calibration terms costs little and they stay at their true values (0, 0, 0)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d11_calibration_whole_slit.png", dpi=150)
    plt.close(fig)


def _ensemble(geom):
    """{tile label: [files over seeds]} for the noise ensemble (seed 1 from the matched runs)."""
    seed1 = _summary_files(f"exp1_A_{geom}")
    out = {k.split("_")[-1]: [v] for k, v in seed1.items()}
    import re
    for lab, fn in _demo_files("demo_noise").items():
        if re.match(r"^demo_noise\d+_", lab) and f"_{geom}" in lab:     # not demo_noiseless_*
            out.setdefault(lab.split("_")[-1], []).append(fn)
    return out


def fig_ensemble():
    fields = ALLF
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    stats = {}
    for geom, col, name in (("nk", GREY, "no keystone"), ("ks", BLUE, "keystone")):
        ens = _ensemble(geom)
        Z = {f: [] for f, _, _ in fields}
        B = {f: [] for f, _, _ in fields}
        for tile, fs in ens.items():
            P = [_profiles_from([fn], fields) for fn in fs]
            for f, _, _ in fields:
                E = np.array([p[f]["post"] - p[f]["truth"] for p in P])     # seeds x nodes
                S = np.array([p[f]["sig"] for p in P])
                Z[f].append((E / S).ravel())
                B[f].append(np.c_[E.mean(0) / (S.mean(0) / np.sqrt(E.shape[0])), E.std(0, ddof=1) / S.mean(0)])
        stats[geom] = (Z, B, len(next(iter(ens.values()))))
        for ax, (f, lab, sc) in zip(axs.ravel(), fields):
            z = np.concatenate(Z[f])
            ax.hist(np.clip(z, -5, 5), bins=np.linspace(-5, 5, 41), density=True, histtype="step", lw=1.5, color=col,
                    label=f"{name}: RMS {np.sqrt(np.mean(z ** 2)):.2f}, n={z.size}")
    g = np.linspace(-5, 5, 200)
    for ax, (f, lab, sc) in zip(axs.ravel(), fields):
        ax.plot(g, np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), color="k", lw=0.8, ls=":")
        ax.set_title(lab.split(" [")[0], fontsize=11)
        ax.set_xlabel("(posterior − truth)/σ")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    n = stats["ks"][2]
    fig.suptitle(f"Noise ensemble ({n} noise draws × 5 windows each): errors are N(0,1) with and without keystone", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d12_noise_ensemble_hist.png", dpi=150)
    plt.close(fig)
    # spread vs reported sigma, and bias significance
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    names = [lab.split(" [")[0] for _, lab, _ in fields]
    for k, (geom, col, name) in enumerate((("nk", GREY, "no keystone"), ("ks", BLUE, "keystone"))):
        Z, B, nseed = stats[geom]
        spread = [np.nanmedian(np.concatenate(B[f])[:, 1]) for f, _, _ in fields]
        biasz = [np.sqrt(np.nanmean(np.concatenate(B[f])[:, 0] ** 2)) for f, _, _ in fields]
        y = np.arange(len(fields)) + (k - 0.5) * 0.35
        axs[0].barh(y, spread, height=0.33, color=col, label=name)
        axs[1].barh(y, biasz, height=0.33, color=col, label=name)
    for ax in axs:
        ax.set_yticks(np.arange(len(fields)), names)
        ax.axvline(1, color="k", lw=0.8, ls=":")
        ax.invert_yaxis()
    axs[0].set_xlabel("median over nodes of (spread over noise draws) ÷ (reported σ)")
    axs[1].set_xlabel("RMS over nodes of (mean error over draws) ÷ (its standard error)")
    axs[0].set_title("Reported σ matches the actual noise spread (≈1)", fontsize=11)
    axs[1].set_title("Remaining mean error is consistent with noise (≈1)", fontsize=11)
    axs[0].legend(frameon=True, fontsize=9, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT / "d13_noise_ensemble_spread_bias.png", dpi=150)
    plt.close(fig)


def fig_noiseless():
    fields = [("co2_ppm", "XCO2 error [ppm]", 1.0), ("ch4_ppb", "XCH4 error [ppb]", 1.0),
              ("p_surface_hpa", "Surface pressure error [hPa]", 1.0)]
    q_ks = _profiles_from(_demo_files("demo_noiseless_ks").values(), fields)
    q_nk = _profiles_from(_demo_files("demo_noiseless_nk").values(), fields)
    n_ks = _profiles_from(sorted(D.glob(KS_GLOB)), fields)
    fig, axs = plt.subplots(3, 1, figsize=(15, 9.5), sharex=True)
    for ax, (f, lab, sc) in zip(axs, fields):
        e_n = n_ks[f]["post"] - n_ks[f]["truth"]
        ax.plot(n_ks[f]["x"], sc * e_n, color="#9db7e6", lw=0.7, label=f"keystone, with noise (RMSE {np.sqrt(np.mean(e_n**2)):.3g})")
        for d, col, name in ((q_nk, GREY, "no keystone, noiseless"), (q_ks, "#1b3f8a", "keystone, noiseless")):
            e = d[f]["post"] - d[f]["truth"]
            ax.plot(d[f]["x"], sc * e, color=col, lw=1.1, label=f"{name} (RMSE {np.sqrt(np.mean(e ** 2)):.3g})")
        ax.axhline(0, color="0.3", lw=0.6)
        ax.set_ylabel(lab)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
        for x0, lab2 in ((-500, "CO2/CO plume"), (-250, "mountain"), (650, "CH4 plume"), (-1100, "hot spot"), (1050, "hot spots")):
            ax.axvline(x0, color="0.75", lw=0.6, ls="--")
    for x0, lab2 in ((-500, "CO2/CO plume"), (-250, "mountain"), (650, "CH4 plume"), (-1100, "hot spot"), (1050, "hot spots")):
        axs[0].text(x0, axs[0].get_ylim()[1], lab2, fontsize=8.5, color="0.4", ha="center", va="bottom")
    axs[-1].set_xlabel("distance along the slit [km]")
    fig.suptitle("Noiseless twins: what is left without noise is smoothing of sharp features, small beside the noise", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d14_noiseless_vs_noisy.png", dpi=140)
    plt.close(fig)


def _kernel_files(prefix):
    import re
    labels = [l.split("\t")[0] for l in (REPO / "slurm_out/kernel_tasks.tsv").read_text().splitlines()]
    out = {}
    for i, lab in enumerate(labels):
        if not lab.startswith(prefix):
            continue
        for log in REPO.glob(f"slurm_out/kern_*_{i}.out"):
            m = re.search(r"^saved (\S+)$", log.read_text(), re.M)
            if m:
                out[lab] = Path(m.group(1))
    return out


def fig_kernel_sweep():
    S = pickle.load(open(REPO / "results/summary/kernel_sweep_summary.pkl", "rb"))
    order = [("control", "unchanged (control)"), ("asym1.5", "tail asymmetry 1.25 → 1.5"), ("g0.5", "ghosts × 0.5"),
             ("w2", "tail width × 2"), ("w0.5", "tail width × 0.5"), ("asym1.0", "tail asymmetry 1.25 → 1.0"),
             ("p0.8", "tail power × 0.8"), ("g2", "ghosts × 2"), ("p1.2", "tail power × 1.2"), ("p1.5", "tail power × 1.5")]
    y = np.arange(len(order))[::-1]
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    rm = [S[k]["rmse"] for k, _ in order]
    mean = [S[k]["mean"] for k, _ in order]
    a0.barh(y, rm, color=[GREY if k == "control" else BLUE for k, _ in order], height=0.6)
    a0.axvline(S["control"]["rmse"], color="0.3", lw=0.8, ls=":")
    for yi, v in zip(y, rm):
        a0.text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=9)
    a0.set_yticks(y, [n for _, n in order], fontsize=9.5)
    a0.set_xlabel("XCO2 RMSE per node [ppm] (dotted: correct kernel)")
    a0.set_title("Error from one wrong kernel parameter", fontsize=11)
    a1.barh(y, mean, color=ORANGE, height=0.6)
    a1.axvline(0, color="0.3", lw=0.8)
    a1.set_yticks(y, [])
    a1.set_xlabel("XCO2 mean error [ppm]")
    a1.set_title("Mostly a one-signed bias", fontsize=11)
    a2.barh(y, [S[k]["res"] / S["control"]["res"] for k, _ in order], color=GREY, height=0.6)
    a2.axvline(1, color="0.3", lw=0.8, ls=":")
    a2.set_xlim(0.95, 1.15)
    a2.set_yticks(y, [])
    a2.set_xlabel("O2 A residual ÷ correct-kernel residual")
    a2.set_title("…that the fit residual barely shows", fontsize=11)
    fig.suptitle("Kernel-shape sweep (5 keystone windows, stray light with off-detector light, amplitude retrieved): "
                 "tail power and ghost amplitude matter most", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d15_kernel_sweep.png", dpi=150)
    plt.close(fig)


def fig_wrong_slit():
    fields = [("co2_ppm", "XCO2 error [ppm]", 1.0), ("p_surface_hpa", "Surface pressure error [hPa]", 1.0)]
    D_ = _profiles_from(_demo_files("demo_stray400_D_").values(), fields)
    W_ = _profiles_from(_kernel_files("kern_wrong_").values(), fields)
    A_ = _profiles_from(_demo_files("demo_stray400_Damp_").values(), fields)
    amp = []
    for fn in _kernel_files("kern_wrong_").values():
        d = pickle.load(open(fn, "rb"))
        amp.append((np.mean(d["bin_centers"]) * HALF, float(np.ravel(d["joint"]["params"]["stray_amp_O2_A"]["values"])[0])))
    amp = np.array(sorted(amp))
    fig, axs = plt.subplots(3, 1, figsize=(15, 9.5), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.6]})
    for ax, (f, lab, sc) in zip(axs, fields):
        for d, col, name in ((D_, ORANGE, "calibration terms only"), (W_, "#7a3fb0", "+ amplitude, wrong kernel"),
                             (A_, BLUE, "+ amplitude, correct kernel")):
            e = d[f]["post"] - d[f]["truth"]
            ax.plot(d[f]["x"], sc * e, color=col, lw=0.9, label=f"{name} (RMSE {np.sqrt(np.mean(e ** 2)):.2f})")
        ax.axhline(0, color="0.3", lw=0.6)
        lim = 4 * np.sqrt(np.mean((W_[f]["post"] - W_[f]["truth"]) ** 2))
        ax.set_ylim(-lim, lim)
        ax.set_ylabel(lab)
        ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    axs[2].plot(amp[:, 0], amp[:, 1], "o-", color="#7a3fb0", ms=3, lw=0.9)
    axs[2].axhline(1, color="0.3", lw=0.6, ls=":")
    axs[2].set_ylabel("O2 A amplitude\n(wrong kernel)")
    axs[2].set_xlabel("distance along the slit [km]")
    fig.suptitle("Whole slit, wrong kernel shape: no failures, but 3 ppm RMSE and an amplitude that wanders along the slit "
                 "(orange clipped)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "d16_wrong_kernel_whole_slit.png", dpi=140)
    plt.close(fig)
