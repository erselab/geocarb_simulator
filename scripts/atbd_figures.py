"""Figures for the ATBD (2026-12-06): calibration terms and stray light.

Reads the experiment summaries written by summarize_calibration_experiments.py and, for the
spectral-residual figure, the per-run result pickles named in the Slurm logs.

    python scripts/atbd_figures.py            # -> plots/atbd/fig09_*.png, fig10_*.png, fig11_*.png
"""
import pickle
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), "/scratch/scrowel3_lab/gert"]
OUT = REPO / "plots/atbd"
SUM = REPO / "results/summary"

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GREY, BLUE, ORANGE, GREEN = "#9a9a9a", "#2a6fdb", "#e0782f", "#2e9e6a"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})


def mean_err(rs, g):
    return float(np.mean([r["gas"][g][0] for r in rs]))


def sel(R, exp, cfg, geom="ks"):
    return [r for r in R.values() if r["exp"] == exp and r["cfg"] == cfg and r["tile"].startswith(geom)]


def fig_calibration():
    R = pickle.load(open(SUM / "calibration_experiments_summary.pkl", "rb"))
    errs = [("shift", "Shift\n0.05 cm⁻¹"), ("stretch", "Stretch\n0.02 cm⁻¹"), ("ilsw", "ILS width\n+3%"),
            ("offset", "Zero offset\n+0.5%"), ("combined", "All four")]
    gases = [("co2_ppm", "XCO2 error [ppm]", 0.177), ("ch4_ppb", "XCH4 error [ppb]", 1.69),
             ("p_surface_hpa", "Surface pressure error [hPa]", 0.12)]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
    x = np.arange(len(errs))
    for ax, (g, lab, sig) in zip(axs, gases):
        off = [mean_err(sel(R, f"exp2_{e}", "A"), g) for e, _ in errs]
        on = [mean_err(sel(R, f"exp2_{e}", "D"), g) for e, _ in errs]
        ax.axhspan(-sig, sig, color=GREY, alpha=0.18, lw=0)
        ax.bar(x - 0.2, off, 0.38, color=GREY, label="calibration terms not retrieved")
        ax.bar(x + 0.2, on, 0.38, color=BLUE, label="calibration terms retrieved")
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xticks(x, [e[1] for e in errs], fontsize=9)
        ax.set_ylabel(lab)
    axs[2].legend(fontsize=9, frameon=False, loc="upper right")
    fig.suptitle("Injected calibration errors: bias when ignored, removed when retrieved "
                 "(mean of 5 tiles; shaded = ±1σ posterior)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig09_calibration_injected_errors.png", dpi=150)
    plt.close(fig)


def fig_stray_bias():
    R3 = pickle.load(open(SUM / "calibration_experiment3_summary.pkl", "rb"))
    R4 = pickle.load(open(SUM / "calibration_experiment4_summary.pkl", "rb"))
    R1 = pickle.load(open(SUM / "calibration_experiments_summary.pkl", "rb"))
    cases = [("Calibration\nterms only", {"stray0": sel(R3, "exp3_stray0", "D"), "stray400": sel(R4, "exp4_stray400", "D")}),
             ("+ amplitude,\nwrong kernel", {"stray0": sel(R4, "exp4_stray0", "Dampwrong"), "stray400": sel(R4, "exp4_stray400", "Dampwrong")}),
             ("+ amplitude,\ncorrect kernel", {"stray0": sel(R4, "exp4_stray0", "Damp"), "stray400": sel(R4, "exp4_stray400", "Damp")})]
    nominal = sel(R1, "exp1", "D")
    gases = [("co2_ppm", "XCO2 error [ppm]"), ("ch4_ppb", "XCH4 error [ppb]"), ("p_surface_hpa", "Surface pressure error [hPa]"),
             ("resid", "O2 A-band residual rms [radiance units]")]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.4))
    x = np.arange(len(cases))
    for ax, (g, lab) in zip(axs, gases):
        for k, (truth, col, name) in enumerate((("stray0", ORANGE, "stray light, on-chip only"),
                                                ("stray400", GREEN, "stray light + 400 px off-chip"))):
            if g == "resid":
                v = [np.mean([r["resid_rms_by_band"][0] for r in c[1][truth]]) for c in cases]
                sd = None
            else:
                v = [mean_err(c[1][truth], g) for c in cases]
                sd = [np.std([r["gas"][g][0] for r in c[1][truth]]) for c in cases]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, yerr=sd, capsize=3, label=name, error_kw={"lw": 0.8})
        if g == "resid":
            ax.axhline(0.18, color=BLUE, lw=1, ls="--")
            ax.text(len(cases) - 0.5, 0.185, "no stray light", color=BLUE, fontsize=9, ha="right", va="bottom")
        else:
            s = np.mean([r["gas"][g][2] for r in nominal])
            ax.axhspan(-s, s, color=GREY, alpha=0.18, lw=0)
            ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xticks(x, [c[0] for c in cases], fontsize=9)
        ax.set_ylabel(lab)
    axs[0].legend(fontsize=9, frameon=False, loc="lower right")
    fig.suptitle("Stray light: retrieving its amplitude removes the bias the calibration terms leave "
                 "(mean ± sd of 5 tiles; shaded = ±1σ posterior)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig10_stray_light_bias.png", dpi=150)
    plt.close(fig)


def _file_for(log_glob, label, tasks):
    labels = [l.split("\t")[0] for l in (REPO / tasks).read_text().splitlines()]
    i = labels.index(label)
    log = sorted(REPO.glob(log_glob.format(i=i)))[-1]
    return Path(re.search(r"^saved (\S+)$", log.read_text(), re.M).group(1))


def fig_stray_residual(tile="ks12"):
    import gd_joint_block_retrieve as gjr
    from geocarb_gert import gd_polynomials as gdp
    R1 = pickle.load(open(SUM / "calibration_experiments_summary.pkl", "rb"))
    runs = [("stray light, calibration terms only", _file_for("slurm_out/calexp3_2657175_{i}.out", f"exp3_stray0_D_{tile}",
                                                               "slurm_out/calexp3_tasks.tsv"), ORANGE),
            ("stray light, + amplitude", _file_for("slurm_out/calexp4_2660571_{i}.out", f"exp4_stray0_Damp_{tile}",
                                                   "slurm_out/calexp4_tasks.tsv"), BLUE),
            ("no stray light, calibration terms", R1[f"exp1_D_{tile}"]["file"], "0.15")]
    wl, _ = gdp.xy_to_wavelength_slit(0, np.arange(1024.0), np.full(1024, 511.5))
    wl = np.asarray(wl) * 1e3
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(13, 6.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    for k, (name, f, col) in enumerate(runs):
        d = pickle.load(open(f, "rb"))
        n0 = int(d["n_data_by_band"][0])
        shape = (n0 // 1024, 1024)                          # band 0 = the first n0 data, detector rows x columns
        y = np.asarray(d["y"])[:n0].reshape(shape)
        r = np.asarray(d["resid"])[:n0].reshape(shape)
        sig = np.sqrt(gjr.geocarb_noise_model(0).N0 ** 2 + gjr.geocarb_noise_model(0).N1 * np.abs(y))
        z = (r / sig).mean(axis=0) * np.sqrt(shape[0])      # column mean, in units of the mean's own noise
        if k == 0:
            a0.plot(wl, y.mean(axis=0) / np.percentile(y.mean(axis=0), 98), color="0.25", lw=0.6)
        a1.plot(wl, z, color=col, lw=0.7 if k < 2 else 0.6, ls="-" if k < 2 else (0, (2, 1.5)), label=f"{name}  (rms {np.sqrt(np.mean(z ** 2)):.1f})")
    a0.set_ylabel("O2 A-band signal\n(row mean, normalised)")
    a1.set_ylabel("column-mean residual / σ")
    a1.set_xlabel("wavelength [nm]")
    a1.axhline(0, color="0.3", lw=0.6)
    a1.legend(fontsize=9, frameon=False, loc="lower left")
    a0.set_title(f"O2 A band, keystone tile {tile[2:]}: the stray-light misfit sits in the deep lines and disappears "
                 "when its amplitude is retrieved", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig11_stray_light_o2a_residual.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_keystone()
    fig_calibration()
    fig_stray_bias()
    fig_stray_residual()
    print("wrote", sorted(p.name for p in OUT.glob("fig*.png")))


def fig_keystone():
    """Figure 1: keystone geometry -- slit position seen by a detector row along the band, and rows crossed."""
    from geocarb_gert.gd_polynomials import xy_to_wavelength_slit, eta_of_s, rows_crossed, N_PX
    names = ["O2 A (FPA0)", "Weak CO2 (FPA1)", "Strong CO2 (FPA2)", "CH4/CO (FPA3)"]
    cols = [BLUE, ORANGE, GREEN, "#b4398f"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 4.8))
    c = np.arange(N_PX, dtype=float)
    for f in range(4):
        for r, ls in ((40, "-"), (512, "--"), (980, ":")):
            _, s = xy_to_wavelength_slit(f, c, np.full(N_PX, float(r)))
            eta = eta_of_s(f, s)
            _, s0 = xy_to_wavelength_slit(f, np.array([0.0, 1023.0]), np.array([r - 0.5, r + 0.5]))
            rowpitch = abs(np.diff(eta_of_s(f, np.asarray(s0)))[0]) if False else 2.0 / N_PX
            a0.plot(c, (eta - eta[N_PX // 2]) / rowpitch, color=cols[f], ls=ls, lw=1.1,
                    label=names[f] if r == 40 else None)
        rows = np.arange(N_PX, dtype=float)
        _, s_ref = xy_to_wavelength_slit(f, np.full(N_PX, 1023.0 if f in (0, 2) else 0.0), rows)
        a1.plot(eta_of_s(f, s_ref), rows_crossed(f, rows), color=cols[f], lw=1.4, label=names[f])
    a0.set_xlabel("detector column (dispersion direction)")
    a0.set_ylabel("slit position seen, relative to the row's centre [rows]")
    a0.set_title("Keystone: one detector row samples a drifting slit position\n(solid row 40, dashed row 512, dotted row 980)",
                 fontsize=11)
    a0.axhline(0, color="0.5", lw=0.6)
    a0.legend(fontsize=9, frameon=False)
    a1.set_xlabel("slit position η")
    a1.set_ylabel("rows crossed by one detector row's trace")
    a1.set_title("Keystone amplitude along the slit, by band", fontsize=11)
    a1.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig01_keystone_geometry.png", dpi=150)
    plt.close(fig)


def _collect_arms():
    src = (REPO / "scripts/posterior_sigma_comparison.py").read_text().split("data = {}")[0]
    ns = {"__file__": str(REPO / "scripts/posterior_sigma_comparison.py"), "__name__": "psc"}
    exec(src, ns)
    D = REPO / "results/realistic_prior/multiband"
    pr = "mb_fpa0-1-2-3_r0-*_free-co2-ch4-co-p-h2o-t-albedo_cover_g1.0_etaslit_prior-realistic_geomcfg-fpa0-1-2-3_realistic_per_row"
    arms = {  # label -> (files, per_row, keystone)
        "Per-row, one albedo per row": (sorted(D.glob(pr + "_noise1_lmfast_albbins_albcorr1.pkl")), True, True),
        "Per-row, albedo resolved within the row": (sorted(D.glob(pr + "_noise1_lmfast_albcorr1.pkl")), True, True),
        "Joint block (3 rows per bin)": (sorted(D.glob("*g3.0_etaslit_prior-realistic_noise1_lmfast_albcorr1.pkl")), False, True),
        "Per-row, one albedo per row (no keystone)": (sorted(D.glob(pr + "_nokeystone_1row_noise1_nokeystone_lmfast_albbins_albcorr1.pkl")), True, False),
        "Joint block (no keystone)": (sorted(D.glob("*nokeystone_rowbins3_w33_noise1_nokeystone_lmfast_albcorr1.pkl")), False, False),
    }
    out = {}
    for k, (fs, per_row, ks) in arms.items():
        out[k] = (ns["collect"](fs, per_row), ks, len(fs))
    return out


def fig_keystone_results():
    arms = _collect_arms()
    print("arm | n files | CO2 median|err| / p95 / RMSE / median sigma | RMS(err/sigma) | psurf RMSE | CH4 RMSE")
    for k, (d, ks, n) in arms.items():
        e, s = d["co2_ppm"]["err"], d["co2_ppm"]["sig"]
        print(f"{k} | {n} | {np.median(np.abs(e)):.2f} / {np.percentile(np.abs(e), 95):.2f} / {np.sqrt(np.mean(e**2)):.2f} / "
              f"{np.median(s):.3f} | {np.sqrt(np.mean((e/s)**2)):.2f} | {np.sqrt(np.mean(d['p_surface_hpa']['err']**2)):.2f} | "
              f"{np.sqrt(np.mean(d['ch4_ppb']['err']**2)):.2f}")
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    style = {"Per-row, one albedo per row": ("#c0392b", 0.8), "Per-row, albedo resolved within the row": (ORANGE, 0.9),
             "Joint block (3 rows per bin)": (BLUE, 1.2)}
    for k, (col, lw) in style.items():
        d = arms[k][0]["co2_ppm"]
        o = np.argsort(d["eta"])
        a0.plot(d["eta"][o], d["err"][o], color=col, lw=lw, label=k)
    a0.set_yscale("symlog", linthresh=1.0)
    a0.axhline(0, color="0.3", lw=0.6)
    a0.set_xlabel("slit position η")
    a0.set_ylabel("XCO2 error [ppm] (symmetric log)")
    a0.set_title("With keystone: XCO2 error along the slit", fontsize=11)
    a0.legend(fontsize=9, frameon=False, loc="lower left")
    labels = list(arms)
    rmse = [np.sqrt(np.mean(arms[k][0]["co2_ppm"]["err"] ** 2)) for k in labels]
    sig = [np.median(arms[k][0]["co2_ppm"]["sig"]) for k in labels]
    y = np.arange(len(labels))[::-1]
    cols = ["#c0392b", ORANGE, BLUE, GREY, "#7fa6e8"]
    a1.barh(y, rmse, color=cols, height=0.6)
    a1.scatter(sig, y, color="k", marker="|", s=200, zorder=3, label="median posterior σ")
    for yi, v in zip(y, rmse):
        a1.text(v * 1.15, yi, f"{v:.2f}", va="center", fontsize=9)
    a1.set_xscale("log")
    a1.set_yticks(y, labels, fontsize=9)
    a1.set_xlabel("XCO2 RMSE [ppm] (log)")
    a1.set_title("XCO2 RMSE over the whole slit", fontsize=11)
    a1.legend(fontsize=9, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig02_keystone_perrow_vs_jointblock.png", dpi=150)
    plt.close(fig)
