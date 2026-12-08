"""Task list for the instrument-calibration experiments (2026-12-04).

Experiment 1 (cost): nominal truth; retrieve with nested calibration terms
  B = dispersion a0,a1;  C = B + ILS width scale;  D = C + zero-level offset.
  (A = no terms is the existing matched run with the same noise seed.)
Experiment 2 (recovery): a known calibration error in the TRUTH, retrieved with A (terms off:
  the bias it causes) and with D (terms on: does it come back?).

Tiles: a subset spanning the keystone range (max rows crossed over bands), keystone joint-block
(automatic tiling, g_ratio 3) plus the no-keystone joint-block tile at the same slit position
(geometry_config_fpa0-1-2-3_nokeystone_rowbins3_w33.json) -- the configurations of the matched
1 km albedo-correlation runs.

Experiment 3 (--exp3, 2026-12-05): echelle stray light (ghosts + tail, `--truth-stray`) in the TRUTH only,
  on-chip light only and with the order-sorting filter passing 400 reference-band px beyond each chip
  edge; retrieved with A and D. Keystone tiles only (keystone made no difference in experiments 1-2).
  Writes slurm_out/calexp3_tasks.tsv.

Writes slurm_out/calexp_tasks.tsv: one line per array task, "<label>\t<gd_multiband_window args>".
"""
from pathlib import Path

KS_TILES = {0: 10.0, 5: 6.5, 12: 3.9, 18: 5.3, 28: 8.5}   # keystone tile -> mean rows crossed
NK_TILE_AT = {0: 0, 5: 6, 12: 11, 18: 15, 28: 25}          # no-keystone tile at the same eta

COMMON = ("--fpas 0,1,2,3 --anchor-mode cover --free co2_ppm,ch4_ppb,co_ppb,p_surface_hpa,h2o_surface_vmr,"
          "t_offset_k,albedo --prior-fields realistic --noise-seed 1 --albedo-corr-km 1")
GEOM = {"ks": "--g-ratio 3 --tile {t}",
        "nk": "--g-ratio 1 --no-keystone --geometry-config geometry_config_fpa0-1-2-3_nokeystone_rowbins3_w33.json --tile {t}"}
RETR = {"A": "", "B": "--dispersion-order 1", "C": "--dispersion-order 1 --ils-scale",
        "D": "--dispersion-order 1 --ils-scale --zero-offset"}
ERRORS = {"combined": "disp_a0=0.05,disp_a1=0.02,ils_scale=1.03,zlo=0.005",
          "shift": "disp_a0=0.05", "stretch": "disp_a1=0.02", "ilsw": "ils_scale=1.03", "offset": "zlo=0.005"}

import sys
if "--kernel" in sys.argv:
    # Kernel-shape tests (2026-12-07): truth = fitted FPA0 kernel with 400 px off-detector light; retrieval =
    # calibration terms + stray-light amplitude with (1) the wrong-shape kernel over the whole slit, and
    # (2) one-parameter perturbations of the fitted kernel (input/stray_light/sweep/) on the five keystone windows.
    STRAY = "input/stray_light/stray_light_fpa0.yml"
    BASE = ("--fpas 0,1,2,3 --anchor-mode cover --free co2_ppm,ch4_ppb,co_ppb,p_surface_hpa,h2o_surface_vmr,"
            "t_offset_k,albedo --prior-fields realistic --albedo-corr-km 1 --noise-seed 1")
    TRUTH = f"--truth-stray {STRAY} --truth-stray-filter-px 400"
    AMP = "--stray-amp --stray-amp-sigma 3"
    lines = []
    for t in range(33):
        lines.append(f"kern_wrong_ks{t:02d}\t" + " ".join((BASE, GEOM["ks"].format(t=t), RETR["D"], AMP,
                     "--retrieval-stray input/stray_light/stray_light_fpa0_wrongshape.yml", TRUTH)))
    for v in ("control", "p0.8", "p1.2", "p1.5", "w0.5", "w2", "g0.5", "g2", "asym1.0", "asym1.5"):
        for kt in KS_TILES:
            lines.append(f"kern_{v}_ks{kt:02d}\t" + " ".join((BASE, GEOM["ks"].format(t=kt), RETR["D"], AMP,
                         f"--retrieval-stray input/stray_light/sweep/stray_light_fpa0_{v}.yml", TRUTH)))
    Path("slurm_out/kernel_tasks.tsv").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} tasks -> slurm_out/kernel_tasks.tsv")
    sys.exit()
if "--demo" in sys.argv:
    # Demonstration runs for the detailed results deck (2026-12-06):
    #  1. whole-slit stray light (keystone, +400 px off-detector): calibration terms (D), and D + amplitude;
    #  2. noise ensemble: seeds 2-10 on the five keystone windows and the matched no-keystone windows
    #     (seed 1 = the existing matched runs), joint block, no instrument terms;
    #  3. noiseless twins of the matched whole-slit keystone and no-keystone runs;
    #  4. whole-slit calibration terms (D) on the nominal instrument (the 5 windows already run are skipped).
    import json
    STRAY = "input/stray_light/stray_light_fpa0.yml"
    BASE = ("--fpas 0,1,2,3 --anchor-mode cover --free co2_ppm,ch4_ppb,co_ppb,p_surface_hpa,h2o_surface_vmr,"
            "t_offset_k,albedo --prior-fields realistic --albedo-corr-km 1")
    NK_CFG = "geometry_config_fpa0-1-2-3_nokeystone_rowbins3_w33.json"
    nk_tiles = [t["tile"] for t in json.load(open(NK_CFG))["tiles"]]
    lines = []
    def add(label, *parts):
        lines.append(f"{label}\t" + " ".join(p for p in parts if p))
    for cfg, extra in (("D", ""), ("Damp", f"--stray-amp --stray-amp-sigma 3 --retrieval-stray {STRAY}")):
        for t in range(33):
            add(f"demo_stray400_{cfg}_ks{t:02d}", BASE, "--noise-seed 1", GEOM["ks"].format(t=t), RETR["D"], extra,
                f"--truth-stray {STRAY} --truth-stray-filter-px 400")
    for seed in range(2, 11):
        for kt in KS_TILES:
            add(f"demo_noise{seed}_ks{kt:02d}", BASE, f"--noise-seed {seed}", GEOM["ks"].format(t=kt))
            add(f"demo_noise{seed}_nk{NK_TILE_AT[kt]:02d}", BASE, f"--noise-seed {seed}", GEOM["nk"].format(t=NK_TILE_AT[kt]))
    for t in range(33):
        add(f"demo_noiseless_ks{t:02d}", BASE, GEOM["ks"].format(t=t))
    for t in nk_tiles:
        add(f"demo_noiseless_nk{t:02d}", BASE, GEOM["nk"].format(t=t))
    for t in range(33):
        if t not in KS_TILES:
            add(f"demo_calD_ks{t:02d}", BASE, "--noise-seed 1", GEOM["ks"].format(t=t), RETR["D"])
    Path("slurm_out/demo_tasks.tsv").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} tasks -> slurm_out/demo_tasks.tsv")
    sys.exit()
if "--exp4" in sys.argv:
    # Experiment 4 (2026-12-05): retrieve a per-band amplitude of a stray-light kernel in the retrieval's own
    # forward model (--retrieval-stray + --stray-amp, prior 1, sigma 3). Kernel shape correct (the truth's) or
    # deliberately wrong (half-strength ghosts, steeper narrower symmetric tail: 3.5x less scattered energy).
    # Truths: nominal (no stray light) and experiment 3's two stray-light truths. Keystone tiles only.
    STRAY, WRONG = "input/stray_light/stray_light_fpa0.yml", "input/stray_light/stray_light_fpa0_wrongshape.yml"
    AMP = "--stray-amp --stray-amp-sigma 3"
    lines = []
    for truth, fx, cases in (("nominal", 0, (("Damp", STRAY, RETR["D"]),)),
                             ("stray0", 0, (("Damp", STRAY, RETR["D"]), ("Dampwrong", WRONG, RETR["D"]), ("Aamp", STRAY, ""))),
                             ("stray400", 400, (("Damp", STRAY, RETR["D"]), ("Dampwrong", WRONG, RETR["D"]), ("Aamp", STRAY, ""),
                                                # baselines again: the off-chip level changed from the 98th percentile
                                                # to the band-edge mean (linear), so experiment 3's +400 px truth moved
                                                ("D", None, RETR["D"]), ("A", None, "")))):
        for cfg, kern, retr in cases:
            for kt in KS_TILES:
                tr = "" if truth == "nominal" else f"--truth-stray {STRAY}"
                amp = f"{AMP} --retrieval-stray {kern}" if kern else ""
                args = " ".join(x for x in (COMMON, GEOM["ks"].format(t=kt), retr, amp,
                                            f"--truth-stray-filter-px {fx}", tr) if x)
                lines.append(f"exp4_{truth}_{cfg}_ks{kt:02d}\t{args}")
    Path("slurm_out/calexp4_tasks.tsv").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} tasks -> slurm_out/calexp4_tasks.tsv")
    sys.exit()
if "--exp3" in sys.argv:
    STRAY = "input/stray_light/stray_light_fpa0.yml"
    lines = []
    for fx in (0, 400):
        for r in ("D", "A"):
            for kt in KS_TILES:
                args = " ".join(x for x in (COMMON, GEOM["ks"].format(t=kt), RETR[r],
                                            f"--truth-stray {STRAY} --truth-stray-filter-px {fx}") if x)
                lines.append(f"exp3_stray{fx}_{r}_ks{kt:02d}\t{args}")
    Path("slurm_out/calexp3_tasks.tsv").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} tasks -> slurm_out/calexp3_tasks.tsv")
    sys.exit()

# order: experiment 1 and the combined-error runs first, single-error runs last
cases = [(f"exp1_{r}", r, None) for r in ("D", "C", "B")]
cases += [(f"exp2_{e}_{r}", r, ERRORS[e]) for e in ERRORS for r in ("D", "A")]
lines = []
for label, r, err in cases:
    for kt in KS_TILES:
        for g, t in (("ks", kt), ("nk", NK_TILE_AT[kt])):
            args = " ".join(x for x in (COMMON, GEOM[g].format(t=t), RETR[r],
                                        f"--truth-instrument {err}" if err else "") if x)
            lines.append(f"{label}_{g}{t:02d}\t{args}")
out = Path("slurm_out/calexp_tasks.tsv")
out.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} tasks -> {out}")
