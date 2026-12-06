"""Solve ONE window jointly across one or more bands (docs/MULTIBAND_PLAN.md phases 3-4).

The hi-res path of ``gd_joint_block_retrieve._solve_window`` generalised to N bands
(no aerosol for now, per the plan): one joint ``StateSpec`` (``multiband.MultiBandState``)
shared by all bands with independent per-band albedo rows; each band's forward model
and analytic Jacobian are the EXISTING single-band ones (``build_forward_state`` /
``jac.linearize``) evaluated on that band's view; the joint forward/Jacobian are those
stacked. With ONE band and ``--anchor-mode nominal`` this reproduces the single-band
driver's hi-res solve (the phase-3 gate).

Usage (real polynomials only -- keystone is never turned off):
  python gd_multiband_window.py --fpas 2 --rows 2:25-37 --anchor-mode nominal \
      --free co2_ppm,p_surface_hpa,h2o_surface_vmr,t_offset_k,albedo --anchor-workers 4
  python gd_multiband_window.py --fpas 0,2 --tile 12 --free p_surface_hpa,h2o_surface_vmr,t_offset_k,albedo
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import geosat_geometry as gg  # noqa: E402
import gert  # noqa: E402
import gd_joint_block_retrieve as gjr  # noqa: E402
from geocarb_gert import GEOCARB_BANDS, along_slit_scene as als, sample_geometries  # noqa: E402
from geocarb_gert import jacobians as jac  # noqa: E402
from geocarb_gert.joint_state import (build_forward_state, default_pad_for_psf, gauss_newton_state,  # noqa: E402
                                       pixel_density_bin_centers, state_spec_from_scene)
from geocarb_gert.multiband import BandRef, joint_spec_from_scene  # noqa: E402
from geocarb_gert.instrument_state import instrument_bases, parse_instrument_override  # noqa: E402
from geocarb_gert.multiband_geometry import geomcfg_tag  # noqa: E402
from geocarb_gert.multiband_geometry import (build_window_tiles_multiband, band_tables,  # noqa: E402
                                              joint_anchor_eta_range, eta_to_row)

_NO_AEROSOL = ("amplitude_aerosol", "height_aerosol", "thickness_aerosol")


def load_inputs():
    """absco, solar, geo, atm_center -- same construction as the driver's main()."""
    block = gg.geocarb_demo(verbose=False)["blocks"][0]
    _, _, geo = sample_geometries(block, n=1, seed=0)[0]
    absco = gert.ABSCOTable.load_all(str(gjr.GERT_ROOT / "input/absco/absco.h5"))
    solar = gert.SolarSpectrum.load(str(gjr.GERT_ROOT / "input/solar/solar.h5"))
    return absco, solar, geo, als.atmosphere_at(0.0)


def _wrap_relative_height(spectrum, spectrum_jac):
    """Surface-relative aerosol layer height (2026-09-27): the state row `height_offset_aerosol` [Pa] = p_surface*100 - height.
    The forward model still takes the absolute `height_aerosol`, rebuilt per anchor from the SAME anchor's p_surface, so the layer
    follows the surface when the pressure state moves. Chain rule for the Jacobian: dh/d(offset) = -1, dh/d(p_surface [hPa]) = +100."""
    def spectrum_(params, surface=None):
        surface = dict(surface or {})
        off = surface.pop("height_offset_aerosol", None)
        if off is not None:
            surface["height_aerosol"] = float(params["p_surface_hpa"]) * 100.0 - float(off)
        return spectrum(params, surface)

    def spectrum_jac_(params, rows, surface=None):
        surface = dict(surface or {})
        off = surface.pop("height_offset_aerosol", None)
        if off is None:
            return spectrum_jac(params, rows, surface)
        surface["height_aerosol"] = float(params["p_surface_hpa"]) * 100.0 - float(off)
        rows2 = [r for r in rows if r != "height_offset_aerosol"]
        want = "height_offset_aerosol" in rows
        if want and "height_aerosol" not in rows2:
            rows2.append("height_aerosol")
        S, d = spectrum_jac(params, rows2, surface)
        if want:
            dh = d["height_aerosol"]
            d["height_offset_aerosol"] = -dh
            if "p_surface_hpa" in d:
                d["p_surface_hpa"] = d["p_surface_hpa"] + 100.0 * dh
            if "height_aerosol" not in rows:
                d.pop("height_aerosol")
        return S, d
    return spectrum_, spectrum_jac_


def _perturb_aerosol_prior(spec, names, seed, floor_frac=0.05):
    """Draw each named free aerosol row's PRIOR MEAN from its own prior distribution (2026-09-27): a sample from N(prior, Sa_row) in
    the row's packed units (exponential correlation kernel, sigma in the row's units). The row's start point moves with its prior
    (x0 = prior for 'absolute', 0 for 'log'), the covariance is unchanged. A well-determined retrieval should land on the same
    posterior for every draw; the spread of the results measures how much the prior mean / starting point matters."""
    rng = np.random.default_rng(int(seed))
    info = {}
    for nm in names:
        p = spec[nm]
        if not p.free:
            continue
        d = np.linalg.cholesky(p.Sa_block() + 1e-12 * np.eye(p.n) * p.sigma ** 2) @ rng.normal(size=p.n)
        old = p.prior.copy()
        if p.kind == "log":
            p.prior = p.prior * np.exp(d)
        elif p.kind == "scale":
            p.prior = p.prior * (1.0 + d)
        else:
            p.prior = np.maximum(p.prior + d, floor_frac * old) if nm == "amplitude_aerosol" else p.prior + d
        info[nm] = dict(old_prior=old, new_prior=p.prior.copy(), draw=d)
    return info


def solve_window_multiband(rows_by_fpa: dict, free, *, inputs=None, prior_fields="structural",
                           g_ratio=None, anchor_density=4, anchor_mode="cover", solver="xrtm",
                           state_interp=None, prior_form=None, gamma=None, anchor_workers=1,
                           psf_fwhm_px=1.5, verbose=True, hook=None, aerosol=False,
                           bin_centers_override=None, noise_seed=None, truth_cloud=None, lm_fast=True, diagnostics=False,
                           height_param="absolute", amplitude_param="linear", perturb_aerosol_prior=None,
                           albedo_grid="anchors", albedo_corr_km=None, instrument_bases=(),
                           instrument_sigmas=None, truth_instrument=None, truth_stray=None, retrieval_stray=None):
    """Joint hi-res solve of one window.

    rows_by_fpa : {fpa: (row_lo, row_hi)}; the FIRST entry is the reference band (sets G).
    anchor_mode : "nominal" -- anchors at the reference band's rows +/- pad at the centre
                  column (exactly the single-band driver); "cover" -- a uniform eta grid
                  spanning every pixel of every band's padded rows (keystone included).
    bin_centers_override (2026-09-23, user: geometry-config override for cross-run bin
        alignment -- see scripts/gd_export_geometry_config.py's own docstring): an explicit eta
        array replacing `pixel_density_bin_centers`'s own computation, e.g. so this run's bins
        land at the SAME eta positions as a single-band run given the same geometry config. `G`
        is then `len(bin_centers_override)`, not `width_ref / g_ratio`.
    """
    cfg = gjr._defaults
    g_ratio = cfg.g_ratio if g_ratio is None else g_ratio
    state_interp = cfg.state_interp if state_interp is None else state_interp
    prior_form = cfg.prior_form if prior_form is None else prior_form
    gamma = cfg.gamma if gamma is None else gamma
    free = tuple(free)
    fpas = list(rows_by_fpa)
    ref = fpas[0]
    absco, solar, geo, atm_center = inputs or load_inputs()
    retrieval_pad = default_pad_for_psf(psf_fwhm_px)

    # ---- per-band optics/instrument ------------------------------------------------
    B = {}
    for f in fpas:
        wide_win, wide_inst, albedo = gjr.band_basics(f, atm_center, absco, geo, solar)
        lo, hi = rows_by_fpa[f]
        B[f] = dict(fpa=f, label=GEOCARB_BANDS[f][0], wide_inst=wide_inst, albedo=albedo,
                    wn_hires=wide_inst.windows[0].wn_hires, ils=wide_inst.windows[0].ils,
                    rows=np.arange(lo, hi + 1),
                    spectrum=gjr._make_state_spectrum(absco, wide_inst, geo, solar, albedo, solver=solver),
                    spectrum_jac=jac.make_spectrum_jac(absco, wide_inst, geo, solar, albedo, solver=solver))
        B[f]["eta_all"] = np.stack([gjr._eta_of(f, np.arange(1024.0), np.full(1024, float(i)))
                                    for i in B[f]["rows"]])

    if height_param == "surface_relative":
        for f in fpas:
            B[f]["spectrum_truth"] = B[f]["spectrum"]
            B[f]["spectrum"], B[f]["spectrum_jac"] = _wrap_relative_height(B[f]["spectrum"], B[f]["spectrum_jac"])

    # ---- shared eta bins and anchors ------------------------------------------------
    width_ref = len(B[ref]["rows"])
    if bin_centers_override is not None:
        bin_centers = np.asarray(bin_centers_override, dtype=float)
        G = bin_centers.size
    else:
        G = max(2, int(round(width_ref / g_ratio)))
        bin_centers = pixel_density_bin_centers(np.concatenate([B[f]["eta_all"].ravel() for f in fpas]), G)
    anchor_ext = max(gjr.PAD, retrieval_pad)
    if anchor_mode == "nominal":
        lo, hi = rows_by_fpa[ref]
        a_lo, a_hi = max(0, lo - anchor_ext), min(gjr.ROW_MAX_IDX, hi + anchor_ext)
        anchor_rows = np.arange(a_lo, a_hi + 1e-9, 1.0 / anchor_density)
        anchor_etas = np.sort(gjr._eta_of(ref, np.full(len(anchor_rows), 512.0), anchor_rows.astype(float)))
    elif anchor_mode == "cover":
        class _W:                      # minimal MBWindow-shaped holder for joint_anchor_eta_range
            rows = rows_by_fpa
        e_lo, e_hi = joint_anchor_eta_range(_W, anchor_ext)
        step = band_tables(ref)["spacing"] / anchor_density
        anchor_etas = np.arange(e_lo, e_hi + 0.5 * step, step)
    else:
        raise ValueError(f"anchor_mode must be 'nominal' or 'cover', got {anchor_mode!r}")

    # ---- truth per band (the retrieval's own forward model at a fully frozen state) ----
    strip = () if aerosol else _NO_AEROSOL     # aerosol arm: the truth scene carries the aerosol layer
    truth_surface = {k: v for k, v in als.SURFACE_FIELDS.items() if k not in strip}
    if truth_cloud is not None:
        # CLOUD CONTAMINATION (2026-09-25): the truth carries a liquid cloud (cloud_scene.Cloud) rendered with the XRTM
        # multiple-scattering solver, while the retrieval below stays as configured (typically single_scatter, no
        # aerosol/cloud). The truth is therefore NOT the retrieval's own forward model here -- that is the point. A
        # truth_cloud with tau0 = 0 is the matching clear-sky control (same XRTM truth, no cloud), so the clear-sky
        # multiple-scattering vs single_scatter difference can be subtracted out of any cloud effect.
        truth_surface = {**als.SURFACE_FIELDS, **truth_cloud.surface_fields()}
    y_true, Sy, noise_check, instrument_ref = {}, {}, {}, {}
    for f in fpas:
        b = B[f]
        truth_spec = state_spec_from_scene(anchor_etas, free=(), fields=als.STATE_FIELDS, band_label=b["label"],
                                           surface_fields=truth_surface, surface_positions=anchor_etas,
                                           kinds=gjr.ROW_KINDS, sigmas=gjr.ROW_SIGMAS)
        truth_spectrum = b.get("spectrum_truth", b["spectrum"])
        prev_type = os.environ.get("GEOCARB_AEROSOL_TYPE")
        if truth_cloud is not None:
            truth_spectrum = gjr._make_state_spectrum(absco, b["wide_inst"], geo, solar, b["albedo"], solver="xrtm")
            os.environ["GEOCARB_AEROSOL_TYPE"] = "cloud_water"      # truth only; restored right after the truth forward
        if truth_instrument and truth_instrument.get("zlo", 0.0) != 0.0:
            # the zero offset is a fraction of the band's own nominal signal level: render once without it
            y_nom = build_forward_state(f, b["rows"], anchor_etas, truth_spec, truth_spectrum, b["wn_hires"], b["ils"],
                                        pad=retrieval_pad, state_interp=state_interp, n_workers=anchor_workers,
                                        spatial_psf_fwhm_px=psf_fwhm_px)(np.array([]))
            instrument_ref[f] = {"zlo_ref": float(np.median(y_nom))}
        fixed_t = truth_instrument
        if truth_stray is not None:
            fixed_t = {**(truth_instrument or {}), "stray": stray_for_band(f, truth_stray)}
        fwd_t = build_forward_state(f, b["rows"], anchor_etas, truth_spec, truth_spectrum, b["wn_hires"], b["ils"],
                                    pad=retrieval_pad, state_interp=state_interp, n_workers=anchor_workers,
                                    spatial_psf_fwhm_px=psf_fwhm_px, fixed_instrument=fixed_t,
                                    instrument_ref=instrument_ref.get(f))
        y_true[f] = fwd_t(np.array([]))
        # 2026-11-24: reference signal level for the zero-level-offset row (a fraction of it): the band's median
        # noiseless truth signal -- a fixed unit, not a fitted quantity
        instrument_ref.setdefault(f, {"zlo_ref": float(np.median(y_true[f]))})
        if truth_cloud is not None:
            if prev_type is None:
                os.environ.pop("GEOCARB_AEROSOL_TYPE", None)
            else:
                os.environ["GEOCARB_AEROSOL_TYPE"] = prev_type
        sigma = gjr.geocarb_noise_model(f).sigma([y_true[f]], [None])
        Sy[f] = 1.0 / np.maximum(sigma, gjr._SIGMA_FLOOR) ** 2
        if noise_seed is not None:
            # signal-dependent shot noise (sigma^2 = N0^2 + N1|I|, the band's own noise model) drawn on
            # top of the noiseless representative truth; Sy above stays the noiseless-signal sigma, as in
            # the single-band driver. Seed keyed on (seed, fpa, row range) so the SAME band/tile gets the
            # bit-identical realization in the single-band driver (paired comparison).
            rng = np.random.default_rng([int(noise_seed), int(f), int(rows_by_fpa[f][0]), int(rows_by_fpa[f][1])])
            nz = rng.normal(0.0, sigma)
            noise_check[f] = (int(nz.size), float(nz.sum()))
            y_true[f] = y_true[f] + nz

    # ---- joint state -----------------------------------------------------------------
    free_set = set(free)
    imperfect = als.PRIOR_FIELD_SETS[prior_fields]
    imperfect_surface = als.SURFACE_PRIOR_FIELD_SETS.get(prior_fields, als.SURFACE_FIELDS)
    prior_fields_resolved = {n: (fn if n in free_set else als.STATE_FIELDS[n]) for n, fn in imperfect.items()}
    surface_resolved = {n: (fn if n in free_set else als.SURFACE_FIELDS[n]) for n, fn in imperfect_surface.items()
                        if n not in strip}
    kinds_, sigmas_ = dict(gjr.ROW_KINDS), dict(gjr.ROW_SIGMAS)
    if amplitude_param == "log":
        kinds_["amplitude_aerosol"] = "log"
        sigmas_["amplitude_aerosol"] = 0.7          # ln units: a factor of ~2 (the linear row's sigma equals its prior, ~100%)
    free_eff = tuple(free)
    if height_param == "surface_relative" and aerosol and "height_aerosol" in free_set:
        h_prior = imperfect_surface["height_aerosol"]
        p_prior = imperfect["p_surface_hpa"] if "p_surface_hpa" in free_set else als.STATE_FIELDS["p_surface_hpa"]
        surface_resolved.pop("height_aerosol", None)
        surface_resolved["height_offset_aerosol"] = lambda x, label=None, _h=h_prior, _p=p_prior: (
            np.asarray(_p(x), dtype=float) * 100.0 - np.asarray(_h(x, label), dtype=float))
        kinds_["height_offset_aerosol"] = "absolute"
        sigmas_["height_offset_aerosol"] = gjr.ROW_SIGMAS["height_aerosol"]
        free_set = (free_set - {"height_aerosol"}) | {"height_offset_aerosol"}
        free_eff = tuple("height_offset_aerosol" if n == "height_aerosol" else n for n in free)
    row_positions = {n: anchor_etas for n in prior_fields_resolved if n not in free_set}
    if albedo_grid == "bins":
        # 2026-11-21 diagnostic: retrieved albedo on the gas bin grid instead of the 4x-denser anchor grid (truth is
        # still rendered on the anchors). Tests whether albedo's extra freedom inflates the joint-block gas sigma.
        row_positions["albedo"] = bin_centers
    elif albedo_grid != "anchors":
        raise ValueError(f"albedo_grid must be 'anchors' or 'bins', got {albedo_grid!r}")
    if aerosol:     # aerosol is gas-like (broad scale): free aerosol rows ride the coarse eta bins, as in the single-band driver
        for n in ("amplitude_aerosol", "height_aerosol", "height_offset_aerosol"):
            if n in free_set:
                row_positions[n] = bin_centers
    bands = [BandRef(f, B[f]["label"]) for f in fpas]
    # 2026-11-23 (user: "The prior should not assume long correlations in space for the albedo - it varies on short
    # scales by a lot in the real world"): albedo_corr_km overrides only albedo's prior correlation length (default
    # input/retrieval_defaults.yml, ~30 km); every other row keeps its own default.
    corr_override = None if albedo_corr_km is None else {"albedo": float(albedo_corr_km) / als.SLIT_HALF_KM}
    mb = joint_spec_from_scene(bin_centers, bands, free=free_eff, corr_length=corr_override, prior_form=prior_form,
                               uniform=False, fields=prior_fields_resolved, surface_fields=surface_resolved,
                               surface_positions=anchor_etas, row_positions=row_positions,
                               prior_anchor_density=None, row_sub_bin_anomaly=None, kinds=kinds_,
                               gamma=gamma, row_bounds=gjr.ROW_BOUNDS, sigmas=sigmas_)
    if instrument_bases:
        # 2026-11-24 (user: "put the dispersion optimization into the retrieval"): per-band instrument rows --
        # dispersion polynomial / ILS width scale / zero-level offset (geocarb_gert.instrument_state)
        from geocarb_gert.instrument_state import make_instrument_rows
        from geocarb_gert.multiband import MultiBandState
        from geocarb_gert.joint_state import StateSpec
        mb = MultiBandState(StateSpec(list(mb.joint.params) + make_instrument_rows(
            [bd.label for bd in bands], list(instrument_bases), instrument_sigmas)), bands)
    perturb_info = None
    if perturb_aerosol_prior is not None:
        perturb_info = _perturb_aerosol_prior(mb.joint, [n for n in ("amplitude_aerosol", "height_aerosol", "height_offset_aerosol")
                                                         if n in free_set], perturb_aerosol_prior)
        for nm, inf in perturb_info.items():
            print(f"perturbed prior of {nm} (seed {perturb_aerosol_prior}): |draw|/sigma rms "
                  f"{np.sqrt(np.mean((inf['draw'] / mb.joint[nm].sigma) ** 2)):.2f}", flush=True)

    # ---- per-band forwards / Jacobians on the views -------------------------------------
    pools = []          # one mutable single-element holder per band (so a hung pool can be replaced)
    forwards, lins = [], []
    try:
        for i, f in enumerate(fpas):
            b, view = B[f], mb.view(i)
            # 2026-12-05: the retrieval's own stray-light model (shape fixed; amplitude a free 'stray_amp' row,
            # or fixed at 1 when that row is not retrieved)
            fixed_r = None if retrieval_stray is None else {"stray": stray_for_band(f, retrieval_stray)}
            forwards.append(build_forward_state(f, b["rows"], anchor_etas, view, b["spectrum"], b["wn_hires"],
                                                b["ils"], pad=retrieval_pad, state_interp=state_interp,
                                                n_workers=anchor_workers, spatial_psf_fwhm_px=psf_fwhm_px,
                                                instrument_ref=instrument_ref[f], fixed_instrument=fixed_r))
            holder = [jac.LinearizePool(anchor_workers, b["spectrum_jac"]) if anchor_workers > 1 else None]
            pools.append(holder)

            def lin(x, f=f, b=b, view=view, holder=holder, fixed_r=fixed_r):
                # 2026-09-21: sweep tile 11 (job 1945175_11) died with a PoolHangError -- one run_L stalled from
                # the START of an iteration for the whole 3600 s guard, with no OOM (real memory ~40 GB of a
                # 160 GB limit) and healthy sibling tasks. Cause unknown; the cheap mitigation is to rebuild that
                # band's pool and repeat the (deterministic, side-effect-free) linearization instead of losing
                # the window's hours of work.
                for attempt in range(3):
                    try:
                        return jac.linearize(f, b["rows"], anchor_etas, view, b["spectrum_jac"], b["wn_hires"],
                                             b["ils"], x, pad=gjr.PAD, state_interp=state_interp,
                                             n_workers=anchor_workers, pool=holder[0],
                                             instrument_ref=instrument_ref[f], fixed_instrument=fixed_r)
                    except jac.PoolHangError as e:
                        if holder[0] is None or attempt == 2:
                            raise
                        print(f"  PoolHangError in FPA{f} linearize (attempt {attempt + 1}/3): rebuilding that "
                              f"band's pool and retrying -- {str(e)[:120]}", flush=True)
                        holder[0].close()
                        holder[0] = jac.LinearizePool(anchor_workers, b["spectrum_jac"])
            lins.append(lin)
        fwd = mb.stack_forward(forwards)
        jac_joint = mb.stack_linearize(lins)
        y = np.concatenate([y_true[f].ravel() for f in fpas])
        Sy_inv = mb.stack_Sy_inv_diag([Sy[f] for f in fpas])
        if hook is not None:       # e.g. the finite-difference Jacobian check: hand over the built problem
            return hook(dict(mb=mb, forward=fwd, linearize=jac_joint, y=y, Sy_inv=Sy_inv, fpas=fpas,
                             B=B, bin_centers=bin_centers, anchor_etas=anchor_etas, G=G,
                             n_data_by_band={f: y_true[f].size for f in fpas}))
        t0 = time.time()
        gn_diag = {}
        progress = {}
        label = "+".join(f"FPA{f}[{rows_by_fpa[f][0]}-{rows_by_fpa[f][1]}]" for f in fpas)
        try:
            x, S_ret, avk = gauss_newton_state(fwd, y, mb.joint, Sy_inv, label=label, verbose=verbose,
                                               jacobian_fn=jac_joint, return_cov=True, return_avk=True,
                                               lm_reuse_lin=lm_fast, lm_gain_ratio=lm_fast, lm_stop_pred_rel=(1e-5 if lm_fast else 0.0),
                                               diag=gn_diag if diagnostics else None, progress=progress)
        except Exception as exc:
            # 2026-11-23: keep the last accepted iterate's full state + residuals so a failed tile is still analysable
            # (main() saves this as <name>_FAILED.pkl and re-raises, so Slurm still marks the task FAILED).
            import traceback
            sizes_ = [y_true[f].size for f in fpas]
            exc.partial_result = dict(
                failed=True, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(),
                fpas=fpas, rows_by_fpa={f: tuple(rows_by_fpa[f]) for f in fpas}, G=G, bin_centers=bin_centers,
                anchor_etas=anchor_etas, free=free, noise_seed=noise_seed, y=y,
                resid_shape_by_band={f: tuple(y_true[f].shape) for f in fpas}, n_data_by_band=dict(zip(fpas, sizes_)),
                last_iteration=progress.get("it"), last_objective=progress.get("objective"),
                joint=(mb.joint.snapshot(progress["x"], resid=progress["resid"]) if "x" in progress else None),
                x=progress.get("x"), resid=progress.get("resid"), gn_diagnostics=(gn_diag if diagnostics else None),
                t_solve=time.time() - t0)
            raise
        if diagnostics:
            from geocarb_gert.joint_state import format_gn_diagnostics
            print(format_gn_diagnostics(gn_diag), flush=True)
        resid = y - fwd(x)
    finally:
        for holder in pools:
            if holder[0] is not None:
                holder[0].close()
    sizes = [y_true[f].size for f in fpas]
    splits = np.cumsum([0] + sizes)
    return dict(fpas=fpas, rows_by_fpa={f: tuple(rows_by_fpa[f]) for f in fpas}, G=G, bin_centers=bin_centers,
                gn_diagnostics=(gn_diag if diagnostics else None),
                anchor_etas=anchor_etas, anchor_mode=anchor_mode, free=free, solver=solver, aerosol=aerosol, noise_seed=noise_seed, noise_check=noise_check,
                joint=mb.joint.snapshot(x, resid=resid, resid_rms=float(np.sqrt(np.mean(resid ** 2))),
                                        cov=S_ret, avk=avk, dof=float(np.trace(avk))),
                x=x, resid=resid, resid_rms=float(np.sqrt(np.mean(resid ** 2))),
                resid_rms_by_band={f: float(np.sqrt(np.mean(resid[splits[i]:splits[i + 1]] ** 2)))
                                   for i, f in enumerate(fpas)},
                n_data_by_band=dict(zip(fpas, sizes)), n_free=int(np.asarray(x).size),
                resid_shape_by_band={f: tuple(y_true[f].shape) for f in fpas}, y=y,
                instrument_bases=list(instrument_bases), truth_instrument=truth_instrument, instrument_ref=instrument_ref,
                t_solve=time.time() - t0, eta_convention="slit_image_long_wl")


def load_truth_stray(path, ref_nm=764.0, filter_extra_px=0.0, fit=True):
    """Reference stray-light kernel for the TRUTH (2026-12-05): the parameter file (gitignored when it is
    derived from controlled data), its tail refitted to the file's `ilsf_points` as in
    stray_light_heliostat_check.py."""
    import yaml
    from geocarb_gert import stray_light as sl
    raw = yaml.safe_load(open(path))
    pts = raw.pop("ilsf_points", None)
    p = sl.StrayLightParams(**{k: (tuple(v) if k == "ghost_amps" else v) for k, v in raw.items()})
    if fit and pts:
        from stray_light_heliostat_check import fit_tail
        p, _ = fit_tail(pts, p)
    return dict(params=p, ref_nm=float(ref_nm), filter_extra_px=float(filter_extra_px), path=str(path))


def stray_for_band(f, ts):
    """`gd_render` stray dict for band `f`: the reference kernel carried to the band's centre wavelength
    with the band's nominal core width, and the band's centre-row dispersion."""
    from geocarb_gert import gd_polynomials as gdp
    from geocarb_gert import stray_light as sl
    lam, _ = gdp.xy_to_wavelength_slit(f, np.arange(1024.0), np.full(1024, 511.5))
    lam_nm = np.asarray(lam) * 1e3
    dl = float(np.median(np.abs(np.diff(lam_nm))))
    lam_c = float(lam_nm.mean())
    R = GEOCARB_BANDS[f][4]
    p = sl.band_params(ts["params"], ts["ref_nm"], lam_c, (lam_c / R) / dl)
    dnu = float(np.median(np.abs(np.diff(1.0e7 / lam_nm))))
    return dict(params=p, dnu_per_px=dnu, filter_extra_px=ts["filter_extra_px"] * lam_c / ts["ref_nm"])


def _short_hash(text: str) -> str:
    import hashlib
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fpas", required=True, help="comma list, e.g. 2 or 0,2 (first = reference band)")
    ap.add_argument("--rows", default=None, help="explicit rows per band, e.g. 2:25-37 or 0:100-120,2:98-118")
    ap.add_argument("--tile", type=int, default=None, help="index into build_window_tiles_multiband(fpas, ..., overlap=2)")
    ap.add_argument("--free", required=True)
    ap.add_argument("--anchor-mode", default="cover", choices=["nominal", "cover"])
    ap.add_argument("--anchor-density", type=int, default=4)
    ap.add_argument("--anchor-workers", type=int, default=1)
    ap.add_argument("--solver", default=None, choices=["single_scatter", "xrtm"],
                    help="default (omit): 'xrtm' if --aerosol, else 'single_scatter' (2026-09-23, user: "
                         "'when aerosol is not included, the RT model should default to single_scatter' -- "
                         "confirmed equivalent there, see gd_joint_block_retrieve.py's own --solver help).")
    ap.add_argument("--g-ratio", type=float, default=None, help="bins per row ratio (default: config; the production sweeps use 1)")
    ap.add_argument("--prior-form", default=None, choices=["exponential", "tikhonov", "diagonal"],
                    help="default: config (exponential). 'diagonal' (2026-11-20) drops ALL spatial "
                         "correlation/smoothness coupling between bins -- Sa_inv = I/sigma**2 exactly, "
                         "the no-correlation companion to a normal joint-block sweep")
    ap.add_argument("--state-interp", default=None, choices=["linear", "nearest"],
                    help="default: config (linear). 'linear' (default) blends a bin's value into every "
                         "anchor between it and its neighbor, which couples neighboring bins in the DATA "
                         "term (J^T Sy_inv J) regardless of --prior-form. 'nearest' (2026-11-20, paired "
                         "with --prior-form diagonal) assigns each anchor its single closest bin's value "
                         "only -- together these make the tile's normal equations block-diagonal across "
                         "bins, the closest a wide-tile joint-block solve can get to reproducing the "
                         "per-row (G=1) sweep bin-for-bin (still not exact at tile edges, or where the "
                         "no-keystone row-widening was computed over the whole tile rather than per row)")
    ap.add_argument("--prior-fields", default="structural", choices=sorted(als.PRIOR_FIELD_SETS),
                    help="named prior set (als.PRIOR_FIELD_SETS); 'realistic' = ACOS-like climatological gases + "
                         "reanalysis-like T/p/h2o/aerosol, never exactly the truth (2026-09-21)")
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--aerosol-type", default=None,
                    help="aerosol type, per-band optical properties sourced from O'Dell et al. (2018) ACOS Fig. 3 "
                         "(geocarb_gert/aerosol_mie.py; AOD defined at O2-A): smoke | dust | sulfate | sea_salt | cloud_water. "
                         "Required with --aerosol (no default, and no legacy fallback scheme any more -- 2026-09-28, the "
                         "earlier two-slot registry_<type> scheme was removed entirely). Truth and retrieval use the same "
                         "set. Sets GEOCARB_AEROSOL_TYPE so workers inherit it.")
    ap.add_argument("--cloud-tau", type=float, default=None,
                    help="put a liquid cloud in the TRUTH (retrieval unaware): plateau optical depth at O2-A; 0 = the clear-sky "
                         "control (same XRTM truth, no cloud). Needs --cloud-p-hpa. geocarb_gert/cloud_scene.py")
    ap.add_argument("--cloud-p-hpa", type=float, default=None, help="cloud layer centre pressure [hPa]")
    ap.add_argument("--cloud-x0-km", type=float, default=700.0)
    ap.add_argument("--cloud-plateau-km", type=float, default=30.0)
    ap.add_argument("--cloud-edge-km", type=float, default=150.0, help="taper width: optical depth fades to 0 over this distance")
    ap.add_argument("--diagnostics", action="store_true",
                    help="record every Gauss-Newton iteration and trial step (damping, gain ratio, wall time, per-row step sizes), "
                         "print the table at the end and save it as result['gn_diagnostics']")
    ap.add_argument("--lm-fast", action=argparse.BooleanOptionalAction, default=True,
                    help="Gauss-Newton speedups (joint_state.gauss_newton_state lm_reuse_lin + lm_gain_ratio + lm_stop_pred_rel): "
                         "Nielsen gain-ratio damping, reuse of each accepted trial's linearization, stop when the predicted gain is "
                         "below 1e-5 of J. DEFAULT ON since 2026-09-26 (the old damping left the aerosol solves unconverged); "
                         "--no-lm-fast restores the earlier scheme. Results carry the _lmfast filename tag when on.")
    ap.add_argument("--amplitude-param", choices=("linear", "log"), default="linear",
                    help="aerosol amplitude state parameterization: linear (value = prior scale) or log (ln-amplitude, sigma 0.7)")
    ap.add_argument("--height-param", choices=("absolute", "surface_relative"), default="absolute",
                    help="aerosol layer height state: absolute [Pa] or offset below the surface (p_surface*100 - height)")
    ap.add_argument("--perturb-aerosol-prior", type=int, default=None, metavar="SEED",
                    help="draw the free aerosol rows' prior means from N(prior, Sa) with this seed (start point moves too)")
    ap.add_argument("--albedo-grid", choices=("anchors", "bins"), default="anchors",
                    help="positions of the retrieved albedo rows: the anchor grid (default) or the gas bin_centers "
                         "(2026-11-21 diagnostic; truth albedo stays on the anchors)")
    ap.add_argument("--albedo-corr-km", type=float, default=None,
                    help="albedo prior correlation length [km] (default: input/retrieval_defaults.yml, ~30 km). "
                         "Real albedo decorrelates over ~1 km; results get an _albcorr<km> filename tag")
    ap.add_argument("--psf-fwhm-px", type=float, default=1.5,
                    help="along-slit spatial PSF FWHM [rows], used in BOTH truth and retrieval (default 1.5 = nominal)")
    ap.add_argument("--check-aerosol", action="store_true",
                    help="print the per-band aerosol optical properties that this command line selects, then exit "
                         "(no inputs are loaded)")
    ap.add_argument("--noise-seed", type=int, default=None,
                    help="add signal-dependent shot noise (the band's geocarb_noise_model) to the observed spectrum; "
                         "default off. Realization keyed on (seed, fpa, rows) -- identical in the single-band driver.")
    ap.add_argument("--aerosol", action="store_true",
                    help="truth scene and retrieval include the Gaussian aerosol layer (rows in --free are retrieved, "
                         "the rest frozen at truth); default off = no aerosol")
    ap.add_argument("--geometry-config", default=None,
                    help="JSON from gd_export_geometry_config.py, OR hand-authored with the same schema -- "
                         "{\"tiles\": [{\"tile\": i, \"eta_lo\":..., \"eta_hi\":..., \"bin_centers\": [...], "
                         "\"rows_by_fpa\": {\"0\": [lo,hi], ...}}]} -- gives this tile's bin_centers, and (if "
                         "--rows/--tile alone weren't enough) its row ranges too: 'rows_by_fpa' if present, else "
                         "derived per band from eta_lo/eta_hi via multiband_geometry.eta_to_row (2026-09-23, user: "
                         "\"the ability to specify values explicitly instead of just pointing to a reference pkl "
                         "file\" -- a config entry with only eta_lo/eta_hi/bin_centers, no rows_by_fpa, works too; "
                         "an optional per-tile 'overlap' integer then symmetrically pads that derived range at BOTH "
                         "edges -- adjacent tiles' resulting coverage is NOT checked for overlap with each other). "
                         "Use with --tile to pick the entry (by its 'tile' field, not necessarily this run's own "
                         "tile numbering); --rows still overrides rows if given alongside.")
    ap.add_argument("--no-keystone", action="store_true",
                    help="keystone-free instrument, truth AND retrieval: every column of a detector row images the slit "
                         "position of that row's long-wavelength reference column (sets $GEOCARB_NO_KEYSTONE; smile/"
                         "wavelength map unchanged; eta<->row mapping unchanged). Requires --geometry-config or --rows so "
                         "the tiles/bins match a keystone run (the automatic tiling is keystone-driven and would "
                         "collapse to minimum-width windows). Results carry the _nokeystone filename tag.")
    ap.add_argument("--dispersion-order", type=int, default=-1,
                    help="retrieve a per-band dispersion polynomial of this order (0 = rigid shift, 1 = + stretch, "
                         "2 = + quadratic; cm-1, in the normalised detector column); -1 (default) = none. Tag _disp<K>")
    ap.add_argument("--ils-scale", action="store_true", help="retrieve a per-band Gaussian ILS width multiplier. Tag _ilsw")
    ap.add_argument("--zero-offset", action="store_true",
                    help="retrieve a per-band zero-level offset (fraction of the band's median signal). Tag _zlo")
    ap.add_argument("--disp-sigma", type=float, default=None, help="prior sigma per dispersion coefficient [cm-1] (default 0.2)")
    ap.add_argument("--ils-scale-sigma", type=float, default=None, help="prior sigma of the ILS width multiplier (default 0.05)")
    ap.add_argument("--zlo-sigma", type=float, default=None, help="prior sigma of the zero offset [fraction] (default 0.01)")
    ap.add_argument("--truth-instrument", default=None,
                    help="perturb the TRUTH instrument (same for every band), e.g. 'disp_a0=0.05,ils_scale=1.03,zlo=0.002' "
                         "-- a calibration error for the instrument rows to recover. Tag _tinst-<hash>")
    ap.add_argument("--truth-stray", default=None,
                    help="stray-light parameter file (geocarb_gert.stray_light) for the TRUTH only: echelle ghosts + "
                         "tail added to the nominal ILS, carried to every band by echelle scaling. Tag _tstray-<hash>")
    ap.add_argument("--truth-stray-ref-nm", type=float, default=764.0, help="wavelength the parameter file describes")
    ap.add_argument("--truth-stray-filter-px", type=float, default=0.0,
                    help="order-sorting filter passband beyond each chip edge [reference-band px; scaled with the "
                         "kernel]; light there continues each side at the mean of the outermost 2%% of the band")
    ap.add_argument("--retrieval-stray", default=None,
                    help="stray-light parameter file for the RETRIEVAL's forward model (shape fixed, carried to every "
                         "band like --truth-stray). Its amplitude is 1 unless --stray-amp retrieves it. Tag _rstray-<hash>")
    ap.add_argument("--retrieval-stray-filter-px", type=float, default=None,
                    help="filter passband the retrieval's stray model assumes [reference-band px] (default: as the truth)")
    ap.add_argument("--stray-amp", action="store_true",
                    help="retrieve a per-band amplitude of the retrieval's stray-light kernel (needs --retrieval-stray). Tag _stramp")
    ap.add_argument("--stray-amp-sigma", type=float, default=None, help="prior sigma of the stray amplitude (default 1; prior 1)")
    ap.add_argument("--out", default=None, help="output pickle (default under results/realistic_prior/multiband/)")
    a = ap.parse_args()
    if a.no_keystone:
        from geocarb_gert.gd_polynomials import NO_KEYSTONE_ENV, no_keystone
        from geocarb_gert.multiband_geometry import band_tables
        if band_tables.cache_info().currsize:
            ap.error("--no-keystone: the GD mapping was already evaluated before the flag was applied")
        os.environ[NO_KEYSTONE_ENV] = "1"
        assert no_keystone()
        if not (a.geometry_config or a.rows):
            ap.error("--no-keystone requires --geometry-config (or --rows) so tiles and bins match the keystone run; "
                     "export one with scripts/gd_export_geometry_config.py from that run's results")
        print("NO KEYSTONE: keystone-free GD mapping in truth and retrieval", flush=True)
    if a.psf_fwhm_px != 1.5:
        # the analytic Jacobian has no PSF argument; it reads this (see gd_render.default_spatial_psf_fwhm)
        from geocarb_gert.gd_render import SPATIAL_PSF_ENV
        os.environ[SPATIAL_PSF_ENV] = repr(float(a.psf_fwhm_px))
        print(f"along-slit PSF FWHM {a.psf_fwhm_px:g} rows in truth, forward model and Jacobian", flush=True)
    fpas = [int(t) for t in a.fpas.split(",")]
    geom_bin_centers = None
    geom_rows = None
    if a.geometry_config:
        import json
        geom = json.load(open(a.geometry_config))
        if a.tile is None:
            ap.error("--geometry-config requires --tile (to pick which entry to use)")
        entry = next((t for t in geom["tiles"] if t["tile"] == a.tile), None)
        if entry is None:
            ap.error(f"--geometry-config has no entry for tile {a.tile}")
        geom_bin_centers = entry["bin_centers"]
        rbf = entry.get("rows_by_fpa")
        if rbf is not None:
            geom_rows = {f: tuple(rbf[str(f)]) for f in fpas}
        else:
            # 2026-09-23 (user: "let's add the 'overlap' field to symmetrically pad the rows"):
            # an optional per-tile integer, added/subtracted at BOTH edges of the eta-derived row
            # range -- unlike build_window_tiles_multiband's own overlap (interior boundaries
            # only, never the outermost edge of the whole tile set), since a single hand-authored
            # entry has no neighbor context to know which edges are "interior." If adjacent
            # tiles' padded ranges end up covering the same rows, nothing here detects or
            # prevents it -- see this flag's own --geometry-config help for what that means.
            ov = int(entry.get("overlap", 0))
            geom_rows = {f: (max(0, int(eta_to_row(f, entry["eta_lo"])) - ov),
                             min(gjr.ROW_MAX_IDX, int(eta_to_row(f, entry["eta_hi"])) + ov)) for f in fpas}
            print(f"geometry-config: tile {a.tile} has no rows_by_fpa -- derived from eta bounds via eta_to_row"
                 + (f", padded by {ov} rows at both edges" if ov else ""))
        print(f"geometry-config: tile {a.tile} from {a.geometry_config} "
             f"({len(geom_bin_centers)} bins, eta [{entry['eta_lo']:.4f},{entry['eta_hi']:.4f}], rows {geom_rows})")
    if a.rows:
        rows = {int(k): tuple(int(v) for v in r.split("-")) for k, r in (t.split(":") for t in a.rows.split(","))}
        rows = {f: rows[f] for f in fpas}
    elif geom_rows is not None:
        rows = geom_rows
    elif a.tile is not None:
        tiles = build_window_tiles_multiband(fpas, gjr.MIN_WINDOW, 1.0, a.overlap)
        rows = dict(tiles[a.tile].rows)
        print(f"tile {a.tile}/{len(tiles)}: eta [{tiles[a.tile].eta_lo:.4f},{tiles[a.tile].eta_hi:.4f}] rows {rows}")
    else:
        ap.error("give --rows or --tile")
    if a.solver is None:
        a.solver = "xrtm" if a.aerosol else "single_scatter"
        print(f"--solver not given: defaulting to '{a.solver}' ({'aerosol' if a.aerosol else 'no aerosol'})")
    from geocarb_gert.aerosol_defaults import (band_props_for_wavelength, resolve_aerosol_type,
                                              validate_aerosol_type)
    if a.aerosol and not a.aerosol_type:
        ap.error("--aerosol requires --aerosol-type (2026-09-25: no silent default; 2026-09-28: the legacy "
                 "registry_<type> two-slot scheme was removed entirely -- every type is now genuinely per-band, "
                 "sourced from O'Dell et al. 2018's ACOS optics, see aerosol_mie.py). Choose smoke | dust | "
                 "sulfate | sea_salt | cloud_water.")
    if a.aerosol_type:
        validate_aerosol_type(a.aerosol_type)
        if not a.aerosol:
            ap.error("--aerosol-type has no effect without --aerosol")
        os.environ["GEOCARB_AEROSOL_TYPE"] = a.aerosol_type
    if a.aerosol:
        # what the forward model will actually use per band: (ssa, g, tau relative to the O2-A reference band)
        from geocarb_gert.aerosol_defaults import amplitude_reference_um
        print(f"aerosol type: {resolve_aerosol_type()} (amplitude_aerosol / scene AOD defined at {amplitude_reference_um():.3f} um)", flush=True)
        for f in fpas:
            wn_lo, wn_hi = GEOCARB_BANDS[f][1], GEOCARB_BANDS[f][2]
            wl = 1e4 / (0.5 * (wn_lo + wn_hi))
            ssa, g, ts = band_props_for_wavelength(None, wl)
            print(f"  FPA{f} ({wl:.3f} um): ssa={ssa:.3f} g={g:.3f} tau/tau(ref)={ts:.3f}", flush=True)
    if a.check_aerosol:
        return
    cloud = None
    if a.cloud_tau is not None:
        if a.cloud_p_hpa is None or a.aerosol:
            ap.error("--cloud-tau needs --cloud-p-hpa and cannot be combined with --aerosol")
        from geocarb_gert.cloud_scene import Cloud
        cloud = Cloud(tau0=a.cloud_tau, p_centre_hpa=a.cloud_p_hpa, x0_km=a.cloud_x0_km, plateau_km=a.cloud_plateau_km,
                      edge_km=a.cloud_edge_km)
    name = f"mb_fpa{'-'.join(map(str, fpas))}_" + "_".join(f"r{f}-{rows[f][0]}-{rows[f][1]}" for f in fpas) \
        + f"_free-{'-'.join(t.split('_')[0] for t in a.free.split(','))}_{a.anchor_mode}_g{a.g_ratio if a.g_ratio is not None else 'cfg'}_etaslit" \
        + ("" if a.prior_fields == "structural" else f"_prior-{a.prior_fields}") + ("_aero" if a.aerosol else "") \
        + (f"_geomcfg-{geomcfg_tag(a.geometry_config)}" if a.geometry_config else "") + (f"_{a.aerosol_type}" if (a.aerosol and a.aerosol_type) else "") + (f"_noise{a.noise_seed}" if a.noise_seed is not None else "") + ("_hrel" if a.height_param != "absolute" else "") + ("_alog" if a.amplitude_param == "log" else "") + (f"_pert{a.perturb_aerosol_prior}" if a.perturb_aerosol_prior is not None else "") + (f"_cloud-tau{a.cloud_tau:g}-p{a.cloud_p_hpa:g}" if a.cloud_tau is not None else "") + ("_nokeystone" if a.no_keystone else "") + ("_lmfast" if a.lm_fast else "") + (f"_priorform-{a.prior_form}" if a.prior_form else "") + (f"_interp-{a.state_interp}" if a.state_interp else "") \
        + ("_albbins" if a.albedo_grid == "bins" else "") + (f"_psf{a.psf_fwhm_px:g}" if a.psf_fwhm_px != 1.5 else "") \
        + (f"_albcorr{a.albedo_corr_km:g}" if a.albedo_corr_km is not None else "") \
        + (f"_disp{a.dispersion_order}" if a.dispersion_order >= 0 else "") + ("_ilsw" if a.ils_scale else "") \
        + ("_zlo" if a.zero_offset else "") + (f"_tinst-{_short_hash(a.truth_instrument)}" if a.truth_instrument else "") \
        + (f"_tstray-{_short_hash(f'{a.truth_stray}|{a.truth_stray_ref_nm}|{a.truth_stray_filter_px}')}" if a.truth_stray else "") \
        + (f"_rstray-{_short_hash(f'{a.retrieval_stray}|{a.truth_stray_ref_nm}|{a.retrieval_stray_filter_px}')}" if a.retrieval_stray else "") \
        + ("_stramp" if a.stray_amp else "")
    def add_run_metadata(res):
        from geocarb_gert.aerosol_defaults import resolve_aerosol_type
        res["aerosol_type"] = resolve_aerosol_type() if a.aerosol else None
        res["truth_cloud"] = None if cloud is None else dict(vars(cloud))
        res["lm_fast"] = bool(a.lm_fast)
        res["no_keystone"] = bool(a.no_keystone)
        res["albedo_grid"] = a.albedo_grid
        res["psf_fwhm_px"] = float(a.psf_fwhm_px)
        res["albedo_corr_km"] = a.albedo_corr_km
        res["instrument_cli"] = dict(dispersion_order=a.dispersion_order, ils_scale=a.ils_scale, zero_offset=a.zero_offset,
                                     disp_sigma=a.disp_sigma, ils_scale_sigma=a.ils_scale_sigma, zlo_sigma=a.zlo_sigma,
                                     truth_instrument=a.truth_instrument, truth_stray=a.truth_stray,
                                     truth_stray_ref_nm=a.truth_stray_ref_nm, truth_stray_filter_px=a.truth_stray_filter_px,
                                     retrieval_stray=a.retrieval_stray, retrieval_stray_filter_px=a.retrieval_stray_filter_px,
                                     stray_amp=a.stray_amp, stray_amp_sigma=a.stray_amp_sigma)
        res["geometry_config"] = str(a.geometry_config) if a.geometry_config else None
        res["geometry_tile"] = a.tile if a.geometry_config else None
        res["prior_form"] = a.prior_form or gjr._defaults.prior_form
        res["state_interp"] = a.state_interp or gjr._defaults.state_interp
        res["height_param"], res["amplitude_param"], res["perturb_aerosol_prior"] = a.height_param, a.amplitude_param, a.perturb_aerosol_prior
    if a.stray_amp and not a.retrieval_stray:
        sys.exit("--stray-amp needs --retrieval-stray (the kernel whose amplitude is retrieved)")
    inst_bases = instrument_bases(a.dispersion_order, a.ils_scale, a.zero_offset, stray_amp=a.stray_amp)
    inst_sigmas = {k: v for k, v in (("disp", a.disp_sigma), ("ils_scale", a.ils_scale_sigma), ("zlo", a.zlo_sigma), ("stray_amp", a.stray_amp_sigma))
                   if v is not None}
    out = Path(a.out) if a.out else REPO / "results/realistic_prior/multiband" / f"{name}.pkl"
    if len(out.name) + len("_FAILED") > 255:
        sys.exit(f"output filename is {len(out.name)} chars (> 255 filesystem limit): {out.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = solve_window_multiband(rows, a.free.split(","), noise_seed=a.noise_seed, truth_cloud=cloud, lm_fast=a.lm_fast, diagnostics=a.diagnostics, g_ratio=a.g_ratio, anchor_density=a.anchor_density,
                                     anchor_mode=a.anchor_mode, solver=a.solver, anchor_workers=a.anchor_workers, prior_fields=a.prior_fields,
                                     aerosol=a.aerosol, bin_centers_override=geom_bin_centers, prior_form=a.prior_form, state_interp=a.state_interp,
                                     height_param=a.height_param, amplitude_param=a.amplitude_param,
                                     perturb_aerosol_prior=a.perturb_aerosol_prior, albedo_grid=a.albedo_grid,
                                     psf_fwhm_px=a.psf_fwhm_px, albedo_corr_km=a.albedo_corr_km,
                                     instrument_bases=inst_bases, instrument_sigmas=inst_sigmas,
                                     truth_instrument=parse_instrument_override(a.truth_instrument),
                                     truth_stray=(load_truth_stray(a.truth_stray, a.truth_stray_ref_nm, a.truth_stray_filter_px)
                                                  if a.truth_stray else None),
                                     retrieval_stray=(load_truth_stray(
                                         a.retrieval_stray, a.truth_stray_ref_nm,
                                         a.truth_stray_filter_px if a.retrieval_stray_filter_px is None else a.retrieval_stray_filter_px)
                                                      if a.retrieval_stray else None))
    except Exception as exc:
        part = getattr(exc, "partial_result", None)
        if part is not None:
            add_run_metadata(part)
            fail_out = out.with_name(out.stem + "_FAILED.pkl")
            with open(fail_out, "wb") as fh:
                pickle.dump(part, fh)
            print(f"solve FAILED ({part['error'][:200]}); last iterate {part['last_iteration']} state + residuals "
                  f"saved to {fail_out}", flush=True)
        raise
    add_run_metadata(res)
    with open(out, "wb") as fh:
        pickle.dump(res, fh)
    print(f"resid_rms {res['resid_rms']:.3e} (by band {res['resid_rms_by_band']}), n_free {res['n_free']}, "
          f"solve {res['t_solve']:.0f}s\nsaved {out}")


if __name__ == "__main__":
    main()
