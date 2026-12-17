#!/usr/bin/env python
"""1D (single-sounding) GERT retrievals for the GeoCarb cloud-study precision estimate: theoretical instrument,
no slit, no keystone, no spatial PSF. Each sounding is one column atmosphere seen in the four GeoCarb bands.

Truth for each sounding is taken from results/clouds/geocarb_scene/scene_<date>.nc at a randomly drawn land, daylight
(SZA < 75 deg) cell and hourly scan:
  geometry   SZA, VZA from the scene file; RAA from the solar azimuth and the GEO satellite azimuth (sat_lon attr)
  surface    Lambertian albedo per band: O2A <- MODIS b2 (0.86 um), WCO2 <- b6 (1.64), SCO2 / CH4CO <- b7 (2.13);
             zero spectral slope
  pressure   MERRA-2 surface pressure (ps_m2), pure-sigma GERT levels, US-standard temperature
  gases      GEOS carbon XCO2 / XCH4 and scaled GEOS FP XCO as uniform (well-mixed) profiles; H2O exponential
             profile rescaled so its column average equals the MERRA-2 XH2O
  aerosol    one Gaussian layer holding the MERRA-2 species mix (dust, sea_salt, smoke = BC+OC, sulfate), with
             ACOS band optics (geocarb_gert.aerosol_mie) mixed by optical depth; Henyey-Greenstein phase function
             at the scattering angle for the single-scatter term (runs before 2026-12-14 had none: --no-aerosol-scatter); 550 nm AOD moved to the O2A band
             with the MERRA-2 Angstrom exponent; centroid p_surf - 150 hPa, width 50 hPa

Noise: GeoCarb per-band LinearShotNoise (input/geocarb_instrument.yml, 6 x 6 km, 10 s reference),
sigma(I) scaled by sqrt(36 km^2 x 10 s / (A x t)), i.e. SNR proportional to sqrt(area x time).

Each (sounding, footprint size, integration time) gets its own Gaussian noise draw and its own full nonlinear
optimal-estimation retrieval (GERTRetrieval, Levenberg-Marquardt-free Gauss-Newton as GERT does it, analytic
Jacobians). Reported errors are the retrieval's own posterior covariance at convergence plus the actual
retrieved-minus-truth difference; nothing is linearised around the prior.

Prior / first guess (same for every size and time): gases at the day's domain medians, H2O at the truth profile
shape x 1, surface pressure = truth (MERRA-2 is the met prior), T offset 0, albedo from the truth with a +/-20 %
perturbation, aerosol tau 0.05, centroid p_surf - 200 hPa.
State: co2, ch4, co, h2o scale factors, T_offset, p_scale, albedo + slope per band, aerosol tau + centroid.

Output results/clouds/geocarb_1d/ret_<date>_<chunk>.nc with per-retrieval truth, prior, retrieved state, posterior
sigma for every element, XCO2/XCH4/XCO posterior sigma and error, chi2, DOF, iterations, convergence, and the
spectral residual (y_obs - y_ret), noise-free truth radiance and noise sigma per channel (float32), and per-band
SNR: median over channels and continuum (98th percentile of radiance / sigma).

--state profile replaces the CO2 / CH4 / CO scale factors with per-level VMRs on the 20 GERT levels (H2O stays a
scale factor; aerosol tau and centroid height are retrieved in both modes). Per-level prior sigma is a fixed fraction
of the prior VMR (CO2 2 %, CH4 3 %, CO 30 %) with exponential vertical correlation exp(-|d sigma| / 0.25), sigma =
p / p_surf. Truth profiles are uniform, as are the priors, so the reported errors are noise-driven (no smoothing
error). XGas = h . vmr with the exact pressure-weighting vector h of the prior atmosphere; posterior sigma =
sqrt(h' S_ret h); the column averaging kernel (h' A) / h and per-gas DOF are saved.

--prior ginput (either state) replaces the uniform truth and day-median prior with realistic profiles:
  prior mean = TCCON GGG2020 prior (ginput) at the sounding, on the GERT levels (results/clouds/ginput/ginput_on_gert.nc,
               scripts/clouds/ginput_priors.py + ginput_vs_truth.py)
  truth      = prior + one centred delta = GEOS-Carb - ginput from the pool of random domain land points
               (results/clouds/geoscarb_prof/profile_prior.nc, scripts/clouds/build_profile_prior.py), clipped at 5 % of
               the prior VMR; the pool row is drawn with its own seed, so soundings and noise draws are unchanged
  profile Sa = --sa acos (default): ACOS / OCO-2 L2FP CO2 covariance unchanged (input/priors/acos_co2_covariance.nc;
               O'Dell et al. 2012, GeoCarb McGarragh et al. 2024; XCO2 prior sigma 12 ppm) and, for CH4 and CO, the
               ACOS correlation matrix with the ACOS fractional sigma shape scaled to a 50 % column sigma (GeoCarb's
               CH4/CO scale-factor sigma 0.5); no cross-gas terms.
               --sa pool: cov(delta) for the CO2 / CH4 / CO levels (joint 60 x 60, cross-gas terms included)
  scale sigma = column sigma implied by that Sa, sqrt(h' Sa h) / X_prior, so both states have the same column prior.
  The truth draw (GEOS-Carb - ginput pool) is the same for either --sa.

  python scripts/clouds/geocarb_1d_retrieval.py --date 2026-08-12 --n 4 --sizes 3x4,1x1 --tint 10
  python scripts/clouds/geocarb_1d_retrieval.py --date 2026-08-12 --state profile --out results/clouds/geocarb_1d_profile
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.environ.get("GERT_ROOT", "/scratch/scrowel3_lab/gert"))
from geocarb_gert import gert_root  # noqa: E402

GERT_ROOT = gert_root()
import gert  # noqa: E402
from gert.forward_model import ForwardModel  # noqa: E402
from gert.geometry import Geometry  # noqa: E402
from gert.atmosphere import AtmosphericProfile  # noqa: E402
from gert.retrieval import GERTRetrieval, StateElement, StateVector  # noqa: E402
from gert.rt_solver import SingleScatterSolver, VectorDOSolver  # noqa: E402

from geocarb_gert.instrument import build_geocarb_instrument  # noqa: E402
from geocarb_gert.radiometry import geocarb_noise_model_multi  # noqa: E402
from geocarb_gert.instrument import GEOCARB_BANDS  # noqa: E402
from gert.instrument import LinearShotNoise  # noqa: E402
from geocarb_gert.scene import reference_atmosphere  # noqa: E402
from geocarb_gert import aerosol_mie  # noqa: E402

LOG_TAU_PRIOR, LOG_TAU_SIG = np.log(0.05), 2.0   # --log-tau: ln(AOD) prior 0.05, x/÷ e^2 (1 sigma 0.007-0.37)


def log_tau_element():
    return StateElement("log_tau_aerosol", float(LOG_TAU_PRIOR), LOG_TAU_SIG, 1e-3, "log_tau_aerosol")


def last_dn(r):
    """Rodgers step statistic d_n = sqrt(dx^T S_hat^-1 dx / n) of the last Gauss-Newton step (NaN if none)."""
    d = [g["d_n"] for g in (getattr(r, "diagnostics", None) or []) if "d_n" in g]
    return float(d[-1]) if d else np.nan


def set_solver_opts(ret, ctx):
    """Opt-in GERT solver switches (attributes, so older GERT checkouts ignore them unless asked)."""
    if ctx.get("lm"):
        ret.lm = True
        ret.lm_gamma0 = ctx.get("lm_gamma0", 10.0)
    if ctx.get("fd_central"):
        ret.fd_central = True
    if ctx.get("max_step"):
        ret.max_step_sigma_a = ctx["max_step"]


def oe_kwargs(ctx):
    """Convergence settings passed to GERTRetrieval (GERT defaults unless --conv dx_norm)."""
    kw = dict(max_iter=ctx["max_iter"])
    if ctx.get("conv", "chisq") == "dx_norm":
        kw.update(convergence_criterion="dx_norm", dx_tol=ctx["dx_tol"])
    return kw


SIZES = {"3x4": 46.9, "2x2": 15.6, "1x2": 7.8, "1x1": 3.9}   # km^2, as geocarb_precision.py
REF_AT = 36.0 * 10.0                                         # km^2 s of the noise calibration
BAND_ALB = ["alb_bsa_b2", "alb_bsa_b6", "alb_bsa_b7", "alb_bsa_b7"]
M2_TYPES = {"dust": ["aod_dust"], "sea_salt": ["aod_seasalt"], "smoke": ["aod_bc", "aod_oc"],
            "sulfate": ["aod_sulfate"]}
OUT = os.path.join(REPO, "results", "clouds", "geocarb_1d")
# --state profile: per-level fractional prior sigma and vertical correlation length (in sigma = p / p_surf)
PROFILE_FRAC = {"co2": 0.02, "ch4": 0.03, "co": 0.30}
PROFILE_CORR_SIGMA = 0.25
# --sa acos: ACOS / OCO-2 L2FP CO2 prior covariance (O'Dell et al. 2012; GeoCarb, McGarragh et al. 2024), 12 ppm XCO2
ACOS_CO2_COV = os.path.join(REPO, "input", "priors", "acos_co2_covariance.nc")
ACOS_COLUMN_FRAC = {"ch4": 0.5, "co": 0.5}          # GeoCarb CH4 / CO scale-factor prior sigma, as a column fraction


def acos_sa_gas(atm_p, S_co2):
    """Joint 60 x 60 CO2 / CH4 / CO profile covariance in ACOS style (no cross-gas terms).
    CO2: the ACOS matrix unchanged. CH4, CO: ACOS correlation matrix, per-level sigma = k * f_l * x_gas,l with
    f_l = sigma_ACOS,l / x_CO2,l (the ACOS fractional shape: ~0.3 % at the top, ~11 % at the surface) and k set so the
    column sigma is ACOS_COLUMN_FRAC of the prior column (sqrt(h' S h) = 0.5 X_prior)."""
    n = atm_p.n_levels
    s_co2 = np.sqrt(np.diag(S_co2))
    C = S_co2 / np.outer(s_co2, s_co2)
    f = s_co2 / np.asarray(atm_p.gases["co2"], float)
    Sa = np.zeros((3 * n, 3 * n))
    Sa[:n, :n] = S_co2
    for g, gas in ((1, "ch4"), (2, "co")):
        x = np.asarray(atm_p.gases[gas], float)
        base = f * x
        h = xgas_weights(atm_p, gas)
        k = ACOS_COLUMN_FRAC[gas] * atm_p.column_xgas(gas) / np.sqrt(h @ (np.outer(base, base) * C) @ h)
        Sa[g * n:(g + 1) * n, g * n:(g + 1) * n] = np.outer(k * base, k * base) * C
    return Sa
XGAS = (("co2", 1e6, "xco2"), ("ch4", 1e9, "xch4"), ("co", 1e9, "xco"))


def xgas_weights(atm, gas):
    """Level weights h with column_xgas(gas) = h . vmr_levels (exact: column_xgas is linear in the level VMRs)."""
    h = np.zeros(atm.n_levels)
    for i in range(atm.n_levels):
        g = dict(atm.gases)
        e = np.zeros(atm.n_levels)
        e[i] = 1.0
        g[gas] = e
        h[i] = AtmosphericProfile(p_levels=atm.p_levels, T_levels=atm.T_levels, q_levels=atm.q_levels,
                                  gases=g).column_xgas(gas)
    return h


def profile_state(atm_p, alb_p, ps, Sa_gas=None, log_tau=False, height_fd=10000.0):
    """CO2 / CH4 / CO per-level VMRs + h2o scale + the same met / surface / aerosol elements as the scale state.
    Returns (StateVector, Sa) with exponential vertical correlation exp(-|d sigma| / PROFILE_CORR_SIGMA) per gas."""
    els = []
    for g, (gas, frac) in enumerate(PROFILE_FRAC.items()):
        for lev, v in enumerate(atm_p.gases[gas]):
            s_ = frac * float(v) if Sa_gas is None else float(np.sqrt(Sa_gas[g * atm_p.n_levels + lev,
                                                                           g * atm_p.n_levels + lev]))
            els.append(StateElement(f"{gas}_level_{lev}", float(v), s_, s_ * 0.01, f"{gas}_level_{lev}"))
    els.append(StateElement("h2o_scale", 1.0, 0.50, 0.001, "h2o_scale"))
    els += [StateElement("T_offset", 0.0, 5.0, 0.1, "T_offset"), StateElement("p_scale", 1.0, 0.01, 0.001, "p_scale")]
    els += [StateElement(f"albedo_{b}", float(a), 0.5, 1e-3, f"albedo_{b}") for b, a in enumerate(alb_p)]
    els += [StateElement(f"albedo_slope_{b}", 0.0, 1e-4, 1e-6, f"albedo_slope_{b}") for b in range(len(alb_p))]
    els.append(log_tau_element() if log_tau else StateElement("tau_aerosol", 0.05, 0.5, 1e-3, "tau_aerosol"))
    els.append(StateElement("height_aerosol", ps - 20000.0, 15000.0, height_fd, "height_aerosol"))
    sv = StateVector(els)
    sig = np.array([e.sigma_prior for e in els], float)
    Sa = np.diag(sig ** 2)
    sg = atm_p.p_levels / atm_p.p_levels[-1]
    C = np.exp(-np.abs(sg[:, None] - sg[None, :]) / PROFILE_CORR_SIGMA)
    n = atm_p.n_levels
    if Sa_gas is None:
        for k in range(len(PROFILE_FRAC)):
            b = slice(k * n, (k + 1) * n)
            Sa[b, b] = np.outer(sig[b], sig[b]) * C
    else:                                    # joint CO2 / CH4 / CO block (state order co2, ch4, co levels)
        b = slice(0, 3 * n)
        Sa[b, b] = Sa_gas
    return sv, Sa


def solar_azimuth(t, lat, lon):
    """Solar azimuth (deg clockwise from north), NOAA low-precision formulas."""
    ts = (t - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "D")
    g = np.radians((357.529 + 0.98560028 * ts) % 360)
    q = (280.459 + 0.98564736 * ts) % 360
    L = np.radians((q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360)
    e = np.radians(23.439 - 0.00000036 * ts)
    dec = np.arcsin(np.sin(e) * np.sin(L))
    ra = np.degrees(np.arctan2(np.cos(e) * np.sin(L), np.cos(L))) % 360
    gmst = (280.46061837 + 360.98564736629 * ts) % 360
    H = np.radians(((gmst + lon - ra + 180) % 360) - 180)
    la = np.radians(lat)
    az = np.degrees(np.arctan2(np.sin(H), np.cos(H) * np.sin(la) - np.tan(dec) * np.cos(la)))
    return (az + 180) % 360


def sat_azimuth(lat, lon, sat_lon):
    """Azimuth (deg clockwise from north) from the ground point toward a GEO satellite at (0, sat_lon)."""
    la, dl = np.radians(lat), np.radians(sat_lon - lon)
    return np.degrees(np.arctan2(np.sin(dl), -np.sin(la) * np.cos(dl))) % 360


def mixed_optics(taus):
    """taus: {type: tau at O2A}. Returns per-band (ssa, g, qext_rel_O2A) of the optical-depth-weighted mix."""
    tot = sum(taus.values())
    ssa, g, q = np.zeros(4), np.zeros(4), np.zeros(4)
    for b in range(4):
        ext = sca = gs = 0.0
        for name, t in taus.items():
            s_, g_, q_ = aerosol_mie.band_properties(name)[b]
            ext += t * q_
            sca += t * q_ * s_
            gs += t * q_ * s_ * g_
        q[b] = ext / tot
        ssa[b] = sca / ext
        g[b] = gs / sca
    return ssa, g, q


def build_atm(ps, xco2, xch4, xco, xh2o_ppm):
    atm = reference_atmosphere(p_surface_pa=ps)
    gases = dict(atm.gases)
    gases["co2"] = np.full_like(atm.p_levels, xco2 * 1e-6)
    gases["ch4"] = np.full_like(atm.p_levels, xch4 * 1e-9)
    gases["co"] = np.full_like(atm.p_levels, xco * 1e-9)
    a0 = AtmosphericProfile(p_levels=atm.p_levels, T_levels=atm.T_levels, q_levels=atm.q_levels, gases=gases)
    h2o = gases["h2o"] * (xh2o_ppm * 1e-6) / a0.column_xgas("h2o")
    gases["h2o"] = h2o
    w = (18.01528 / 28.9647) * h2o
    return AtmosphericProfile(p_levels=atm.p_levels, T_levels=atm.T_levels, q_levels=w / (1 + w), gases=gases)


def build_atm_prof(ps, prof, xh2o_ppm):
    """As build_atm, with CO2 / CH4 / CO level profiles (mol/mol, GERT levels) instead of uniform columns."""
    atm = reference_atmosphere(p_surface_pa=ps)
    gases = dict(atm.gases)
    for gas in ("co2", "ch4", "co"):
        gases[gas] = np.asarray(prof[gas], float)
    a0 = AtmosphericProfile(p_levels=atm.p_levels, T_levels=atm.T_levels, q_levels=atm.q_levels, gases=gases)
    gases["h2o"] = gases["h2o"] * (xh2o_ppm * 1e-6) / a0.column_xgas("h2o")
    w = (18.01528 / 28.9647) * gases["h2o"]
    return AtmosphericProfile(p_levels=atm.p_levels, T_levels=atm.T_levels, q_levels=w / (1 + w), gases=gases)


def draw_soundings(ds, n, rng):
    sza = ds["sza"].values                                   # (time, lat, lon)
    ok = ds["land"].values[None] & np.isfinite(sza) & (sza < 75) & ds["scan_ok"].values[:, None, None]
    for v in BAND_ALB + ["ps_m2", "aod_total", "xh2o", "xco2", "xco"]:
        a = ds[v].values
        ok &= np.isfinite(a if a.ndim == 3 else a[None])
    if np.isfinite(ds["xch4"].values).any():
        ok &= np.isfinite(ds["xch4"].values)
    idx = np.flatnonzero(ok)
    pick = np.sort(rng.choice(idx, size=min(n, idx.size), replace=False))
    return np.unravel_index(pick, ok.shape)


def truth_for(ds, it, iy, ix):
    def v(name):
        a = ds[name]
        return float(a.values[it, iy, ix] if a.ndim == 3 else a.values[iy, ix])
    lat, lon = float(ds.lat[iy]), float(ds.lon[ix])
    t = ds.time.values[it]
    raa = (solar_azimuth(t, lat, lon) - sat_azimuth(lat, lon, float(ds.attrs["sat_lon"]))) % 360
    xch4 = v("xch4")
    tr = dict(time=t, lat=lat, lon=lon, sza=v("sza"), vza=v("vza"), raa=float(raa), ps=v("ps_m2"),
              xco2=v("xco2"), xch4=xch4 if np.isfinite(xch4) else 1900.0, xco=v("xco"), xh2o=v("xh2o"),
              aod550=v("aod_total"), angstrom=v("angstrom"), forest_pct=v("forest_pct"), ebf_pct=v("ebf_pct"),
              albedo=np.array([v(b) for b in BAND_ALB]))
    f = (550.0 / 760.0) ** (tr["angstrom"] if np.isfinite(tr["angstrom"]) else 1.0)
    taus = {k: max(sum(v(c) for c in cols), 0.0) * f for k, cols in M2_TYPES.items()}
    taus = {k: t_ for k, t_ in taus.items() if t_ > 0}
    if not taus:
        taus = {"sulfate": 1e-4}
    tr["taus"] = taus
    tr["tau"] = sum(taus.values())
    return tr


def hg_phase(g, theta):
    """Henyey-Greenstein phase function, normalised to 4 pi over the sphere (theta = scattering angle, pi = back)."""
    return (1.0 - g * g) / (1.0 + g * g - 2.0 * g * np.cos(theta)) ** 1.5


def props_lists(instrument, ssa, g, q, geom=None):
    """Per-band aerosol optics for ForwardModel.run. With geom, P_aerosol = HG(g_band, scattering angle) is passed;
    without it GERT's SingleScatterSolver gets P = 0, i.e. no aerosol single-scatter term (extinction only, and the
    radiance does not depend on the layer height) -- the behaviour of the runs before 2026-12-14."""
    n = [len(w.wn_hires) for w in instrument.windows]
    d = dict(ssa_aerosol=[np.full(k, s) for k, s in zip(n, ssa)], g_aerosol=list(g),
             qext_aerosol=[np.full(k, x) for k, x in zip(n, q)], aerosol_profile_shape="gaussian")
    if geom is not None:
        d["P_aerosol"] = [np.full(k, hg_phase(gb, geom.scattering_angle)) for k, gb in zip(n, g)]
    return d


def retrieve_one(tr, prior_gas, size_km2, tint, seed, ctx):
    inst, absco, solar, nm, solver = ctx["inst"], ctx["absco"], ctx["solar"], ctx["nm"], ctx["solver"]
    geom = Geometry(sza=tr["sza"], vza=tr["vza"], raa=tr["raa"])
    ssa, g, q = mixed_optics(tr["taus"])
    aprops = props_lists(inst, ssa, g, q, None if ctx.get("no_scatter") else geom)
    h_true, w_true = tr["ps"] - 15000.0, 5000.0

    atm_t = (build_atm_prof(tr["ps"], tr["prof_true"], tr["xh2o"]) if "prof_true" in tr
             else build_atm(tr["ps"], tr["xco2"], tr["xch4"], tr["xco"], tr["xh2o"]))
    fm_t = ForwardModel(atm_t, absco, inst, geom, solver=solver, solar_spectrum=solar)
    res_t = fm_t.run(albedo=tr["albedo"], albedo_slope=np.zeros(4), tau_aerosol=tr["tau"],
                     height_aerosol=h_true, thickness_aerosol=w_true, **aprops)
    sigma = np.maximum(np.asarray(nm.sigma(res_t.R_band, inst.windows), float), 1e-30)
    sigma *= np.sqrt(REF_AT / (size_km2 * tint))
    rng = np.random.default_rng(seed)
    y_obs = res_t.y + rng.standard_normal(res_t.y.size) * sigma
    Sy_inv = np.diag(1.0 / sigma ** 2)

    atm_p = (build_atm_prof(tr["ps"], tr["prof_prior"], tr["xh2o"]) if "prof_prior" in tr
             else build_atm(tr["ps"], prior_gas["xco2"], prior_gas["xch4"], prior_gas["xco"], tr["xh2o"]))
    fm_p = ForwardModel(atm_p, absco, inst, geom, solver=solver, solar_spectrum=solar)
    alb_p = tr["albedo"] * (1 + 0.2 * rng.uniform(-1, 1, 4))
    Sa_gas = acos_sa_gas(atm_p, ctx["acos_S"]) if ctx.get("acos_S") is not None else ctx.get("Sa_gas")
    if ctx.get("state", "scale") == "profile":
        return _retrieve_profile(tr, atm_t, res_t, y_obs, Sy_inv, sigma, fm_p, atm_p, alb_p, aprops, w_true, ctx,
                                 Sa_gas)
    gas_uncerts = {"co2": 0.05, "ch4": 0.10, "co": 0.50, "h2o": 0.50}
    if Sa_gas is not None:                   # column sigma implied by the profile Sa
        L = atm_p.n_levels
        for g, gas in enumerate(("co2", "ch4", "co")):
            h = xgas_weights(atm_p, gas); b = slice(g * L, (g + 1) * L)
            gas_uncerts[gas] = float(np.sqrt(h @ Sa_gas[b, b] @ h) / atm_p.column_xgas(gas))
    sv = StateVector.gas_scaling(
        prior_albedo=alb_p, prior_albedo_slope=np.zeros(4), gases=["co2", "ch4", "co", "h2o"],
        gas_uncerts=gas_uncerts,
        T_uncert=5.0, p_uncert=0.01, albedo_uncert=0.5, albedo_slope_uncert=1e-4,
        include_tau_aerosol=True, tau_aerosol_prior=0.05, tau_aerosol_uncert=0.5,
        include_height_aerosol=True, height_aerosol_prior=tr["ps"] - 20000.0, height_aerosol_uncert=15000.0)
    els = [log_tau_element() if (e.transform == "tau_aerosol" and ctx.get("log_tau")) else e for e in sv.elements]
    for e in els:
        if e.transform == "height_aerosol":
            e.perturbation = ctx.get("height_fd", 10000.0)
    sv = StateVector(els)
    fixed = dict(aprops)
    fixed["thickness_aerosol"] = w_true
    ret = GERTRetrieval(fm_p, y_obs, Sy_inv, sv, prior_albedo=alb_p, prior_albedo_slope=np.zeros(4),
                        analytical_jacobians=True, verbose=False, **oe_kwargs(ctx),
                        aerosol_props=fixed, backtracking=True)
    set_solver_opts(ret, ctx)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ret.run()
    names = [e.name for e in r.state_vector.elements]
    x = np.asarray(r.x_ret, float)
    sig_x = np.sqrt(np.clip(np.diag(r.S_ret), 0, None))

    def xg(gas, fac, scale):
        return atm_p.column_xgas(gas) * fac * scale
    out = dict(names=names, x_ret=x, x_prior=np.asarray(r.x_prior, float), sig_post=sig_x,
               sig_prior=np.sqrt(np.diag(r.Sa)), chisq=float(r.chisq_reduced), iters=int(r.iterations),
               converged=bool(r.converged), diverged=bool(getattr(r, "diverged", False)), d_n=last_dn(r),
               dof=float(np.trace(r.A)) if r.A is not None else np.nan, sec=time.time() - t0,
               resid=(y_obs - r.y_ret).astype(np.float32), sigma=sigma.astype(np.float32),
               y_true=np.asarray(res_t.y, np.float32))
    snr_b = [np.abs(R) / s_ for R, s_ in
             zip(res_t.R_band, np.split(sigma, np.cumsum([len(R) for R in res_t.R_band])[:-1]))]
    out["median_snr"] = [float(np.median(v)) for v in snr_b]
    out["cont_snr"] = [float(np.percentile(v, 98)) for v in snr_b]
    for gas, fac, key in (("co2", 1e6, "xco2"), ("ch4", 1e9, "xch4"), ("co", 1e9, "xco")):
        i = names.index(f"{gas}_scale")
        out[f"{key}_ret"] = xg(gas, fac, x[i])
        out[f"{key}_sig"] = xg(gas, fac, sig_x[i])
        out[f"{key}_err"] = out[f"{key}_ret"] - tr[key]
    return out


def _retrieve_profile(tr, atm_t, res_t, y_obs, Sy_inv, sigma, fm_p, atm_p, alb_p, aprops, w_true, ctx, Sa_gas=None):
    sv, Sa = profile_state(atm_p, alb_p, tr["ps"], Sa_gas, log_tau=ctx.get("log_tau", False),
                           height_fd=ctx.get("height_fd", 10000.0))
    fixed = dict(aprops)
    fixed["thickness_aerosol"] = w_true
    ret = GERTRetrieval(fm_p, y_obs, Sy_inv, sv, prior_albedo=alb_p, prior_albedo_slope=np.zeros(4), Sa=Sa,
                        analytical_jacobians=True, verbose=False, **oe_kwargs(ctx),
                        aerosol_props=fixed, backtracking=True)
    set_solver_opts(ret, ctx)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ret.run()
    names = [e.name for e in r.state_vector.elements]
    x = np.asarray(r.x_ret, float)
    S = np.asarray(r.S_ret, float)
    A = np.asarray(r.A, float) if r.A is not None else np.full_like(S, np.nan)
    out = dict(names=names, x_ret=x, x_prior=np.asarray(r.x_prior, float),
               sig_post=np.sqrt(np.clip(np.diag(S), 0, None)), sig_prior=np.sqrt(np.diag(Sa)),
               chisq=float(r.chisq_reduced), iters=int(r.iterations), converged=bool(r.converged),
               diverged=bool(getattr(r, "diverged", False)), d_n=last_dn(r), dof=float(np.trace(A)), sec=time.time() - t0,
               resid=(y_obs - r.y_ret).astype(np.float32), sigma=sigma.astype(np.float32),
               y_true=np.asarray(res_t.y, np.float32))
    snr_b = [np.abs(R) / s_ for R, s_ in
             zip(res_t.R_band, np.split(sigma, np.cumsum([len(R) for R in res_t.R_band])[:-1]))]
    out["median_snr"] = [float(np.median(v)) for v in snr_b]
    out["cont_snr"] = [float(np.percentile(v, 98)) for v in snr_b]
    for gas, fac, key in XGAS:
        idx = [names.index(f"{gas}_level_{i}") for i in range(atm_p.n_levels)]
        h = xgas_weights(atm_p, gas)
        Sb, Ab = S[np.ix_(idx, idx)], A[np.ix_(idx, idx)]
        out[f"{key}_ret"] = float(h @ x[idx]) * fac
        out[f"{key}_sig"] = float(np.sqrt(max(h @ Sb @ h, 0.0))) * fac
        out[f"{key}_sig_prior"] = float(np.sqrt(h @ Sa[np.ix_(idx, idx)] @ h)) * fac
        out[f"{key}_err"] = out[f"{key}_ret"] - atm_t.column_xgas(gas) * fac
        out[f"{key}_ak"] = (h @ Ab) / h          # column averaging kernel per level
        out[f"{key}_dof"] = float(np.trace(Ab))
    return out


# Contiguous ABSCO coverage (cm-1) of every molecule of each band (input/absco/absco.h5): the limit for widening.
ABSCO_LIMITS = {"O2_A": (12820.0, 13300.0), "CO2_weak": (5880.0, 6400.0), "CO2_strong": (4750.0, 5005.0),
                "CH4_CO": (4200.0, 4400.0)}


def scaled_instrument(r_scale, wco2_um=None, wco2_ch4=False, wco2_r_scale=None):
    """GeoCarb bands with resolving power x r_scale, at the same pixel count and channels per FWHM.

    The channel spacing grows by 1/r_scale, so each band widens by 1/r_scale about its centre (clipped to the ABSCO
    coverage, with a warning). Each pixel then collects 1/r_scale times the photons: in radiance units the
    LinearShotNoise terms scale as N1 -> N1 r_scale, N0 -> N0 r_scale (same per-pixel read/dark electrons), and the
    saturation radiance I_max -> I_max r_scale (same full well). wco2_r_scale (default r_scale) sets the weak CO2
    band's own factor, for both its resolving power and its noise; wco2_um fixes that band's edges instead of
    widening it.
    """
    nm0 = geocarb_noise_model_multi([0, 1, 2, 3])
    wr = r_scale if wco2_r_scale is None else wco2_r_scale
    if r_scale == 1.0 and wr == 1.0 and wco2_um is None and not wco2_ch4:
        return build_geocarb_instrument(), nm0, list(GEOCARB_BANDS)
    bands = []
    for label, w0, w1, mols, R in GEOCARB_BANDS:
        f = wr if label == "CO2_weak" else r_scale
        c, hw = 0.5 * (w0 + w1), 0.5 * (w1 - w0) / f
        lo, hi = ABSCO_LIMITS[label]
        if label == "CO2_weak":
            if wco2_ch4 and "ch4" not in mols:
                mols = list(mols) + ["ch4"]
            if wco2_um is not None:  # explicit edges (um): channel count then follows from R and the sampling
                c, hw = 0.5 * (1e4 / wco2_um[1] + 1e4 / wco2_um[0]), 0.5 * (1e4 / wco2_um[0] - 1e4 / wco2_um[1])
        # edges on the 0.01 cm-1 ABSCO grid (the table lookup needs exact grid points)
        n0, n1 = max(np.ceil((c - hw) * 100 - 1e-6) / 100, lo), min(np.floor((c + hw) * 100 + 1e-6) / 100, hi)
        if c - hw < lo or c + hw > hi:
            print(f"  WARNING: {label} clipped to ABSCO coverage {n0:.1f}-{n1:.1f} cm-1 "
                  f"(wanted {c - hw:.1f}-{c + hw:.1f})", flush=True)
        bands.append((label, n0, n1, mols, R * f))
    fs = np.array([wr if b[0] == "CO2_weak" else r_scale for b in bands], float)
    nm = LinearShotNoise(N0=list(np.atleast_1d(nm0.N0) * fs), N1=list(np.atleast_1d(nm0.N1) * fs),
                         I_max=list(np.atleast_1d(nm0.I_max) * fs))
    return build_geocarb_instrument(bands=bands), nm, bands


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--n", type=int, default=20, help="soundings drawn for this day/chunk")
    ap.add_argument("--chunk", type=int, default=0, help="chunk index (sets the draw seed)")
    ap.add_argument("--sizes", default="3x4,2x2,1x2,1x1")
    ap.add_argument("--tint", default="10")
    ap.add_argument("--solver", choices=["ss", "ms"], default="ms")
    ap.add_argument("--max-iter", type=int, default=15)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--state", choices=["scale", "profile"], default="scale",
                    help="scale: CO2/CH4/CO scale factors; profile: CO2/CH4/CO per-level VMRs (H2O stays a scale)")
    ap.add_argument("--prior", choices=["median", "ginput"], default="median",
                    help="median: uniform truth from the scene, day-median prior; ginput: TCCON prior profiles, truth = "
                         "prior + GEOS-Carb-minus-ginput pool draw, Sa = pool covariance")
    ap.add_argument("--ginput-file", default=os.path.join(REPO, "results/clouds/ginput/ginput_on_gert.nc"))
    ap.add_argument("--prior-file", default=os.path.join(REPO, "results/clouds/geoscarb_prof/profile_prior.nc"))
    ap.add_argument("--sa", choices=["acos", "pool"], default="acos",
                    help="gas prior covariance with --prior ginput. acos: ACOS CO2 matrix (12 ppm XCO2) + ACOS-style "
                         "CH4/CO blocks with 50 %% column sigma; pool: cov(GEOS-Carb - ginput) from --prior-file")
    ap.add_argument("--no-aerosol-scatter", action="store_true",
                    help="reproduce the pre-2026-12-14 runs: no aerosol phase function, so SingleScatterSolver has no "
                         "aerosol single-scatter term (extinction only; aerosol height has no effect)")
    ap.add_argument("--log-tau", action="store_true",
                    help="retrieve ln(AOD) (prior ln 0.05, sigma 2) instead of linear AOD; needs a GERT with the "
                         "log_tau_aerosol transform (GERT_ROOT)")
    ap.add_argument("--conv", choices=["chisq", "dx_norm"], default="chisq",
                    help="GERT convergence test. chisq: reduced chi2 < 1.01 or change < 1e-4 (GERT default); dx_norm: "
                         "Rodgers step d_n = sqrt(dx^T S^-1 dx / n) < --dx-tol")
    ap.add_argument("--dx-tol", type=float, default=0.01)
    ap.add_argument("--lm", action="store_true", help="Levenberg-Marquardt steps (GERT worktree) instead of backtracking")
    ap.add_argument("--lm-gamma0", type=float, default=10.0, help="starting LM gamma (x10 on rejection, /10 on acceptance)")
    ap.add_argument("--max-step", type=float, default=0.0,
                    help="cap each step so no element moves > this many prior sigmas (0 = off)")
    ap.add_argument("--fd-central", action="store_true", help="central differences for FD Jacobian columns (height)")
    ap.add_argument("--height-fd", type=float, default=10000.0,
                    help="finite-difference step for height_aerosol [Pa]; 1000 needs the GERT partial-layer tau_above fix")
    ap.add_argument("--wco2-band", default="",
                    help="weak CO2 band edges in um, e.g. 1.59,1.675 or 1.59:1.675 (use : inside sbatch --export) (overrides the r-scale widening for that band)")
    ap.add_argument("--wco2-r-scale", type=float, default=None,
                    help="resolving-power (and noise) factor for the weak CO2 band only; default --r-scale")
    ap.add_argument("--wco2-ch4", action="store_true", help="include CH4 absorption (and Jacobians) in the weak CO2 band")
    ap.add_argument("--r-scale", type=float, default=1.0,
                    help="resolving power x this; bands widen by 1/this about their centres at the same pixel count "
                         "and 3 channels per FWHM; per-channel noise scaled for the wider pixel bandwidth")
    a = ap.parse_args()

    sizes = a.sizes.split(",")
    tints = [float(t) for t in a.tint.split(",")]
    ds = xr.open_dataset(os.path.join(REPO, "results", "clouds", "geocarb_scene", f"scene_{a.date}.nc"))
    seed0 = int(a.date.replace("-", "")) * 100 + a.chunk
    rng = np.random.default_rng(seed0)
    it, iy, ix = draw_soundings(ds, a.n, rng)

    land = ds["land"].values
    prior_gas = {}
    for k, dflt in (("xco2", 420.0), ("xch4", 1900.0), ("xco", 90.0)):
        m = np.nanmedian(ds[k].values[:, land]) if np.isfinite(ds[k].values).any() else dflt
        prior_gas[k] = float(m) if np.isfinite(m) else dflt

    inst, nm, bands = scaled_instrument(a.r_scale, tuple(map(float, a.wco2_band.replace(":", ",").split(","))) if a.wco2_band else None,
                                        a.wco2_ch4, a.wco2_r_scale)
    ctx = dict(inst=inst, nm=nm, max_iter=a.max_iter, state=a.state,
               no_scatter=a.no_aerosol_scatter, log_tau=a.log_tau, conv=a.conv, dx_tol=a.dx_tol,
               height_fd=a.height_fd, lm=a.lm, lm_gamma0=a.lm_gamma0, fd_central=a.fd_central, max_step=a.max_step,
               solver=VectorDOSolver() if a.solver == "ms" else SingleScatterSolver(),
               absco=gert.ABSCOTable.load_all(str(GERT_ROOT / "input/absco/absco.h5")),
               solar=gert.SolarSpectrum.load(str(GERT_ROOT / "input/solar/solar.h5")))

    gin = None
    if a.prior == "ginput":
        pp = xr.open_dataset(a.prior_file)
        if a.sa == "acos":
            ctx["acos_S"] = xr.open_dataset(ACOS_CO2_COV).co2_covariance.values.astype(np.float64)
        else:
            ctx["Sa_gas"] = pp.Sa.values
        pool = pp.delta.values
        g_all = xr.open_dataset(a.ginput_file)
        sel = (g_all["date"].values.astype(str) == a.date) & (g_all["chunk"].values == a.chunk)
        gin = {int(s_): {gas: g_all[f"{gas}_ginput_levels"].values[i] for gas in ("co2", "ch4", "co")}
               for i, s_ in zip(np.flatnonzero(sel), g_all["sounding"].values[sel])}

    rows = []
    for k in range(len(it)):
        tr = truth_for(ds, it[k], iy[k], ix[k])
        if gin is not None:
            if k not in gin:
                print(f"no ginput prior for sounding {k}, skipped", flush=True); continue
            L = len(gin[k]["co2"])
            jd = int(np.random.default_rng(seed0 * 1000 + 500 + k).integers(pool.shape[0]))
            tr["prof_prior"] = gin[k]
            tr["prof_true"] = {gas: np.maximum(gin[k][gas] + pool[jd, g * L:(g + 1) * L], 0.05 * gin[k][gas])
                               for g, gas in enumerate(("co2", "ch4", "co"))}
            tr["pool_row"] = jd
            atm_tc = build_atm_prof(tr["ps"], tr["prof_true"], tr["xh2o"])
            for gas, fac, key in XGAS:
                tr[key] = atm_tc.column_xgas(gas) * fac
        for si, s in enumerate(sizes):
            for ti, t in enumerate(tints):
                seed = seed0 * 1000 + k * 100 + si * 10 + ti
                try:
                    o = retrieve_one(tr, prior_gas, SIZES[s], t, seed, ctx)
                except Exception as e:  # keep the chunk going; record the failure
                    print(f"FAIL sounding {k} {s} {t:g}s: {e!r}", flush=True)
                    continue
                o.update(k=k, size=s, tint=t, truth=tr)
                rows.append(o)
                print(f"[{k}] {s:>3} {t:4.0f}s  SZA {tr['sza']:5.1f} alb {tr['albedo'][1]:.2f} tau {tr['tau']:.3f}  "
                      f"XCO2 err {o['xco2_err']:+6.2f} sig {o['xco2_sig']:.2f}  XCH4 err {o['xch4_err']:+6.1f} "
                      f"sig {o['xch4_sig']:.1f}  chi2 {o['chisq']:.2f} it {o['iters']} conv {o['converged']} "
                      f"{o['sec']:.0f}s", flush=True)
    if not rows:
        sys.exit("no retrievals succeeded")

    names = rows[0]["names"]
    n = len(rows)
    T = lambda key: np.array([r["truth"][key] for r in rows])  # noqa: E731
    out = xr.Dataset(
        {
            "size": ("ret", np.array([r["size"] for r in rows])), "tint": ("ret", T_ := np.array([r["tint"] for r in rows])),
            "sounding": ("ret", np.array([r["k"] for r in rows])),
            "time": ("ret", T("time")), "lat": ("ret", T("lat")), "lon": ("ret", T("lon")),
            "sza": ("ret", T("sza")), "vza": ("ret", T("vza")), "raa": ("ret", T("raa")),
            "ps_true": ("ret", T("ps")), "aod550": ("ret", T("aod550")), "tau_o2a_true": ("ret", T("tau")),
            "forest_pct": ("ret", T("forest_pct")), "ebf_pct": ("ret", T("ebf_pct")),
            "albedo_true": (("ret", "band"), np.stack([r["truth"]["albedo"] for r in rows])),
            "x_ret": (("ret", "sv"), np.stack([r["x_ret"] for r in rows])),
            "x_prior": (("ret", "sv"), np.stack([r["x_prior"] for r in rows])),
            "sig_post": (("ret", "sv"), np.stack([r["sig_post"] for r in rows])),
            "sig_prior": (("ret", "sv"), np.stack([r["sig_prior"] for r in rows])),
            "median_snr": (("ret", "band"), np.array([r["median_snr"] for r in rows])),
            "cont_snr": (("ret", "band"), np.array([r["cont_snr"] for r in rows])),
            "y_true": (("ret", "chan"), np.stack([r["y_true"] for r in rows])),
            "chisq": ("ret", np.array([r["chisq"] for r in rows])), "iters": ("ret", np.array([r["iters"] for r in rows])),
            "converged": ("ret", np.array([r["converged"] for r in rows])),
            "diverged": ("ret", np.array([r["diverged"] for r in rows])),
            "d_n": ("ret", np.array([r["d_n"] for r in rows])),
            "dof": ("ret", np.array([r["dof"] for r in rows])), "sec": ("ret", np.array([r["sec"] for r in rows])),
            "resid": (("ret", "chan"), np.stack([r["resid"] for r in rows])),
            "sigma_noise": (("ret", "chan"), np.stack([r["sigma"] for r in rows])),
        },
        coords={"sv": names, "band": [w.label for w in inst.windows]},
        attrs=dict(date=a.date, chunk=a.chunk, solver=a.solver, state=a.state, prior=a.prior,
                   aerosol_scatter=int(not a.no_aerosol_scatter), log_tau=int(a.log_tau), convergence=a.conv,
                   dx_tol=a.dx_tol, max_iter=a.max_iter, height_fd=a.height_fd, lm=int(a.lm), lm_gamma0=a.lm_gamma0, fd_central=int(a.fd_central), max_step=a.max_step,
                   gert_root=str(GERT_ROOT), prior_xco2=prior_gas["xco2"],
                   prior_xch4=prior_gas["xch4"], prior_xco=prior_gas["xco"], script="scripts/clouds/geocarb_1d_retrieval.py",
                   note="1D GERT retrievals, no keystone; posterior sigma from each converged retrieval's S_ret",
                   r_scale=a.r_scale, wco2_ch4=int(a.wco2_ch4),
                   wco2_r_scale=a.r_scale if a.wco2_r_scale is None else a.wco2_r_scale,
                   band_edges_wn="; ".join(f"{b[0]} {b[1]:.2f}-{b[2]:.2f} R={b[4]:.0f}" for b in bands)))
    for key in ("xco2", "xch4", "xco"):
        out[f"{key}_true"] = ("ret", T(key))
        for suf in ("ret", "sig", "err"):
            out[f"{key}_{suf}"] = ("ret", np.array([r[f"{key}_{suf}"] for r in rows]))
        if a.state == "profile":
            out[f"{key}_sig_prior"] = ("ret", np.array([r[f"{key}_sig_prior"] for r in rows]))
            out[f"{key}_dof"] = ("ret", np.array([r[f"{key}_dof"] for r in rows]))
            out[f"{key}_ak"] = (("ret", "lev"), np.stack([r[f"{key}_ak"] for r in rows]))
    if a.prior == "ginput":
        out["pool_row"] = ("ret", T("pool_row"))
        for gas in ("co2", "ch4", "co"):
            out[f"{gas}_true_lev"] = (("ret", "lev"), np.stack([r["truth"]["prof_true"][gas] for r in rows]))
            out[f"{gas}_prior_lev"] = (("ret", "lev"), np.stack([r["truth"]["prof_prior"][gas] for r in rows]))
        out.attrs["prior_file"] = os.path.relpath(a.prior_file, REPO)
        out.attrs["sa"] = a.sa
        if a.sa == "acos":
            out.attrs["acos_cov_file"] = os.path.relpath(ACOS_CO2_COV, REPO)
        out.attrs["ginput_file"] = os.path.relpath(a.ginput_file, REPO)
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"ret_{a.date}_{a.chunk:03d}.nc")
    out.to_netcdf(fn + ".tmp", engine="netcdf4")
    os.replace(fn + ".tmp", fn)
    print("wrote", fn, n, "retrievals")


if __name__ == "__main__":
    main()
