"""Per-band instrument-calibration rows for the joint state (2026-11-24).

Three kinds of `target="instrument"` row, one set per band (FPA), all scalars:

``disp_a{k}``   dispersion polynomial coefficient k [cm-1]: every pixel's ILS centre moves by
                ``sum_k a_k u^k`` with ``u`` the normalised detector column (gd_render.dispersion_unit_coord):
                a_0 a rigid shift, a_1 a stretch, a_2 a quadratic term. Same form as GERT's
                ``disp_a{k}_{b}`` (which uses a normalised wavenumber coordinate instead).
``ils_scale``   multiplier on the Gaussian ILS width (GERT's ``ils_scale_{b}``).
``zlo``         zero-level offset: an additive constant on every pixel of the band, as a FRACTION of that
                band's reference signal level (`instrument_ref["zlo_ref"]`, the band's median truth signal),
                so the prior sigma is dimensionless and comparable across bands. Not in GERT.

In the joint state each row is named ``<base>_<band label>`` (e.g. ``disp_a0_O2_A``) and
`multiband.MultiBandState.view` presents band b's own rows under the plain base name, exactly as it does
for the per-band albedo row. Forward model and Jacobian read them with :func:`instrument_from_spec`.
"""
from __future__ import annotations

import re

import numpy as np

from .joint_state import ParamSpec, StateSpec

DISP_RE = re.compile(r"^disp_a(\d+)$")
ILS_SCALE = "ils_scale"
ZLO = "zlo"
STRAY_AMP = "stray_amp"
#: default prior sigmas: dispersion [cm-1] per coefficient, ILS width scale [-], zero offset [fraction of signal]
DEFAULT_SIGMAS = {"disp": 0.2, ILS_SCALE: 0.05, ZLO: 0.01, STRAY_AMP: 1.0}


def is_instrument_base(name: str) -> bool:
    return bool(DISP_RE.match(name)) or name in (ILS_SCALE, ZLO, STRAY_AMP)


def instrument_bases(disp_order: int = -1, ils_scale: bool = False, zlo: bool = False,
                     stray_amp: bool = False) -> list:
    """Base row names for a configuration: dispersion coefficients a_0..a_{disp_order} (none for -1)."""
    out = [f"disp_a{k}" for k in range(disp_order + 1)]
    if ils_scale:
        out.append(ILS_SCALE)
    if zlo:
        out.append(ZLO)
    if stray_amp:
        out.append(STRAY_AMP)
    return out


def make_instrument_rows(labels, bases, sigmas: dict | None = None) -> list:
    """One scalar `ParamSpec` per (band label, base): absolute kind, diagonal prior at the nominal
    instrument (0 shift, width scale 1, no offset). ILS width scale is bounded to [0.5, 2]."""
    sig = {**DEFAULT_SIGMAS, **(sigmas or {})}
    rows = []
    for label in labels:
        for base in bases:
            if DISP_RE.match(base):
                prior, sigma, bounds = 0.0, sig["disp"], None
            elif base == ILS_SCALE:
                prior, sigma, bounds = 1.0, sig[ILS_SCALE], (0.5, 2.0)
            elif base == ZLO:
                prior, sigma, bounds = 0.0, sig[ZLO], None
            elif base == STRAY_AMP:     # amplitude of the measured scattered-light kernel (needs a stray model)
                prior, sigma, bounds = 1.0, sig[STRAY_AMP], (-1.0, 10.0)
            else:
                raise ValueError(f"unknown instrument row {base!r}")
            rows.append(ParamSpec(name=f"{base}_{label}", positions=np.zeros(1), prior=np.array([prior]),
                                  sigma=float(sigma), kind="absolute", prior_form="diagonal",
                                  target="instrument", bounds=bounds))
    return rows


def instrument_from_values(vals: dict | None, fixed: dict | None = None) -> dict:
    """The `gd_render.predict_neighborhood` instrument dict (+ ``zlo``) from a band VIEW's instrument
    values ``{base: array}``. Missing rows take `fixed` (e.g. a truth perturbation) or nominal values."""
    out = {"disp": (), "ils_scale": 1.0, "zlo": 0.0, "stray_amp": 1.0}
    if fixed:
        out.update({k: v for k, v in fixed.items() if k in out})
        if fixed.get("stray") is not None:      # truth-only stray light (gd_render.predict_neighborhood)
            out["stray"] = fixed["stray"]
    vals = vals or {}
    disp = {int(DISP_RE.match(n).group(1)): float(np.ravel(v)[0]) for n, v in vals.items() if DISP_RE.match(n)}
    if disp:
        base_disp = list(np.atleast_1d(out["disp"]).astype(float))
        order = max(max(disp) + 1, len(base_disp))
        coeffs = base_disp + [0.0] * (order - len(base_disp))
        for k, v in disp.items():
            coeffs[k] = v
        out["disp"] = tuple(coeffs)
    if ILS_SCALE in vals:
        out["ils_scale"] = float(np.ravel(vals[ILS_SCALE])[0])
    if ZLO in vals:
        out["zlo"] = float(np.ravel(vals[ZLO])[0])
    if STRAY_AMP in vals:
        out["stray_amp"] = float(np.ravel(vals[STRAY_AMP])[0])
    out["disp"] = tuple(float(a) for a in np.atleast_1d(out["disp"]))
    return out


def instrument_from_spec(spec: StateSpec, x, fixed: dict | None = None) -> dict:
    """:func:`instrument_from_values` for a band view `spec` at packed state `x`."""
    return instrument_from_values(spec.values_for(x, "instrument"), fixed)


def parse_instrument_override(text: str | None) -> dict | None:
    """``"disp_a0=0.05,disp_a1=-0.02,ils_scale=1.03,zlo=0.002"`` -> instrument dict (truth perturbation)."""
    if not text:
        return None
    kv = {}
    for tok in text.split(","):
        k, v = tok.split("=")
        kv[k.strip()] = np.array([float(v)])
    for k in kv:
        if not is_instrument_base(k):
            raise ValueError(f"unknown instrument quantity {k!r} in {text!r}")
    return instrument_from_values(kv)
