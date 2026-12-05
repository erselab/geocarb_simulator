"""A freezable, per-element state-vector spec for the joint bin retrieval.

Replaces the joint block's hard-coded "only ``co2_scale`` is free, everything
else is pinned to local truth" arrangement with one generic mechanism in
which **no parameter is special**. CO2 is a row in a table exactly like
surface pressure or H2O; making it frozen and H2O free is a flag, not a code
change.

This is ``JOINT_BLOCK_MIGRATION_PLAN.md`` Sec.4.0's "regularization as a
per-element property, not per-group code", extended to cover freeze/unfreeze
as well as the prior: each row carries its own positions, prior, sigma and
correlation length, and one generic assembly builds the packed vector, the
prior covariance, and the per-anchor state dict from those rows.

Why it matters beyond tidiness. Measured on the realistic along-slit scene,
the joint block's post-fit residual is dominated not by CO2 but by the
quantities held fixed: per-row residual RMS correlates +0.94 with surface
pressure's own nearest-anchor representation error across the topographic
depression, and +0.89 with H2O's globally, versus +0.59 for CO2 and +0.38
for keystone. Any honest next step needs those quantities to be unfreezable
one at a time, which is exactly what this provides.

Design notes
------------
* **Positions are per row.** A row's ``positions`` are its own eta bin
  centres; different rows may use different bin densities (Sec.4.1's point
  that albedo probably wants denser bins and a shorter correlation length
  than a well-mixed gas). Nothing assumes a shared grid.
* **Scale vs. absolute.** ``kind="scale"`` means the retrieved number
  multiplies the prior (today's ``co2_scale`` convention); ``kind="absolute"``
  means it replaces it. Surface pressure and albedo are more natural as
  absolute, gases as scale -- but that is a per-row choice, not a global one.
* **Prior covariance.** Built per row as
  ``Sa[i,j] = sigma^2 * exp(-|eta_i - eta_j| / corr_length)`` -- the
  exponential-correlation Gauss-Markov form Sec.4.0 showed today's
  ``gamma*(L^T L) + I/sigma_abs^2`` is already an implicit, awkwardly
  parameterized special case of. ``corr_length`` is in eta, so it is
  bin-spacing independent, unlike the current first-difference operator.
* **Multi-FPA ready.** Nothing here references an FPA or a wavelength: rows
  live in eta, which is the band-independent along-slit coordinate. A
  per-FPA quantity (dispersion, or Sec.5's per-band albedo) is a row whose
  ``positions`` are per-FPA points, or several rows, without changing this
  code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.interpolate import interp1d


#: Default prior correlation length per state row, in eta (1 eta = 1400 km,
#: 1 detector row ~ 0.00195 eta = 2.73 km). Each is set from the PHYSICAL
#: scale of that quantity's own structure in `along_slit_scene`, not from a
#: bin count -- which is the whole point of measuring distance in eta rather
#: than bin index: these numbers stay correct when the bin density changes.
#:
#: For scale, the prior these replace (`prior_form="tikhonov"` with
#: gamma=3.0, sigma=0.10) had an implied decorrelation length of ~0.28 bins,
#: i.e. 0.77 km at one bin per row -- BELOW the 2.73 km ground sample
#: distance. It imposed essentially no spatial correlation at all, which is
#: the real explanation for Sec.9's puzzling null result that changing gamma
#: by 100x moved the bias under 2%: the smoothness spring was never actually
#: engaged, only the absolute one.
#:
#: CAVEAT on p_surface (user, 2026-08-17): this value is taken from the
#: scene's own topographic depression (`p_surface_hpa`'s `mountain`, width
#: 140 km), because in THIS synthetic scene surface pressure varies only
#: with topography. In real retrievals the dominant source of
#: surface-pressure-related bias is SCATTERING HEIGHT uncertainty (aerosol
#: and cloud layers), not genuine surface pressure variability -- and that
#: has its own, generally shorter and more variable, spatial scale. So this
#: default is right for the current scene and should NOT be carried over
#: uncritically to real data or to a scene with aerosols.
# Sourced from input/retrieval_defaults.yml's correlation_length_eta: block
# at import time (Phase C of the config-consolidation plan) -- was a
# typed-inline dict. This is a retrieval-methodology default (how much
# structure each row's prior assumes), not instrument physics, hence
# RetrievalDefaults rather than GeoCarbInstrumentConfig -- kept as a module
# constant since it's read bare below and would otherwise need every
# caller updated. Per-row rationale (co2_ppm ~10km hot-spot scale,
# p_surface_hpa ~140km topographic depression, albedo ~30km
# ALBEDO_CORR_KM/SLIT_HALF_KM, etc.) is unchanged and lives in
# retrieval_defaults.yml's own comments now.
from .mission_config import RetrievalDefaults as _RetrievalDefaults  # noqa: E402
DEFAULT_CORR_LENGTH_ETA = _RetrievalDefaults.from_yaml().corr_length_eta


#: Where a state row enters the forward model. This is not cosmetic
#: bookkeeping: it decides which code consumes the row, and where its
#: Jacobian comes from.
#:
#: ``atmosphere``  co2/ch4/co/h2o/p_surface -- interpolated onto the anchor
#:                 etas, fed to `along_slit_scene.atmosphere_from_params`,
#:                 and into the RT. Jacobian from gert's per-layer arrays
#:                 (`K_mol_lay_hires`, `dtau_mol_dT_lay_hires`,
#:                 `dtau_mol_dpscale_lay_hires`, `K_ray_lay_hires`).
#: ``surface``     albedo and its spectral slope -- also eta-positioned, but
#:                 NOT part of `AtmosphericProfile`; they are passed
#:                 separately to `ForwardModel.run`. Jacobian from gert's
#:                 `K_albedo_hires` / `K_slope_hires`, which are exact and
#:                 come free with `jacobians=True`.
#: ``instrument``  dispersion -- touches neither the atmosphere nor the
#:                 scene. It moves each detector column's ILS centre, so it
#:                 is NOT eta-positioned (its positions are per-FPA, not
#:                 along-slit) and must never be interpolated onto anchors.
#:                 Its Jacobian is the only one gert cannot supply; see
#:                 `gd_render._diagonal_ils_convolve_dnu`.
TARGETS = ("atmosphere", "surface", "instrument")

#: Targets whose rows live in eta and are interpolated onto scene positions.
#: `instrument` is deliberately absent -- see TARGETS.
ETA_TARGETS = ("atmosphere", "surface")


def _row_interp1d(positions, values, kind: str, axis: int = -1):
    """One row's own `scipy.interpolate.interp1d`, `kind`-agnostic, clamped
    at the ends (matches `np.interp`'s own behaviour there, unlike
    `interp1d`'s default of raising outside the data range). Shared by
    :meth:`StateSpec.interp_to` and :meth:`StateSpec.interp_weights` so the
    two can never disagree about what a given `kind` does -- the weights
    method calls this on the identity matrix instead of real values, not on
    a separately-derived formula.
    """
    values = np.asarray(values)
    lo = values[0] if axis == -1 else values[0, ...]
    hi = values[-1] if axis == -1 else values[-1, ...]
    return interp1d(positions, values, kind=kind, axis=axis,
                    bounds_error=False, fill_value=(lo, hi))


@dataclass
class SubBinAnomaly:
    """A row's OPT-IN higher-resolution reference profile `g`, riding
    additively on top of the plain piecewise-linear bin interpolant
    (2026-08-28; see `StateSpec.interp_to`'s own docstring for the exact
    formula and why it is additive, not multiplicative).

    `g_at_centers` (`g_fn` evaluated once at this row's own bin `positions`,
    precomputed at construction, not per call) is what makes the anomaly
    correction vanish exactly wherever `g` is itself piecewise-linear on
    this same grid -- the property this whole mechanism exists for.

    `g_positions`/`g_cov` are optional and only needed to propagate `g`'s
    OWN uncertainty into the retrieved posterior (`gauss_newton_state`'s
    `g_cov` parameter) -- `g_cov=None` (default) means "no uncertainty
    machinery for this row at all", a strict no-op. `Wg_at_centers` (this
    row's bin centers expressed as `g_positions`' own `interp_weights`
    matrix) is precomputed alongside `g_positions` since it's needed by
    `jacobians._g_anomaly_sensitivity` and never depends on the retrieved
    state.
    """

    g_fn: Callable
    g_at_centers: np.ndarray
    g_positions: np.ndarray | None = None
    g_cov: np.ndarray | None = None
    Wg_at_centers: np.ndarray | None = None


@dataclass
class ParamSpec:
    """One state-vector element: where it lives, its prior, and whether it
    is currently being retrieved."""

    name: str
    positions: np.ndarray          # eta bin centres for this parameter
    prior: np.ndarray              # prior value at each position
    sigma: float                   # prior 1-sigma (in the parameter's own units)
    corr_length: float = 0.05      # correlation length in eta ("exponential" prior only)
    free: bool = True              # False -> frozen at `prior`, contributes no elements
    kind: str = "scale"            # "scale" (multiplies prior), "absolute", or "log" (value = prior * exp(xi), 2026-09-27)
    prior_form: str = "exponential"  # "exponential" (default), "tikhonov", or "diagonal" (no spatial correlation)
    gamma: float = 3.0             # tikhonov: first-difference smoothness strength
    target: str = "atmosphere"     # where this row enters the forward model; see TARGETS
    state_interp: str | None = None  # this row's OWN interp1d kind override (2026-08-25);
                                     # None -> fall back to whatever the caller passes to
                                     # interp_to/interp_weights (today's behaviour,
                                     # unchanged for every row that never sets this). Lets
                                     # one row use "nearest" (a hard-edged feature, e.g. an
                                     # albedo patch boundary) while another shares the same
                                     # bin positions but stays "linear" (a smooth feature,
                                     # e.g. a CO2 hot spot) -- see StateSpec.interp_to/
                                     # interp_weights for the resolution rule.
    sub_bin_anomaly: SubBinAnomaly | None = None  # this row's opt-in additive
                                     # high-resolution reference profile (2026-08-28);
                                     # None (every row, until one opts in) is a
                                     # byte-identical no-op. See SubBinAnomaly.
    bounds: "tuple[float | None, float | None] | None" = None  # (2026-09-16)
                                     # physical range this row's own VALUE (post
                                     # `.apply()`, not the packed scale/absolute
                                     # state element) must stay within -- e.g.
                                     # albedo in [0, 1]. None (every row, until one
                                     # opts in) is a byte-identical no-op --
                                     # gauss_newton_state's own trial-step clip is
                                     # a no-op wherever bounds is None. See that
                                     # function's own docstring for why an
                                     # UNCLAMPED trial step is a real crash/hang
                                     # risk once a solver validates its own inputs
                                     # (found via XRTM: an invalid negative albedo
                                     # trial raised an exception type the XRTM
                                     # Python binding can't re-pickle across a
                                     # multiprocessing worker boundary, which
                                     # doesn't just crash -- it hangs the whole
                                     # pool silently).

    def __post_init__(self):
        self.positions = np.atleast_1d(np.asarray(self.positions, dtype=float))
        self.prior = np.atleast_1d(np.asarray(self.prior, dtype=float))
        if self.prior.size == 1 and self.positions.size > 1:
            self.prior = np.full(self.positions.size, float(self.prior[0]))
        if self.prior.shape != self.positions.shape:
            raise ValueError(f"{self.name}: prior {self.prior.shape} does not match "
                             f"positions {self.positions.shape}")
        if self.kind not in ("scale", "absolute", "log"):
            raise ValueError(f"{self.name}: kind must be 'scale', 'absolute' or 'log', got {self.kind!r}")
        if self.kind == "log" and np.any(self.prior <= 0):
            raise ValueError(f"{self.name}: kind='log' needs a positive prior everywhere")
        if self.target not in TARGETS:
            raise ValueError(f"{self.name}: target must be one of {TARGETS}, got {self.target!r}")

    @property
    def is_eta_positioned(self) -> bool:
        """True when this row's `positions` are along-slit eta, so it can be
        interpolated onto scene anchors. False for `instrument` rows."""
        return self.target in ETA_TARGETS

    @property
    def n(self) -> int:
        return int(self.positions.size)

    def x0(self) -> np.ndarray:
        """This row's own starting/identity vector: ones for a scale
        parameter, the prior itself for an absolute one."""
        if self.kind == "log":
            return np.zeros(self.n)             # xi = ln(value/prior): the prior is xi = 0
        return np.ones(self.n) if self.kind == "scale" else self.prior.copy()

    def apply(self, xi: np.ndarray) -> np.ndarray:
        """Parameter values at `positions` given this row's own sub-vector."""
        xi = np.asarray(xi, dtype=float)
        if self.kind == "log":
            return self.prior * np.exp(xi)      # positive by construction; sigma is in ln units (0.7 ~ a factor of 2)
        return self.prior * xi if self.kind == "scale" else xi

    def Sa_block(self) -> np.ndarray:
        """Prior COVARIANCE for this row alone ("exponential"/"diagonal" forms; "tikhonov" inverts
        its precision directly and has no closed-form covariance here)."""
        if self.prior_form == "diagonal":
            return self.sigma ** 2 * np.eye(self.n)
        d = np.abs(self.positions[:, None] - self.positions[None, :])
        return self.sigma ** 2 * np.exp(-d / max(self.corr_length, 1e-12))

    def Sa_inv_block(self) -> np.ndarray:
        """Prior PRECISION for this row alone.

        Two forms, and they are NOT interchangeable despite Sec.4.0 showing
        they belong to the same family:

        ``tikhonov`` (default) reproduces the original
        ``gauss_newton_regularized`` exactly:
        ``gamma*(L^T L) + I/sigma**2`` with ``L`` the first-difference
        operator. Distance is measured in BIN INDEX, so every adjacent pair
        couples equally regardless of eta separation, and the edge bins get
        the free/natural boundary condition (one neighbour instead of two)
        that Sec.9 measured -- an edge/centre marginal-std ratio of 1.014 at
        sigma=0.10, rising to 1.251 as sigma loosens.

        ``exponential`` builds the covariance ``sigma^2 exp(-|eta_i-eta_j|/
        corr_length)`` and inverts it. Distance is physical eta, so
        non-uniform bin spacing (which `pixel_density_bin_centers` always
        produces) is handled correctly, and sigma/corr_length are
        independent knobs. But inverting a stationary exponential covariance
        yields compensating corner terms, so it has NO edge weakening --
        a real behavioural difference at every window boundary, since
        production windows tile non-overlapping.

        Defaulted to ``tikhonov`` through 2026-08-17 for continuity with
        every result computed before then. As of the 2026-08-20 config
        consolidation, ``exponential`` (with per-row correlation lengths
        from `input/retrieval_defaults.yml`'s `correlation_length_eta`,
        e.g. ~10 km for `co2_ppm`) is the actual default -- this is also
        the prior form whose lack of edge-weakening produces the
        window-boundary overshoot/undershoot bias documented in
        docs/PROJECT_STATUS.md Sec.6.

        ``diagonal`` (2026-11-20, user: "a companion run of joint-block, no keystone, with no
        correlations" -- to isolate how much of the joint-block fit's accuracy comes from the
        prior's spatial coupling vs. from the data alone/shared anchors): `Sa_inv = I/sigma**2`
        exactly, for any n -- no off-diagonal prior term at all, not an approximation via a tiny
        corr_length. Matches the ``tikhonov`` n==1 special case (a single bin has no neighbour to
        couple with either way), so this is the correct comparison against the per-row (G=1) sweep
        at every tile width, not just width 1.
        """
        n = self.n
        if self.prior_form == "tikhonov":
            if n == 1:
                return np.eye(1) / self.sigma ** 2
            L = np.zeros((n - 1, n))
            for k in range(n - 1):
                L[k, k] = -1.0
                L[k, k + 1] = 1.0
            return self.gamma * (L.T @ L) + np.eye(n) / self.sigma ** 2
        if self.prior_form == "exponential":
            return np.linalg.inv(self.Sa_block())
        if self.prior_form == "diagonal":
            return np.eye(n) / self.sigma ** 2
        raise ValueError(f"{self.name}: unknown prior_form {self.prior_form!r} "
                         f"(expected 'tikhonov', 'exponential', or 'diagonal')")


class StateSpec:
    """An ordered collection of :class:`ParamSpec` rows, with packing that
    includes only the currently-free ones.

    Freezing a parameter shrinks the retrieved vector and leaves its value
    at the prior; unfreezing grows it back. No other code needs to know
    which rows are free.
    """

    def __init__(self, params):
        self.params = list(params)
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate parameter names: {names}")

    # -- freezing ---------------------------------------------------------
    def __getitem__(self, name: str) -> ParamSpec:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(f"{name!r} not in state ({[p.name for p in self.params]})")

    def freeze(self, *names: str) -> "StateSpec":
        for n in names:
            self[n].free = False
        return self

    def unfreeze(self, *names: str) -> "StateSpec":
        for n in names:
            self[n].free = True
        return self

    def set_free(self, **flags) -> "StateSpec":
        """`spec.set_free(co2_ppm=False, p_surface_hpa=True)`."""
        for n, v in flags.items():
            self[n].free = bool(v)
        return self

    @property
    def free_params(self):
        return [p for p in self.params if p.free]

    @property
    def free_names(self):
        return [p.name for p in self.free_params]

    @property
    def n_free(self) -> int:
        return sum(p.n for p in self.free_params)

    # -- packing ----------------------------------------------------------
    def x0(self) -> np.ndarray:
        """Starting vector over the free rows only."""
        blocks = [p.x0() for p in self.free_params]
        return np.concatenate(blocks) if blocks else np.zeros(0)

    def slices(self) -> dict:
        """`{name: slice}` into the packed vector, free rows only."""
        out, i = {}, 0
        for p in self.free_params:
            out[p.name] = slice(i, i + p.n)
            i += p.n
        return out

    def dx_scale(self) -> np.ndarray:
        """Per-element characteristic scale for the packed step vector, same
        length/order as :meth:`x0`/:meth:`slices` -- each free row's own
        ``sigma``, broadcast across that row's ``n`` elements.

        2026-09-17 (user, comparing single_scatter/XRTM convergence once
        `amplitude_aerosol`/`height_aerosol`/`thickness_aerosol` were all
        free): `gauss_newton_state`'s own ``np.linalg.norm(dx) < tol``
        convergence check used the RAW packed ``dx``, which mixes wildly
        different natural scales across rows in the SAME vector -- O(1)
        dimensionless multipliers for every `kind="scale"` row, but O(1e4)
        Pa for `height_aerosol`/`thickness_aerosol`, O(1) Kelvin for
        `t_offset_k`, O(1e-6) for `amplitude_aerosol` (all `kind=
        "absolute"`). A single unweighted L2 norm over that vector is
        dominated entirely by whichever row has the largest RAW magnitude
        -- with `height_aerosol`/`thickness_aerosol` free, `tol=1e-5`
        effectively demands THEIR OWN step shrink to ~1e-5 Pa (an absurd,
        physically meaningless precision) before the whole vector can
        pass, regardless of how converged every other row already is.
        Dividing `dx` by each row's own `sigma` before taking the norm
        converts the check to "how many prior-sigmas' worth of step
        remains" -- dimensionless and comparable across rows regardless
        of physical units -- the standard fix for a mixed-unit
        convergence criterion.

        **Any row added to the state vector in the future inherits this
        automatically** (`sigma` is already a required `ParamSpec` field),
        but a row given a badly-scaled `sigma` will silently reintroduce
        the same problem in a different form: too small makes that row's
        own `dx/sigma` ratio artificially huge (never looks converged even
        once it truly has), too large makes it artificially tiny (looks
        converged while barely having moved at all) -- see
        `scripts/gd_joint_block_retrieve.py`'s own `ROW_SIGMAS` docstring
        for exactly this failure mode discovered the same week. Choosing
        `sigma` is therefore not just a regularization-strength decision
        any more -- it is now ALSO the convergence criterion's own unit
        system, for every row, not only the ones that happen to look
        obviously mis-scaled.
        """
        blocks = [np.full(p.n, max(float(p.sigma), 1e-300)) for p in self.free_params]
        return np.concatenate(blocks) if blocks else np.zeros(0)

    def clip_trial(self, x_trial: np.ndarray) -> np.ndarray:
        """Clamp `x_trial` (a packed state vector, e.g. `x + dx_trial` from
        a GN/LM trial step) to every free row's own `ParamSpec.bounds`
        (2026-09-16) -- a no-op wherever `bounds` is `None`, which is every
        row until one opts in, so this is unconditionally safe to call.

        Clamps in PHYSICAL space (post `.apply()`), not the packed
        scale/absolute element directly -- a `kind="scale"` row's packed
        element is a MULTIPLIER on that row's own prior (e.g. albedo's
        physical value is `prior * xi`), so clamping the raw element to
        `[0, 1]` would be wrong wherever `prior != 1`. Converts
        physical-space bounds to per-element packed-space bounds via
        `.apply()`'s own inverse (`xi = physical / prior` for "scale",
        `xi = physical` for "absolute"), then clips once with
        `np.clip` -- cheap, no RT calls, called on every LM trial before
        `forward()` ever sees it (see `gauss_newton_state`'s own trial
        loop) so an invalid physical state (e.g. negative albedo) is never
        even constructed, let alone sent to a solver.
        """
        x_trial = np.asarray(x_trial, dtype=float).copy()
        i = 0
        for p in self.free_params:
            sl = slice(i, i + p.n)
            i += p.n
            if p.bounds is None:
                continue
            lo_phys, hi_phys = p.bounds
            xi = x_trial[sl]
            if p.kind == "log":
                lo_xi = -np.inf if not lo_phys else np.log(lo_phys / p.prior)
                hi_xi = np.inf if not hi_phys else np.log(hi_phys / p.prior)
                x_trial[sl] = np.clip(xi, lo_xi, hi_xi)
            elif p.kind == "scale":
                prior = np.where(p.prior != 0, p.prior, 1.0)
                lo_xi = -np.inf if lo_phys is None else lo_phys / prior
                hi_xi = np.inf if hi_phys is None else hi_phys / prior
                # prior<0 would flip the inequality direction; every row
                # that currently opts into bounds has a positive prior
                # (albedo, aerosol loading/width), so this is not handled --
                # would need per-element min/max(lo_xi, hi_xi) if it arose.
                x_trial[sl] = np.clip(xi, lo_xi, hi_xi)
            else:  # "absolute"
                lo_xi = -np.inf if lo_phys is None else lo_phys
                hi_xi = np.inf if hi_phys is None else hi_phys
                x_trial[sl] = np.clip(xi, lo_xi, hi_xi)
        return x_trial

    def unpack(self, x) -> dict:
        """`{name: values at that row's own positions}` for EVERY row --
        free rows from `x`, frozen rows from their prior."""
        x = np.asarray(x, dtype=float)
        if x.size != self.n_free:
            raise ValueError(f"expected {self.n_free} free elements, got {x.size}")
        sl = self.slices()
        return {p.name: (p.apply(x[sl[p.name]]) if p.free else p.apply(p.x0()))
                for p in self.params}

    def Sa_inv(self) -> np.ndarray:
        """Block-diagonal prior precision over the free rows only."""
        blocks = [p.Sa_inv_block() for p in self.free_params]
        if not blocks:
            return np.zeros((0, 0))
        n = sum(b.shape[0] for b in blocks)
        out, i = np.zeros((n, n)), 0
        for b in blocks:
            k = b.shape[0]
            out[i:i + k, i:i + k] = b
            i += k
        return out

    # -- consumption by a forward model -----------------------------------
    def rows_for(self, *targets):
        """The rows belonging to the given targets, in state order."""
        return [p for p in self.params if p.target in targets]

    def interp_to(self, etas, x, targets=ETA_TARGETS, state_interp: str = "linear") -> dict:
        """`{name: value}` interpolated onto `etas`, for the eta-positioned
        rows -- the state-space interpolation a forward model needs to build
        one atmosphere per anchor.

        `state_interp` names a `scipy.interpolate.interp1d` `kind` --
        `"linear"` (default, today's behaviour) or `"nearest"` (piecewise-
        constant: each anchor takes its single nearest row-position's own
        value, no blending). Any other `interp1d`-supported kind (e.g.
        `"quadratic"`, `"cubic"`) works too with no code change here -- see
        :func:`_row_interp1d`. This is the FALLBACK kind, used for any row
        whose own `ParamSpec.state_interp` is `None` (every row, until one
        opts in) -- a row with its own `state_interp` set always uses that
        instead, letting different rows share the same bin positions with
        genuinely different interpolation behaviour (2026-08-25).

        `instrument` rows are EXCLUDED by default and must be: their
        `positions` are not along-slit coordinates, so interpolating them
        against `etas` would be meaningless arithmetic on mismatched axes
        rather than a harmless no-op. Use :meth:`values_for` to read them.

        A row with `ParamSpec.sub_bin_anomaly` set (2026-08-28) additionally
        picks up `g`'s own deviation from ITS OWN plain interpolant on this
        row's positions: ``value(eta) = plain_interp(eta) + (g(eta) -
        plain_interp_of_g(eta))``. This vanishes identically (not just at
        the bin centers) whenever `g` is itself piecewise-linear on this
        row's grid -- the exact-reduction property the mechanism is built
        around -- and always leaves `value(bin_center_k) == bin_value_k`
        exactly, for any `g`, since both interpolants agree exactly at
        their own nodes. `None` (every row, until one opts in) is a
        byte-identical no-op.
        """
        etas = np.asarray(etas, dtype=float)
        vals = self.unpack(x)
        out = {}
        for p in self.params:
            if p.target not in targets:
                continue
            v = vals[p.name]
            kind = p.state_interp if p.state_interp is not None else state_interp
            plain = (np.full(etas.shape, v[0]) if p.n == 1
                     else _row_interp1d(p.positions, v, kind)(etas))
            sba = p.sub_bin_anomaly
            if sba is not None:
                g_at_etas = np.asarray(sba.g_fn(etas), dtype=float)
                g_plain = (np.full(etas.shape, sba.g_at_centers[0]) if p.n == 1
                          else _row_interp1d(p.positions, sba.g_at_centers, kind)(etas))
                plain = plain + (g_at_etas - g_plain)
            out[p.name] = plain
        return out

    def values_for(self, x, *targets) -> dict:
        """`{name: values at that row's own positions}`, uninterpolated.

        The read path for `instrument` rows, whose positions are not eta.
        """
        vals = self.unpack(x)
        return {p.name: vals[p.name] for p in self.params if p.target in targets}

    def interp_weights(self, etas, name, state_interp: str = "linear") -> np.ndarray:
        """`(len(etas), n)` matrix `W` with `W[g, k] = d(param at etas[g]) /
        d(this row's value at position k)`.

        The interpolation operator written out as a matrix, built by
        interpolating the basis vectors (the `n x n` identity, one column per
        position) in a single vectorized `interp1d` call rather than
        rederiving each kind's own weight formula -- so it cannot drift from
        what :meth:`interp_to` actually does, including at and beyond the end
        points (clamped, not extrapolated, matching `interp_to`), and
        including non-local kinds: `interp1d` is linear in its `y` data for
        any fixed `kind`, so interpolating the identity matrix always gives
        the exact weight matrix, whether that kind's support is 2 points
        (linear/nearest) or the whole row (a spline).

        This is the whole chain rule from a row's own elements to the anchor
        values a forward model sees. Combined with `d(value)/dx = prior` for
        `kind="scale"`, it gives `d(param at anchor g)/dx_k` exactly.

        `state_interp` is the FALLBACK kind, overridden by this row's own
        `ParamSpec.state_interp` when set -- same resolution rule as
        `interp_to`, so the two can never disagree about which kind is
        actually in effect for a given row.

        Deliberately UNAFFECTED by `ParamSpec.sub_bin_anomaly` (2026-08-28):
        that mechanism adds `g(eta) - plain_interp_of_g(eta)`, a term that
        depends only on `g` and this row's own fixed positions, never on
        the retrieved bin values themselves -- so `d(value)/d(bin_value_k)`
        is exactly this same `W` whether or not a row has an anomaly set.
        `jacobians.linearize`'s state Jacobian `K` needs no change either,
        for the same reason.
        """
        p = self[name]
        etas = np.asarray(etas, dtype=float)
        if p.n == 1:
            return np.ones((etas.size, 1))
        kind = p.state_interp if p.state_interp is not None else state_interp
        basis = np.eye(p.n)
        return _row_interp1d(p.positions, basis, kind, axis=0)(etas)

    def cov_for(self, name: str, S_ret_scale: np.ndarray, x=None) -> np.ndarray:
        """One row's own ``(n, n)`` posterior covariance sub-matrix, in
        physical units -- sliced out of `gauss_newton_state(...,
        return_cov=True)`'s own ``S_ret_scale`` (packed over ALL free
        rows, in scale units -- see `slices()`) and converted with this
        row's own `prior`: ``kind="scale"`` -> ``Cov_phys[i,j] =
        prior[i]*prior[j]*S_ret_scale[i,j]`` (the delta-method Jacobian of
        ``value = prior * x`` is just `prior` itself, elementwise);
        ``kind="absolute"`` -> already physical, no conversion.

        A frozen row has no posterior uncertainty by construction (it
        never moved from its prior, `Sa`/`Sy` were never consulted for
        it) -- returns a zero matrix of the right shape rather than
        raising, so callers iterating over every row (frozen and free
        alike, e.g. building a full snapshot) don't need to special-case
        frozen ones.
        """
        p = self[name]
        if not p.free:
            return np.zeros((p.n, p.n))
        sl = self.slices()[name]
        block = np.asarray(S_ret_scale, dtype=float)[sl, sl]
        if p.kind == "scale":
            return block * np.outer(p.prior, p.prior)
        if p.kind == "log":                 # delta method: d value/d xi = value; needs the retrieved xi (falls back to the prior)
            v = p.prior * (np.exp(np.asarray(x, dtype=float)[sl]) if x is not None else 1.0)
            return block * np.outer(v, v)
        return block

    def project_cov(self, etas, name: str, S_ret_scale: np.ndarray,
                    state_interp: str = "linear") -> np.ndarray:
        """This row's posterior covariance projected onto arbitrary eta
        positions, through the SAME linear interpolation `interp_to`/
        `interp_weights` use for the point estimate: ``Var(x_hat(eta)) =
        W @ Cov_row @ W.T`` -- exact, not an approximation, since
        `interp_to` is itself exactly ``value = W @ row_values`` for a
        fixed `state_interp` kind (see `interp_weights`'s own docstring).

        Returns the FULL ``(len(etas), len(etas))`` covariance, including
        off-diagonal terms between the query points -- e.g. needed to
        propagate uncertainty correctly through a further downstream
        linear combination (a window-boundary blend, say). Take
        ``.diagonal()`` for just the per-point variance.
        """
        W = self.interp_weights(etas, name, state_interp)
        cov_row = self.cov_for(name, S_ret_scale)
        return W @ cov_row @ W.T

    def snapshot(self, x, **extra) -> dict:
        """A complete, self-describing record of this solve's state vector.

        Standing project rule: every run saves the ENTIRE state vector and
        all residuals, not just the quantity of interest. That includes the
        FROZEN rows -- "what was held fixed, and at what value" is exactly
        what is needed to interpret a result months later, and it is not
        recoverable from the free rows alone. It is also what makes two runs
        with different free/frozen splits comparable at all.

        Every row records its positions, prior, retrieved values, whether it
        was free, its kind, and its prior sigma/correlation length, so the
        record reproduces the solve without reference to the code that
        produced it.
        """
        x = np.asarray(x, dtype=float)
        vals = self.unpack(x)
        return dict(
            params={p.name: dict(positions=p.positions.copy(), prior=p.prior.copy(),
                                 values=vals[p.name].copy(), free=bool(p.free),
                                 kind=p.kind, sigma=float(p.sigma),
                                 corr_length=float(p.corr_length))
                    for p in self.params},
            x=x.copy(), free_names=list(self.free_names), n_free=int(self.n_free),
            slices={k: (v.start, v.stop) for k, v in self.slices().items()},
            **extra)

    def __repr__(self) -> str:
        rows = ", ".join(f"{p.name}[{p.n}]{'' if p.free else ' FROZEN'}" for p in self.params)
        return f"StateSpec({rows}; n_free={self.n_free})"


def albedo_positions_for(bin_centers, density: int = 3) -> np.ndarray:
    """A denser bin grid for the surface rows, spanning the same eta range.

    Surface albedo is the one state row whose truth structure is SHORTER
    than the gas features (`DEFAULT_CORR_LENGTH_ETA["albedo"]` ~ 30 km,
    against 100-500 km for the gases and surface pressure), so sharing the
    gas grid would under-resolve it by construction. `density` bins per gas
    bin, uniformly spaced across the same span -- uniform rather than
    pixel-density-weighted, because albedo structure is a property of the
    GROUND, with no reason to cluster where the detector's own keystone
    happens to put more pixels.

    Note this raises the free-element count: `density=3` on a 31-bin window
    adds 91 albedo elements to 31 CO2 ones. That is the honest cost of
    resolving a short-correlation-length quantity, but it is worth knowing
    before freeing albedo on a wide window.
    """
    bc = np.atleast_1d(np.asarray(bin_centers, dtype=float))
    if bc.size == 1 or density <= 1:
        return bc.copy()
    return np.linspace(bc.min(), bc.max(), (bc.size - 1) * int(density) + 1)


def information_weighted_bin_centers(eta_lo: float, eta_hi: float, G: int,
                                     weight_fn, n_grid: int = 2000) -> np.ndarray:
    """`G` bin centers between `eta_lo`/`eta_hi`, at equal quantiles of
    `weight_fn`'s own cumulative density -- the same equal-population
    placement principle `gd_joint_block_diagnostics.pixel_density_bin_
    centers` uses for raw pixel density, generalized to an arbitrary
    weight FUNCTION instead of a sample array (2026-08-25).

    `pixel_density_bin_centers` calls `np.quantile` directly on real pixel
    eta samples -- correct there because "one sample = one unit of desired
    density" already holds. `np.quantile` has no weight argument, so a
    density *function* (rather than samples already drawn proportional to
    it) needs its own inverse-CDF construction: evaluate `weight_fn` on a
    fine grid, build its empirical CDF, then invert (interpolate) at `G`
    equally-spaced quantile levels. A constant `weight_fn` reproduces a
    uniform grid; this deliberately does NOT reproduce `pixel_density_bin_
    centers` bit-for-bit even when fed something proportional to pixel
    density, since it is quantizing a continuous density estimate, not
    resampling the original discrete pixels.

    `ParamSpec.positions` (and everything downstream -- `Sa_block`/`Sa_inv_
    block`, `interp_weights`/`_row_interp1d`) already handles arbitrary
    irregular positions under the `exponential` prior form (today's
    default), so bins placed this way need no other change to use.
    """
    eta_grid = np.linspace(float(eta_lo), float(eta_hi), int(n_grid))
    w = np.maximum(np.asarray(weight_fn(eta_grid), dtype=float), 1e-12)
    cdf = np.cumsum(w)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    return np.interp(np.linspace(0.0, 1.0, int(G)), cdf, eta_grid)


def combined_information_weighted_bin_centers(eta_lo: float, eta_hi: float, G: int,
                                               weight_fns: dict, n_grid: int = 2000) -> np.ndarray:
    """`G` bin centers shared across every row named in `weight_fns`,
    placed by the ELEMENTWISE MAX across their own individual weight
    functions (2026-08-25) -- the shared grid refines wherever ANY row
    wants it (a CO2 hot spot here, an albedo patch boundary there),
    instead of one row's own need being diluted by averaging with a row
    that doesn't care about that location. `weight_fns` values are only
    used for their VALUES, not their keys -- the dict is keyed by row name
    purely so a caller's own weight-function collection stays
    self-documenting at the call site (e.g. `{"albedo": als.albedo_info_
    density, "co2_ppm": some_hotspot_proxy}`).

    Thin wrapper around `information_weighted_bin_centers` -- no duplicated
    inverse-CDF logic, this only builds its `weight_fn` argument.
    """
    def combined(eta):
        return np.maximum.reduce([np.asarray(fn(eta), dtype=float) for fn in weight_fns.values()])
    return information_weighted_bin_centers(eta_lo, eta_hi, G, combined, n_grid=n_grid)


def pixel_density_bin_centers(eta_flat, G):
    """Bin centers placed at evenly-spaced quantiles of the ACTUAL
    per-pixel eta distribution in a window (`eta_flat` = every real
    (row, col) pixel's own true eta, not a per-row proxy) -- so bin
    density (bins per unit eta) scales with the ACTUAL density of real
    pixels in eta, which is higher wherever keystone is large (more rows'
    column ranges overlap a given eta interval there), instead of being
    constant across the window. Supersedes an earlier version that used
    `rows_crossed` as an indirect per-row density proxy, routed through
    each row's own center-column eta -- that required an extra floor to
    handle a near-null row's real internal wiggle (`rows_crossed`'s
    endpoint-difference definition reads ~0 there despite real spread),
    and only approximated what's already directly available here:
    `np.quantile` on the real per-pixel data, no proxy or floor needed.

    Originally developed in `scripts/gd_joint_block_diagnostics.py`
    (2026-08-xx, comparing this against a uniform `np.linspace` grid);
    moved here (2026-09-09) once `gd_joint_block_retrieve.py` adopted it
    as its own default bin placement -- diagnostics.py's own comparison
    now imports it from here too, alongside `state_spec_from_scene`,
    avoiding a script-to-script import cycle."""
    return np.quantile(eta_flat, np.linspace(0.0, 1.0, G))


def state_spec_from_scene(bin_centers, fields=None, free=("co2_ppm",),
                          sigmas=None, corr_length=None, kinds=None,
                          prior_form="exponential", gamma=3.0,
                          band_label=None, surface_positions=None,
                          surface_density: int = 3, uniform: bool = False,
                          prior_anchor_density: float | None = None,
                          surface_fields=None,
                          row_state_interp: dict | None = None,
                          row_sub_bin_anomaly: dict | None = None,
                          row_positions: dict | None = None,
                          row_bounds: dict | None = None) -> StateSpec:
    """Build a :class:`StateSpec` whose priors are the truth scene's own
    values at `bin_centers` -- the joint block's existing "local-truth
    nuisance idealization", but now with every quantity present as a real,
    unfreezable row instead of being pinned invisibly inside the forward
    model.

    `free` names the rows that start free; everything else starts frozen, so
    the default `free=("co2_ppm",)` reproduces today's CO2-only retrieval
    exactly while making the other four one flag away from being retrieved.

    `corr_length` may be a float (applied to every row), a dict keyed by row
    name, or None (the default) to use :data:`DEFAULT_CORR_LENGTH_ETA` --
    each row's own physical scale. Passing a single float is what the
    original bin-index prior effectively did and is usually NOT what you
    want, since surface pressure and a CO2 hot spot do not share a scale.

    `band_label` (a `SpectralWindow.label`, e.g. "CO2_strong") adds the
    `surface`-target rows from `surface_fields` (default `along_slit_scene.
    SURFACE_FIELDS`, i.e. the exact truth -- pass `along_slit_scene.
    SURFACE_PRIOR_FIELD_SETS[key]` for an imperfect surface prior, the same
    way `fields` selects an imperfect atmosphere prior via `PRIOR_FIELD_SETS`;
    added 2026-08-25, previously hardcoded to `SURFACE_FIELDS`). Omitting
    `band_label` reproduces the pre-2026-08-18 atmosphere-only state
    exactly, so every existing caller is unaffected.

    Surface rows now share `bin_centers` -- the SAME positions the
    atmosphere rows use -- by default (changed 2026-08-25; was `albedo_
    positions_for(bin_centers, surface_density)`, a separate, uniformly
    3x-denser grid). Pass `surface_positions` explicitly for a genuinely
    different grid (an information-weighted one via `joint_state.
    information_weighted_bin_centers`/`combined_information_weighted_bin_
    centers`, or the old flat-oversampling behaviour via `albedo_positions_
    for(bin_centers, surface_density)` computed by the caller) -- `surface_
    density` itself is now IGNORED unless the caller uses it to build that
    override. This is a real, deliberate behaviour change for any caller
    that frees a surface row and does NOT pass `surface_positions`
    (`scripts/gd_joint_block_retrieve.py`'s own production path
    included) -- previously-banked results with a free albedo row
    (`docs/PROJECT_STATUS.md` Sec.7) used the old separate-grid behaviour
    and are unaffected (already saved), but a fresh rerun of the same
    command will now place albedo on the shared grid instead.

    `row_state_interp` (default None) sets `ParamSpec.state_interp` on
    matching rows at construction time -- e.g. `{"albedo": "nearest"}`
    lets one row use piecewise-constant interpolation on the SAME shared
    grid another row (still `None`, falling back to whatever `state_interp`
    the solve itself is called with) interpolates linearly. See `StateSpec.
    interp_to`/`interp_weights`'s own docstrings for the resolution rule.

    `row_sub_bin_anomaly` (default None, 2026-08-28) sets `ParamSpec.
    sub_bin_anomaly` on matching rows at construction time -- a per-row
    dict `{"g_fn": callable, "g_positions": array (optional), "g_cov":
    array (optional)}`. `g_fn(eta_array) -> values` is a higher-resolution
    reference profile that rides ADDITIVELY on top of this row's own plain
    interpolant (see `StateSpec.interp_to`'s docstring for the exact
    formula); `g_positions`/`g_cov` are only needed to propagate `g`'s own
    uncertainty into the posterior via `gauss_newton_state`'s `g_cov`
    parameter, and are `None` by default (no uncertainty machinery at
    all, not "zero uncertainty").

    `row_positions` (default None, 2026-09-05) generalizes what
    `surface_positions` has always done for the single surface/albedo
    row to ANY row, atmosphere included: a per-row dict `{name:
    positions_array}` overriding that row's own `bin_centers` (or, for
    a surface row, whatever `surface_positions` would otherwise give
    it). Every OTHER row not named in the dict is unaffected. This is
    what lets a caller freeze e.g. `ch4_ppb` on a finer ANCHOR grid than
    `co2_ppm`'s own `bin_centers`, the atmosphere-row analogue of
    `--surface-positions anchor` (2026-09-05, testing whether frozen-row
    representability gaps for the OTHER atmosphere rows, not just
    albedo, explain a residual error `--surface-positions anchor` alone
    didn't close -- see docs/PROJECT_STATUS.md's own record of that
    investigation).

    `uniform=True` evaluates every field at a single fixed position
    (`x_km=0.0`, matching `along_slit_scene.atmosphere_at(0.0)`'s own
    convention for "the" center atmosphere) instead of each bin's own
    `x_km`, so every bin gets the SAME prior -- the correct state-side
    counterpart to a truth scene whose composition genuinely does not vary
    along the slit (`--uniform` / `--barcode` on
    `gd_joint_block_retrieve.py`).

    Found 2026-08-19: before this parameter existed, nothing in this
    function read `uniform` at all -- the sweep script's own `--uniform`
    flag only reached a `prior_atms`/`prior_co2_ppm_bins` pair that fed
    NOTHING (`state_spec_from_scene` was always called with no `uniform`
    argument), so every StateSpec-era `--uniform` run was silently
    regularized toward the real, non-uniform along-slit truth while
    rendering a genuinely flat detector image -- exactly the kind of
    prior/truth mismatch a `--uniform` run exists to rule out. Confirmed
    directly: `state_spec_from_scene(bc, free=('co2_ppm',))` at six
    different bin centres returned six different priors before this fix.

    `prior_anchor_density` (default None) controls the RESOLUTION at which
    `fields` gets sampled to build the prior, independent of `fields` itself
    -- a way to study sensitivity to prior quality directly. None (the
    default) reproduces today's exact mechanism: every bin's prior is `fn`
    evaluated at that bin's own position. Any float instead builds the prior
    from `round(prior_anchor_density * len(positions))` anchor points spread
    evenly across `positions`' own span, sampling `fields` only there and
    linearly interpolating onto the actual bin positions -- 1.0 lands on
    exactly `len(positions)` anchors and is special-cased to reuse
    `positions` itself, so it reproduces the default exactly ("just bin
    centers"); <1.0 is a coarser prior that smooths away sub-anchor-spacing
    structure (hot spots included, even if `fields` is the exact truth);
    >1.0 oversamples, giving the prior more along-slit structure than one
    value per bin would on its own. Ignored when `uniform=True` (that
    already collapses every bin to a single shared sample).
    """
    from . import along_slit_scene as als

    fields = als.STATE_FIELDS if fields is None else fields
    surface_fields = als.SURFACE_FIELDS if surface_fields is None else surface_fields
    bin_centers = np.atleast_1d(np.asarray(bin_centers, dtype=float))
    default_sigma = {"co2_ppm": 0.10, "ch4_ppb": 0.10, "co_ppb": 0.20,
                     "h2o_surface_vmr": 0.25, "p_surface_hpa": 0.02,
                     "albedo": 0.20}
    sigmas = {**default_sigma, **(sigmas or {})}
    kinds = kinds or {}

    def _corr_for(name, cl):
        if cl is None:
            return DEFAULT_CORR_LENGTH_ETA.get(name, 0.05)
        if isinstance(cl, dict):
            return cl.get(name, DEFAULT_CORR_LENGTH_ETA.get(name, 0.05))
        return cl

    def _row(name, fn, positions, target):
        def _eval(xk):
            return fn(xk, band_label) if target == "surface" else fn(xk)

        if uniform:
            # every bin gets x_km=0.0 -- prior_anchor_density is moot, this
            # already collapses every bin to one shared sample
            prior = _eval(np.zeros_like(positions))
        elif prior_anchor_density is None:
            # today's exact mechanism: fn evaluated at each bin's own position
            prior = _eval(positions * als.SLIT_HALF_KM)
        else:
            n_anchor = max(2, int(round(prior_anchor_density * len(positions))))
            # density landing on exactly len(positions) anchors reuses
            # `positions` itself (not a uniform re-grid of the same span),
            # so it reproduces the exact-mechanism prior bit-for-bit
            anchor_pos = (positions if n_anchor == len(positions)
                         else np.linspace(positions.min(), positions.max(), n_anchor))
            anchor_vals = _eval(anchor_pos * als.SLIT_HALF_KM)
            prior = np.interp(positions, anchor_pos, anchor_vals)

        row_kind = (row_state_interp or {}).get(name)
        anomaly_opts = (row_sub_bin_anomaly or {}).get(name)
        anomaly = None
        if anomaly_opts is not None:
            opts = dict(anomaly_opts)
            g_cov = opts.pop("g_cov", None)
            g_fn = opts["g_fn"]
            g_positions = opts.get("g_positions")
            g_at_centers = np.asarray(g_fn(positions), dtype=float)
            Wg_at_centers = None
            if g_positions is not None:
                g_positions = np.asarray(g_positions, dtype=float)
                g_throwaway = ParamSpec(name="_gpos", positions=g_positions,
                                        prior=g_positions, sigma=1.0, free=True, kind="scale")
                Wg_at_centers = StateSpec([g_throwaway]).interp_weights(
                    positions, "_gpos", row_kind or "linear")
            anomaly = SubBinAnomaly(g_fn=g_fn, g_at_centers=g_at_centers,
                                    g_positions=g_positions, g_cov=g_cov,
                                    Wg_at_centers=Wg_at_centers)

        return ParamSpec(name=name, positions=positions,
                         prior=np.asarray(prior, dtype=float),
                         sigma=float(sigmas.get(name, 0.10)),
                         corr_length=float(_corr_for(name, corr_length)),
                         free=(name in free), kind=kinds.get(name, "scale"),
                         prior_form=prior_form, gamma=float(gamma), target=target,
                         state_interp=row_kind, sub_bin_anomaly=anomaly,
                         bounds=(row_bounds or {}).get(name))

    _row_positions = row_positions or {}
    rows = [_row(name, fn,
                (bin_centers if name not in _row_positions
                 else np.atleast_1d(np.asarray(_row_positions[name], dtype=float))),
                "atmosphere")
           for name, fn in fields.items()]
    if band_label is not None:
        # Shared grid by default (2026-08-25) -- surface rows use the SAME
        # bin_centers atmosphere rows use, unless surface_positions is
        # explicitly given. See this function's own docstring for why this
        # is a deliberate behaviour change, not an oversight.
        #
        # 2026-09-12 (user: "[tau_aerosol/height_aerosol's] behavior is
        # much more like that of a gas than the surface -- correlation
        # length scales... are much more like trace gases"): this used to
        # resolve ONE shared `pos` for every `surface_fields` row at once,
        # keyed off checking `"albedo" in row_positions` specifically --
        # `row_positions`'s own docstring promises a per-row override for
        # "ANY row, atmosphere included", but surface rows never actually
        # got that per-row treatment, unlike the atmosphere-rows loop just
        # above. That mattered once aerosol entered the state: tau_aerosol
        # (~100km correlation length, input/retrieval_defaults.yml) and
        # height_aerosol (~500km) are both already parameterized as
        # broad-scale, gas-like rows -- matching or exceeding
        # h2o_surface_vmr/t_offset_k's own 500km, which sit on the coarse
        # bin_centers grid without controversy -- yet had no way to
        # independently escape albedo's own much shorter (~30km) grid.
        # Every surface row now resolves its OWN position independently,
        # exactly like atmosphere rows already do; albedo's existing
        # `surface_positions`-as-blanket-default behavior for any row NOT
        # named in `row_positions` is unchanged, so a caller passing only
        # `surface_positions` (no `row_positions`) sees no behavior change.
        default_surface_pos = (bin_centers if surface_positions is None
                               else np.atleast_1d(np.asarray(surface_positions, dtype=float)))
        rows += [_row(name, fn,
                     (default_surface_pos if name not in _row_positions
                      else np.atleast_1d(np.asarray(_row_positions[name], dtype=float))),
                     "surface")
                for name, fn in surface_fields.items()]
    return StateSpec(rows)


def gauss_newton_state(forward, y_true, spec: StateSpec, Sy_inv_diag,
                       step: float = 1e-3, max_iter: int = 15, tol: float = 1e-5,
                       label: str = "", verbose: bool = True, jacobian_fn=None,
                       return_cov: bool = False, return_avk: bool = False,
                       g_cov: dict | None = None,
                       lm_lambda0: float = 1e-3, lm_up: float = 10.0,
                       lm_down: float = 10.0, lm_max_tries: int = 12,
                       lm_reuse_lin: bool = False, lm_gain_ratio: bool = False,
                       diag: dict | None = None, lm_stop_pred_rel: float = 0.0,
                       progress: dict | None = None):
    """Regularized Gauss-Newton over whatever :class:`StateSpec` says is free.

    ``progress`` (2026-11-23): pass an empty dict and it always holds the latest accepted iterate -- ``x``, ``resid``
    (y - F(x)), ``it`` and ``objective`` -- updated at the start of every outer iteration and at exit, so a caller can
    still save the state and residuals if the solve raises part-way (e.g. a diverging keystone per-row fit).

    **Diagnostics (2026-09-26).** Pass an empty ``diag`` dict to have every outer iteration and every trial step recorded
    in it (nothing else changes; zero cost when ``None``). ``diag["iterations"]`` is a list with, per iteration: wall
    time in the linearization and in the trial evaluations, the damping at the start, one record per trial (``lam``, wall
    time, ``J_trial``, actual and predicted reduction of ``J``, gain ratio ``rho``, accepted), the objective split into
    data and prior terms, ``|dx/sigma|`` overall and per state row, and the residual rms; ``diag["totals"]`` has the number
    of linearizations / forward evaluations / rejected trials and the wall time in each. :func:`format_gn_diagnostics`
    renders it as a table (``gd_multiband_window.py --diagnostics`` prints it and saves it in the result).

    ``lm_stop_pred_rel`` (default 0 = off; ``--lm-fast`` sets 1e-5, i.e. a predicted gain below 0.001% of J, ~0.016 chi2 units at J~1600): stop, without spending any trial, when even the least
    damped step is predicted to lower the objective by less than ``lm_stop_pred_rel * J``. Found with the diagnostics: on a
    converged tile the last iteration spent 5 rejected linearizations (about half the solve) on steps whose true and predicted
    change were both at the rounding floor of ``J`` (rho ~ -0.4), because the |dx/sigma| test alone did not fire (there the least-damped step was predicted to gain 3e-6 of J = 1577, but the forward-model rounding noise in J is ~1e-6, so no trial could pass).

    **Two opt-in speedups (2026-09-26; both default False, so every earlier result is reproducible)** -- profiled on a
    4-band aerosol tile (one forward 184 s, one linearization 318 s, both dominated by XRTM), the log showed ~31
    forward evaluations over 15 iterations: (1) the damping ``lam`` sat at 0.001 every iteration, i.e. the first trial
    (lam/lm_down after the previous acceptance) was rejected and the second accepted, every time; (2) each accepted
    trial's forward was then recomputed inside the next linearization at the same ``x``.

    * ``lm_reuse_lin`` (needs ``jacobian_fn``): each trial is evaluated with ``jacobian_fn(x_trial)``, which returns the
      forward value AND the Jacobian, and on acceptance that ``(y, K, K_g)`` is kept for the next iteration instead of
      re-linearizing (also the initial ``forward(x0)`` becomes a linearization at ``x0``). A REJECTED trial then costs a
      linearization instead of a forward, so this pays off only when rejections are rare -- pair it with
      ``lm_gain_ratio``.
    * ``lm_gain_ratio``: damping update from the gain ratio rho = actual/predicted reduction (Nielsen 1999): on acceptance
      ``lam *= max(1/3, 1 - (2 rho - 1)^3)`` (``nu`` reset to 2); on rejection ``lam *= nu; nu *= 2``. Replaces the fixed
      ``/lm_down`` / ``*lm_up`` steps. Predicted reduction of ``J`` for the damped step is ``b.dx + lam dx.D.dx``.

    The generic counterpart of `gd_joint_block_retrieve.gauss_newton_
    regularized`, which hardwired a single flat CO2 vector and a
    `gamma*(L^T L) + I/sigma_abs**2` prior. Here the free parameters, their
    ordering, and the prior precision all come from `spec`, so freeing
    surface pressure or freezing CO2 is a flag rather than a code change.

    Rodgers form, unchanged:
        dx = (K^T Sy^-1 K + Sa^-1)^-1 (K^T Sy^-1 resid - Sa^-1 (x - x_a))

    `Sa_inv` is `spec.Sa_inv()` -- block diagonal, one exponential-correlation
    block per free row, each with its own sigma and correlation length in
    eta. JOINT_BLOCK_MIGRATION_PLAN.md Sec.4.0 showed the old two-constant
    form is an implicit, awkwardly parameterized special case of exactly
    this: there, the decorrelation length and the marginal prior std were
    both set jointly by the ratio (1/sigma_abs^2)/gamma and could only be
    recovered by inverting the matrix. Here they are independent, named, and
    in physical units.

    One finite-difference step serves every parameter because all rows use
    `kind="scale"`: each element is a multiplier on its own prior, so they
    are all O(1) regardless of whether the underlying quantity is 416 ppm or
    1013 hPa. A row switched to `kind="absolute"` would need its own step,
    which is why this asserts rather than silently mis-scaling.

    Passing `jacobian_fn` switches to ANALYTIC derivatives: a callable
    ``jacobian_fn(x) -> (y, K)``, normally
    `geocarb_gert.jacobians.linearize` bound to this window. It returns the
    forward value alongside the Jacobian, so an iteration costs one
    evaluation rather than ``n_free + 1``, and `forward` is then unused. The
    `kind="scale"` restriction is lifted in that mode, because analytic
    columns carry their own units and there is no shared step to mis-scale.

    ``return_cov=True`` additionally returns the posterior covariance
    ``S_ret = A^-1`` (Rodgers ``(K^T Sy^-1 K + Sa^-1)^-1``), evaluated once
    at ``A``'s own final-iteration value -- no extra forward/Jacobian
    evaluation, since ``A`` is already built for that last `np.linalg.
    solve`. This is the FULL covariance over every free element in `spec`'s
    own packed order (`spec.slices()`), in "scale" units (same units `x`
    itself is in) -- includes off-diagonal covariance between every pair of
    bins, both within one row (neighboring bins) and, when more than one
    row is free at once (e.g. co2_ppm + p_surface_hpa), across rows. Use
    `StateSpec.cov_for`/`StateSpec.project_cov` to slice out one row's own
    block, convert to physical units, and (optionally) project onto
    arbitrary eta positions through the same interpolation the point
    estimate itself uses.

    ``return_avk=True`` additionally returns the averaging kernel ``AVK =
    Gain @ K``, ``Gain = S_ret @ K^T @ Sy_inv`` -- both already available
    at the final iteration (``KtSyinv`` is reused, ``S_ret`` computed once
    regardless of ``return_cov``), so this is one extra matmul, not a
    second solve. ``AVK`` is ``(n_free, n_free)`` in the SAME packed order
    as the covariance (`spec.slices()`); row ``k`` is the linear
    combination of the TRUE state (at every other free element's own
    position) the retrieved element ``k`` actually reflects -- ``x_hat =
    AVK @ x_true + (I - AVK) @ x_a`` (Rodgers). A well-constrained element's
    row is close to a delta function at its own position (the retrieved
    value behaves like a genuine point estimate of truth there); a poorly
    -constrained one spreads across neighbors and the prior. ``trace(AVK)``
    is the degrees-of-freedom-for-signal for this whole solve -- the
    rigorous "how many independent pieces of information" answer, cheap to
    derive from the returned matrix rather than something this function
    computes itself, since a caller may want it per-row, for a row subset,
    or as the one whole-solve scalar.

    ``g_cov`` (paired with `jacobian_fn` -- only meaningful in analytic
    mode, since it consumes the `K_g` dict `jac.linearize` now returns as
    a third tuple element) propagates a `sub_bin_anomaly` reference
    function's OWN uncertainty into the retrieved posterior, Rodgers-style:
    ``S_g_total = sum over rows( Gain @ K_g[name] @ g_cov[name] @
    K_g[name].T @ Gain.T )``, ``Gain = S_ret @ KtSyinv`` (the same `Gain`
    `AVK` is already built from, reused rather than rebuilt). This is a
    SEPARATE output, never folded into `S_ret` -- `S_ret` stays exactly the
    noise-driven posterior covariance it always was, so a caller can see
    the two contributions apart. Default `None`: every row's `K_g` is
    empty (`jac.linearize` returns an empty dict for any row that never
    declared `sub_bin_anomaly.g_cov`), and passing `g_cov=None` (or an
    empty dict) skips the whole computation outright -- no extra matmuls,
    no shape/None-handling risk to `S_ret`/`AVK`, for every caller that
    never uses this feature. `g_cov[name]` must line up with `K_g[name]`'s
    own columns (`g_positions` for that row); the two are only checked
    for shape agreement, not for what `g_positions` values they came from.

    Levenberg-Marquardt damping (2026-09-02, investigate-g1-ad4-structural-
    divergence branch, NOT yet on main): the plain undamped ``x = x + dx``
    Newton step this used to take was verified (a live iteration trace on
    a real near-degenerate co2_ppm/p_surface_hpa window) to NOT converge --
    ``|dx|`` grew from 0.54 to 0.97 (scale units) over 15 iterations while
    ``rms_resid`` stayed flat at ~0.224-0.226 after the first step, so the
    reported "solution" was wherever `max_iter` happened to stop the walk,
    not a real stationary point -- see docs/PROJECT_STATUS.md Sec.13. Each
    outer iteration now solves the damped normal equations ``(A + lam *
    diag(A)) dx = b`` and only ACCEPTS the step if it actually decreases
    the full penalized objective ``J(x) = resid^T Sy_inv resid + (x-x_a)^T
    Sa_inv (x-x_a)`` (evaluated via one cheap `forward(x_trial)` call, no
    Jacobian needed for the trial) -- on acceptance `lam` shrinks by
    `lm_down` (trusting the local quadratic model more); on rejection
    `lam` grows by `lm_up` and the SAME `A`/`b` are retried with heavier
    damping, up to `lm_max_tries`, without recomputing the Jacobian. If no
    damping level improves `J` within `lm_max_tries`, the outer loop stops
    (a genuine local stationary point, not a `max_iter` cutoff). `lam` is
    NOT reset between outer iterations, so a well-behaved region lets it
    keep shrinking toward 0 (recovering the original undamped behavior)
    while a poorly-conditioned one keeps it large. `A`/`K` used for the
    returned `S_ret`/`avk` are always the UNDAMPED values at the final
    accepted point (`lam` only ever perturbs the trial step, never what's
    returned as the posterior covariance).

    Return shape depends on which of `return_cov`/`return_avk`/`g_cov` are
    set: ``x`` (neither cov flag), ``(x, S_ret)`` (cov only, unchanged from
    before this parameter existed), ``(x, AVK)`` (avk only), ``(x, S_ret,
    AVK)`` (both) -- and, whenever `g_cov` is given and nonempty, `S_g_
    total` is appended as the LAST element of whichever of those tuples
    would otherwise be returned (e.g. ``(x, S_ret, S_g_total)`` with only
    `return_cov`, ``(x, AVK, S_g_total)`` with only `return_avk`, ``(x,
    S_ret, AVK, S_g_total)`` with both). `g_cov` with neither `return_cov`
    nor `return_avk` still returns bare ``x`` -- `S_g_total` needs `S_ret`
    (via `Gain`), so requesting it without `return_cov`/`return_avk` is a
    no-op, not an implicit `return_cov=True`.
    """
    if jacobian_fn is None:
        for p in spec.free_params:
            if p.kind != "scale":
                raise NotImplementedError(
                    f"{p.name}: gauss_newton_state uses one shared finite-difference "
                    f"step, which assumes kind='scale' (elements are O(1) multipliers). "
                    f"kind='absolute' needs a per-row step -- pass jacobian_fn instead.")

    x = spec.x0()
    x_a = x.copy()
    n = x.size
    if n == 0:
        raise ValueError("no free parameters -- every row is frozen")
    Sa_inv = spec.Sa_inv()
    Sy_inv_diag = np.asarray(Sy_inv_diag, dtype=float)
    # `dx`/`dx_cheap` below are convergence-tested as dx/dxs (each element in
    # units of its own row's sigma), not raw dx -- see StateSpec.dx_scale's
    # own docstring for why: a raw mixed-unit norm is dominated by whichever
    # row has the largest natural physical scale (Pa-valued height_aerosol/
    # thickness_aerosol vs. O(1) scale-kind rows), making `tol` effectively
    # unreachable for large-scale rows regardless of true convergence.
    dxs = spec.dx_scale()

    def _objective(resid, x):
        dxp = x - x_a
        return float(np.sum(Sy_inv_diag * resid ** 2) + dxp @ Sa_inv @ dxp)

    import time as _time
    rec = diag is not None
    if rec:
        diag.clear()
        diag["iterations"] = []
        diag["totals"] = dict(n_lin=0, n_fwd=0, n_rejected=0, t_lin=0.0, t_fwd=0.0)
        diag["settings"] = dict(lm_reuse_lin=bool(lm_reuse_lin), lm_gain_ratio=bool(lm_gain_ratio), lm_lambda0=lm_lambda0,
                                lm_up=lm_up, lm_down=lm_down, max_iter=max_iter, tol=tol, n_free=int(n))
        try:
            _slices = spec.slices()
        except Exception:
            _slices = {}

    def _lin_call(xx):
        t0 = _time.time()
        out = jacobian_fn(xx)
        if rec:
            diag["totals"]["n_lin"] += 1
            diag["totals"]["t_lin"] += _time.time() - t0
        return out

    def _fwd_call(xx):
        t0 = _time.time()
        out = forward(xx)
        if rec:
            diag["totals"]["n_fwd"] += 1
            diag["totals"]["t_fwd"] += _time.time() - t0
        return out

    K_g_dict: dict = {}
    reuse = bool(lm_reuse_lin and jacobian_fn is not None)
    cache = None                      # (y0, K, K_g_dict) of the accepted x, when lm_reuse_lin
    _t_init = _time.time()
    if reuse:
        cache = _lin_call(x)
        y0 = cache[0]
    else:
        y0 = _fwd_call(x)
    if rec:
        diag["t_initial"] = _time.time() - _t_init
    resid = y_true - y0
    J_cur = _objective(resid, x)
    if progress is not None:
        progress.update(x=x.copy(), resid=np.array(resid, copy=True), it=-1, objective=J_cur)
    lam = lm_lambda0
    nu = 2.0
    for it in range(max_iter):
        t_it0 = _time.time()
        if rec:
            it_rec = dict(it=it, lam_start=lam, trials=[], t_lin=0.0, t_trials=0.0)
            diag["iterations"].append(it_rec)
            _tl0 = diag["totals"]["t_lin"]
        if jacobian_fn is not None:
            if cache is not None:
                y0, K, K_g_dict = cache
            else:
                y0, K, K_g_dict = _lin_call(x)
            cache = None
            resid = y_true - y0
            if progress is not None:
                progress.update(x=x.copy(), resid=np.array(resid, copy=True), it=it, objective=J_cur)
        else:
            y0 = _fwd_call(x)
            resid = y_true - y0
            K = np.empty((y0.size, n))
            for k in range(n):
                xp = x.copy()
                xp[k] += step
                K[:, k] = (_fwd_call(xp) - y0) / step
        if rec:
            it_rec["t_lin"] = diag["totals"]["t_lin"] - _tl0 if jacobian_fn is not None and not reuse else it_rec["t_lin"]
            dxp_ = x - x_a
            it_rec["J_data"] = float(np.sum(Sy_inv_diag * resid ** 2))
            it_rec["J_prior"] = float(dxp_ @ Sa_inv @ dxp_)
        KtSyinv = K.T * Sy_inv_diag[None, :]
        A = KtSyinv @ K + Sa_inv
        b = KtSyinv @ resid - Sa_inv @ (x - x_a)
        diagA = np.clip(np.diag(A), 1e-12, None)

        # Cheap early exit (2026-09-02, user: "why was each window taking
        # 1500-1700s"): the step at the SMALLEST (most trusting) damping
        # is the one most likely to move meaningfully; if even that is
        # already below `tol`, no larger lambda will find a bigger step
        # (larger lambda only shrinks the step further), so the full
        # lm_max_tries inner search -- each try costing one full
        # `forward(x_trial)` re-render, the dominant per-iteration cost --
        # is guaranteed wasted work chasing an already-converged point.
        # This is exactly what happened when a jac.linearize/forward
        # mismatch left a spurious, noise-level `b`: 12 full window
        # re-renders were burned finding nothing, on every window, before
        # this check existed. Checked via plain linalg.solve (cheap, no
        # forward() call) at `lam` unchanged from the last iteration (not
        # reset to `lm_lambda0`), so a genuinely well-behaved trajectory
        # is unaffected -- this only short-circuits when the cheapest
        # trial was ALREADY going to be tiny.
        dx_cheap = np.linalg.solve(A + lam * np.diag(diagA), b)
        pred_cheap = float(b @ dx_cheap + lam * (dx_cheap * diagA) @ dx_cheap)
        stop_step = np.linalg.norm(dx_cheap / dxs) < tol
        stop_pred = lm_stop_pred_rel > 0.0 and pred_cheap < lm_stop_pred_rel * abs(J_cur)
        if stop_step or stop_pred:
            stop_reason = ("step: |dx_cheap/sigma| < tol" if stop_step else
                           f"predicted gain {pred_cheap:.3g} < {lm_stop_pred_rel:g} * J ({lm_stop_pred_rel * abs(J_cur):.3g})")
            if rec:
                it_rec.update(accepted=False, tries=0, lam_end=lam, J=J_cur, t_iter=_time.time() - t_it0, converged_early=True,
                              stop_reason=stop_reason,
                              rms_resid=float(np.sqrt(np.mean(resid ** 2))), step_sigma=float(np.linalg.norm(dx_cheap / dxs)),
                              step_by_row={})
            if verbose:
                print(f"  [{label}] iter {it}: converged -- {stop_reason}; least-damped step "
                     f"|dx_cheap/sigma|={np.linalg.norm(dx_cheap / dxs):.3e} (raw |dx_cheap|={np.linalg.norm(dx_cheap):.3e}), "
                     f"tol {tol:g}; skipping the {lm_max_tries}-try inner search (no forward() calls spent)", flush=True)
            break

        accepted = False
        dx = np.zeros(n)
        n_tries = 0
        for _try in range(lm_max_tries):
            n_tries += 1
            A_damped = A + lam * np.diag(diagA)
            dx_trial = np.linalg.solve(A_damped, b)
            x_trial = spec.clip_trial(x + dx_trial)
            # 2026-09-16: clip_trial (StateSpec, above) clamps any row
            # that opted into ParamSpec.bounds (e.g. albedo in [0, 1]) to
            # its own physical range BEFORE forward() ever sees it --
            # found via XRTM: a negative-albedo trial raised an exception
            # type its Python binding can't re-pickle across a
            # multiprocessing worker boundary, which doesn't just crash,
            # it HANGS the whole pool silently (the worker's own error
            # never makes it back). A no-op for any row that doesn't set
            # bounds, so this is unconditionally safe.
            #
            # 2026-09-14 (c5/impprior_ws: a p_surface_hpa/height_aerosol
            # trial step landed outside AtmosphericProfile's own valid
            # range -- p_levels non-monotonic -- and crashed the whole
            # window's solve with an uncaught ValueError, discarding
            # every already-converged iteration). clip_trial only covers
            # rows that opted into explicit bounds -- p_surface_hpa/
            # height_aerosol haven't (their valid range depends on the
            # whole profile, not a fixed physical interval), so this
            # try/except stays as the general-purpose backstop for
            # whatever isn't (or can't be) bounded this way: reject an
            # invalid trial and damp harder, not propagate the exception.
            _tt0 = _time.time()
            try:
                if reuse:
                    trial_lin = _lin_call(x_trial)          # (y, K, K_g): the forward value AND the next Jacobian
                    resid_trial = y_true - trial_lin[0]
                else:
                    resid_trial = y_true - _fwd_call(x_trial)
            except ValueError:
                if rec:
                    it_rec["trials"].append(dict(lam=lam, t=_time.time() - _tt0, error="ValueError (invalid trial state)", accepted=False))
                    diag["totals"]["n_rejected"] += 1
                lam *= lm_up
                continue
            J_trial = _objective(resid_trial, x_trial)
            if rec:
                pred_ = float(b @ dx_trial + lam * (dx_trial * diagA) @ dx_trial)
                tr_ = dict(lam=lam, t=_time.time() - _tt0, J_trial=J_trial, actual=J_cur - J_trial, predicted=pred_,
                           rho=((J_cur - J_trial) / pred_ if pred_ > 0 else float("nan")), accepted=bool(J_trial < J_cur),
                           step_sigma=float(np.linalg.norm(dx_trial / dxs)))
                it_rec["trials"].append(tr_)
                it_rec["t_trials"] += tr_["t"]
                if not tr_["accepted"]:
                    diag["totals"]["n_rejected"] += 1
            if J_trial < J_cur:
                if lm_gain_ratio:
                    pred = float(b @ dx_trial + lam * (dx_trial * diagA) @ dx_trial)   # predicted reduction of J
                    rho = (J_cur - J_trial) / pred if pred > 0 else 1.0
                    lam = max(lam * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3), 1e-12)
                    nu = 2.0
                else:
                    lam = max(lam / lm_down, 1e-12)
                dx = dx_trial
                x, resid, J_cur = x_trial, resid_trial, J_trial
                if reuse:
                    cache = trial_lin
                accepted = True
                break
            if lm_gain_ratio:
                lam *= nu
                nu *= 2.0
            else:
                lam *= lm_up
        if verbose:
            rms = float(np.sqrt(np.mean(resid ** 2)))
            print(f"  [{label}] iter {it}: |dx/sigma|={np.linalg.norm(dx / dxs):.3e} "
                  f"(raw |dx|={np.linalg.norm(dx):.3e}) "
                  f"rms_resid={rms:.4g} J={J_cur:.6g} lam={lam:.3g} "
                  f"accepted={accepted} tries={n_tries}", flush=True)
        if rec:
            it_rec.update(accepted=accepted, tries=n_tries, lam_end=lam, J=J_cur, t_iter=_time.time() - t_it0,
                          rms_resid=float(np.sqrt(np.mean(resid ** 2))), step_sigma=float(np.linalg.norm(dx / dxs)),
                          step_by_row={nm: float(np.linalg.norm(dx[sl_] / dxs[sl_])) for nm, sl_ in _slices.items()} if _slices else {})
        if not accepted:
            # No damping level (up to lm_max_tries) improved the objective
            # -- a genuine stationary point (or numerical floor), not a
            # max_iter cutoff. K/A above are already the UNDAMPED values at
            # this (unchanged) x, exactly what the post-loop return block
            # below needs.
            break
        if np.linalg.norm(dx / dxs) < tol:
            # Recompute K/A undamped at the newly-accepted x for the
            # returned covariance/AVK, mirroring what the pre-LM code did
            # every iteration regardless of convergence.
            if jacobian_fn is not None:
                y0, K, K_g_dict = cache if cache is not None else jacobian_fn(x)
                resid = y_true - y0
            else:
                y0 = forward(x)
                resid = y_true - y0
                K = np.empty((y0.size, n))
                for k in range(n):
                    xp = x.copy()
                    xp[k] += step
                    K[:, k] = (forward(xp) - y0) / step
            KtSyinv = K.T * Sy_inv_diag[None, :]
            A = KtSyinv @ K + Sa_inv
            break
    if not (return_cov or return_avk):
        return x
    S_ret = np.linalg.inv(A)

    def _s_g_total():
        # Strict no-op: skipped outright (not computed-and-zeroed) unless
        # g_cov is given and nonempty, per the plan's own no-op guarantee.
        if not g_cov:
            return None
        Gain = S_ret @ KtSyinv
        total = np.zeros((n, n))
        for name, cov in g_cov.items():
            Kg = K_g_dict.get(name)
            if Kg is None or Kg.size == 0:
                continue
            GKg = Gain @ Kg
            total = total + GKg @ cov @ GKg.T
        return total

    if not return_avk:
        s_g_total = _s_g_total()
        return (x, S_ret) if s_g_total is None else (x, S_ret, s_g_total)
    avk = (S_ret @ KtSyinv) @ K
    s_g_total = _s_g_total()
    if return_cov:
        return (x, S_ret, avk) if s_g_total is None else (x, S_ret, avk, s_g_total)
    return (x, avk) if s_g_total is None else (x, avk, s_g_total)


def format_gn_diagnostics(diag: dict, top_rows: int = 3) -> str:
    """Render the ``diag`` dict filled by :func:`gauss_newton_state` as a per-iteration table plus totals."""
    lines = []
    st = diag.get("settings", {})
    lines.append(f"Gauss-Newton diagnostics: n_free {st.get('n_free')}, lm_reuse_lin={st.get('lm_reuse_lin')}, "
                 f"lm_gain_ratio={st.get('lm_gain_ratio')}, max_iter {st.get('max_iter')}, tol {st.get('tol')}")
    lines.append(f"{'it':>3} {'tries':>5} {'lam start':>10} {'lam end':>10} {'J':>10} {'dJ(acc)':>9} {'rho(acc)':>9} "
                 f"{'|dx/s|':>8} {'t_lin[s]':>9} {'t_trials[s]':>11}  largest step rows (|dx/sigma|)")
    J_prev = None
    for r in diag["iterations"]:
        acc = next((t for t in r["trials"] if t.get("accepted")), None)
        rows = ""
        if r.get("step_by_row"):
            top = sorted(r["step_by_row"].items(), key=lambda kv: -kv[1])[:top_rows]
            rows = ", ".join(f"{k} {v:.2f}" for k, v in top)
        lines.append(f"{r['it']:3d} {r.get('tries', len(r['trials'])):5d} {r['lam_start']:10.2e} {r.get('lam_end', float('nan')):10.2e} "
                     f"{r.get('J', float('nan')):10.2f} {(acc['actual'] if acc else 0.0):9.2f} {(acc['rho'] if acc else float('nan')):9.2f} "
                     f"{r.get('step_sigma', float('nan')):8.3f} {r['t_lin']:9.1f} {r['t_trials']:11.1f}  {rows}")
        for t in r["trials"]:
            if not t.get("accepted"):
                lines.append(f"      rejected trial: lam {t['lam']:.2e}, |dx/s| {t.get('step_sigma', float('nan')):.3f}, "
                             f"J_trial {t.get('J_trial', float('nan')):.2f}, actual dJ {t.get('actual', float('nan')):.2f} vs predicted "
                             f"{t.get('predicted', float('nan')):.2f} (rho {t.get('rho', float('nan')):.2f}), {t['t']:.0f} s"
                             + (f" [{t['error']}]" if t.get("error") else ""))
    for r in diag["iterations"]:
        if r.get("stop_reason"):
            lines.append(f"stopped at iteration {r['it']}: {r['stop_reason']}")
    tot = diag["totals"]
    wall = diag.get("t_initial", 0.0) + sum(r.get("t_iter", 0.0) for r in diag["iterations"])
    lines.append(f"totals: {len(diag['iterations'])} iterations, {tot['n_lin']} linearizations ({tot['t_lin']:.0f} s), "
                 f"{tot['n_fwd']} forward evaluations ({tot['t_fwd']:.0f} s), {tot['n_rejected']} rejected trials; "
                 f"solver wall time {wall:.0f} s (incl. {diag.get('t_initial', 0.0):.0f} s initial evaluation; linearization {100 * tot['t_lin'] / max(wall, 1e-9):.0f}%, "
                 f"forward {100 * tot['t_fwd'] / max(wall, 1e-9):.0f}%, other {100 * (wall - tot['t_lin'] - tot['t_fwd']) / max(wall, 1e-9):.0f}%)")
    return "\n".join(lines)


_RENDER_AT_ANCHORS_G: dict = {}


def _render_one_anchor(g):
    """Module-level (picklable, and populated via `fork` copy-on-write --
    same pattern `along_slit_scene._lookup_sample`/`_G_LOOKUP` already
    uses) so `render_at_anchors`' per-anchor RT calls can run in a real
    worker pool instead of a single-process Python loop. 2026-09-02
    (user): fixed after `render_at_anchors` shipped single-threaded while
    a 16-core interactive session sat mostly idle running it."""
    G = _RENDER_AT_ANCHORS_G
    names, surf_names = G["names"], G["surf_names"]
    atm_p = {n: float(G["atm_params"][n][g]) for n in names}
    if surf_names:
        return g, G["spectrum"](atm_p, {n: float(G["surf_params"][n][g]) for n in surf_names})
    return g, G["spectrum"](atm_p)


def default_pad_for_psf(spatial_psf_fwhm_px: float) -> int:
    """Padded-render margin [rows] that keeps `gd_render.
    predict_neighborhood`'s Gaussian PSF blur from being truncated at the
    window edges (2026-09-06, user: defocus experiments). The project's
    own default `pad=4` matches the nominal `spatial_psf_fwhm_px=1.5`
    (`predict_neighborhood`'s own docstring: pad should be "a few
    multiples of spatial_psf_fwhm_px") -- scale it proportionally so a
    wider PSF (e.g. simulating telescope defocus) gets a correspondingly
    wider padded region instead of silently reusing `pad=4` and clipping
    the kernel. Never returns less than 4 (today's default, for FWHM at
    or below nominal)."""
    return max(4, int(np.ceil(4 * spatial_psf_fwhm_px / 1.5)))


def render_at_anchors(fpa, rows_win, anchor_etas, atm_params, surf_params,
                      spectrum, wn_hires, ils, pad: int = 4, n_workers: int | None = None,
                      return_spectra: bool = False, spatial_psf_fwhm_px: float = 1.5):
    """THE one shared forward model (2026-09-02, user: "the forward model
    should be the same for generating any detector measured radiances") --
    every caller that turns along-slit state into a detector sub-image,
    truth generation included, goes through exactly this function. Given
    the PHYSICAL STATE already evaluated at each anchor (the only thing
    that ever differs between callers -- the retrieval's own state,
    interpolated from its free/frozen positions via `StateSpec.interp_to`
    for `build_forward_state` below; the raw continuous truth on a dense
    uniform grid for a "highest-resolution truth" render; the SAME
    resolution-matched fields the retrieval's own prior uses, on the
    retrieval's own anchor grid, for a "representative truth" render that
    the retrieval can reproduce exactly), it: (1) runs RT FRESH at every
    anchor (no interpolation of spectra, ever), (2) integrates each
    pixel's own real along-slit FOOTPRINT via
    :func:`geocarb_gert.focalplane.footprint_average_scene` (no nearest-
    point sampling, no spectral blend -- see that function's own
    docstring for why this is genuine quadrature over real samples, not
    interpolation).

    Parameters
    ----------
    anchor_etas : ndarray, shape (n_anchor,)
        η positions to run RT at. Need not be sorted (sorted internally,
        along with `atm_params`/`surf_params`).
    atm_params : dict[str, ndarray], each shape (n_anchor,)
        Physical atmosphere-row values AT each anchor already -- e.g.
        ``{"co2_ppm": array([...]), "p_surface_hpa": array([...]), ...}``,
        keyed exactly as :data:`along_slit_scene.STATE_FIELDS`. No
        interpolation happens in here; whatever the caller put in these
        arrays is what reaches RT, unmodified.
    surf_params : dict[str, ndarray], each shape (n_anchor,)
        Surface-row values (typically just ``{"albedo": array([...])}``),
        keyed as :data:`along_slit_scene.SURFACE_FIELDS`. Empty dict (not
        None) when there is no surface row -- `spectrum` is then called
        with one argument, matching `build_forward_state`'s own
        convention.
    spectrum : callable
        ``spectrum(atm_p: dict, surf_p: dict) -> hi-res radiance`` for one
        anchor's own physical state (typically
        :func:`gd_joint_block_retrieve._make_state_spectrum`'s
        return value) -- called with one argument when `surf_params` is
        empty, matching `build_forward_state`.
    n_workers : int, optional
        Anchors are embarrassingly parallel (each is an independent RT
        run) -- ``None`` (default) uses every available CPU
        (`gd_render.available_cpus()`, same convention `build_lookup_
        radiance` used); ``1`` forces the old single-process loop
        (useful inside an already-parallel caller, e.g. one worker per
        WINDOW, to avoid nested pools). A daemon multiprocessing worker
        can never itself spawn a pool (Python forbids it), so this is
        silently forced to 1 there regardless of what's passed --
        matching `build_lookup_radiance`'s own guard.
    spatial_psf_fwhm_px : float
        Along-slit (N/S) PSF FWHM [detector pixels] forwarded to
        :func:`gd_render.predict_neighborhood` (2026-09-06, user: plan
        defocus experiments -- a wider PSF simulates the telescope's focal-
        adjustment mechanism moving out of nominal focus; purely spatial,
        does not touch spectral resolution). Default 1.5 matches the real
        ground-test-measured value (`_GEOCARB_CFG.focal_plane.measured.
        spatial_psf_fwhm_px`) and every prior caller's behavior exactly.
        Callers rendering at a wider FWHM should also widen `pad`
        accordingly (`predict_neighborhood`'s own docstring: a few
        multiples of `spatial_psf_fwhm_px`) -- this function does not do
        that automatically, since `pad` also has to match the caller's own
        window-overlap/anchor-extension bookkeeping.

    Returns
    -------
    ndarray, shape (len(rows_win), 1024) -- or, if ``return_spectra=True``,
    ``(image, anchor_etas_sorted, spectra)`` so a caller can build its own
    additional view onto the SAME anchor spectra (e.g. a point-query
    radiance shim via `focalplane.footprint_average_scene` at a
    near-zero-width footprint) without a second, redundant RT pass.
    """
    import multiprocessing as mp
    from . import gd_render
    from .focalplane import footprint_average_scene

    anchor_etas = np.asarray(anchor_etas, dtype=float)
    order = np.argsort(anchor_etas)
    anchor_etas = anchor_etas[order]
    names = list(atm_params.keys())
    surf_names = list(surf_params.keys())
    n_anchor = anchor_etas.size

    if n_workers is None:
        n_workers = gd_render.available_cpus()
    if mp.current_process().daemon:
        n_workers = 1

    cache_S = [None] * n_anchor
    if n_workers <= 1:
        for g in range(n_anchor):
            atm_p = {n: float(np.asarray(atm_params[n])[order][g]) for n in names}
            cache_S[g] = (spectrum(atm_p, {n: float(np.asarray(surf_params[n])[order][g]) for n in surf_names})
                         if surf_names else spectrum(atm_p))
    else:
        _RENDER_AT_ANCHORS_G.update(dict(
            names=names, surf_names=surf_names, spectrum=spectrum,
            atm_params={n: np.asarray(atm_params[n])[order] for n in names},
            surf_params={n: np.asarray(surf_params[n])[order] for n in surf_names}))
        ctx = mp.get_context("fork")
        with ctx.Pool(min(n_workers, n_anchor)) as pool:
            for g, S in pool.imap_unordered(_render_one_anchor, range(n_anchor), chunksize=4):
                cache_S[g] = S

    # No eta_range check here (the strict-bounds version raises) -- this
    # window's own padded render rows (predict_neighborhood's own `pad`
    # rows beyond `rows_win`, for correct PSF-blur bleed) can fall up to
    # half a row outside `anchor_etas`' own finite coverage when the
    # caller's anchor-grid extension equals the render pad exactly. Those
    # padded rows are discarded from predict_neighborhood's own return
    # value, so a graceful clamp to the outermost anchor's own zone there
    # (instead of raising) costs nothing real -- every RETURNED row's own
    # footprint must be safely inside anchor_etas' coverage by construction
    # (the caller's own PAD/extension margin >= this `pad`).
    radiance = footprint_average_scene(anchor_etas, cache_S)
    image = gd_render.predict_neighborhood(fpa, rows_win, wn_hires, radiance,
                                           ils, pad=pad, footprint=True,
                                           spatial_psf_fwhm_px=spatial_psf_fwhm_px)
    if return_spectra:
        # `anchor_etas`/`cache_S` are already sorted (the `order` applied
        # above) -- a caller reusing these (e.g. a point-query radiance
        # shim built from the SAME anchor spectra, avoiding a second RT
        # pass) gets them in that same sorted order, matching what
        # `footprint_average_scene`/`nearest_bin_scene` themselves expect.
        return image, anchor_etas, cache_S
    return image


_BUILD_FORWARD_STATE_G: dict = {}


def _render_one_missing_anchor(g):
    """Module-level (picklable, fork-inherited -- same pattern as
    `_render_one_anchor`/`along_slit_scene._lookup_sample`) so
    `build_forward_state`'s own `forward()` can parallelize its
    CACHE-MISS anchors across a pool instead of a single-process loop.
    2026-09-02 (user): added after finding a single window's own
    single-threaded forward() calls (each potentially hundreds of
    anchors) were the actual cost driver behind 1500-1700s/window --
    designed to activate cleanly when windows themselves are distributed
    via SLURM job array (--task-id/--n-tasks, separate top-level
    processes) rather than an in-process window-level Pool (whose daemon
    workers cannot themselves spawn a nested pool -- this function's own
    caller already checks `mp.current_process().daemon` before ever
    creating a pool, so it safely no-ops back to the sequential loop
    there instead of erroring)."""
    G = _BUILD_FORWARD_STATE_G
    names, surf_names, vals = G["names"], G["surf_names"], G["vals"]
    atm_p = {n: float(vals[n][g]) for n in names}
    if surf_names:
        return g, G["spectrum"](atm_p, {n: float(vals[n][g]) for n in surf_names})
    return g, G["spectrum"](atm_p)


def build_forward_state(fpa, rows_win, scene_etas, spec: StateSpec, spectrum,
                        wn_hires, ils, pad: int = 4, state_interp: str = "linear",
                        n_workers: int | None = 1, min_parallel_anchors: int = 8,
                        spatial_psf_fwhm_px: float = 1.5, instrument_ref: dict | None = None,
                        fixed_instrument: dict | None = None):
    """``forward(x) -> raveled sub-image`` for a :class:`StateSpec`, on an
    arbitrary set of scene positions.

    Unifies the joint block's "coarse" and "hi-res" forward models, which
    differ only in WHERE the scene is evaluated:

      coarse   ``scene_etas = bin_centers``  -- the state's own positions, so
               :meth:`StateSpec.interp_to` is the identity and no
               interpolation happens at all. (This is why ``state_interp``
               is meaningless for the coarse solve: there is nothing between
               the state and the scene to interpolate.)
      hi-res   ``scene_etas = anchor_etas``  -- a finer grid, so every row is
               interpolated from its own positions onto the anchors, by
               whatever `state_interp` kind names. State-space interpolation
               followed by a fresh RT run per anchor, exactly what
               ``nearest_bin_scene``'s docstring prescribes; no spectrum is
               ever blended with another.

    Each pixel's own real along-slit FOOTPRINT (η at row-0.5 and row+0.5, at
    that pixel's own column -- keystone-correct, computed per (row, col) by
    `gd_render.predict_neighborhood`'s own `footprint=True` path) is then
    integrated via `focalplane.footprint_average_scene` (2026-09-02, user):
    the length-weighted average of whichever anchor zones the footprint
    overlaps, each zone still holding its OWN exact, never-interpolated RT
    output -- genuine sub-pixel integration of real samples, not a point
    evaluation (the previous `nearest_bin_scene`, which produced the
    first-order ``~(1/4)|f'|h`` stepping error the residual used to be
    dominated by -- a property of the SAMPLING, not the state) and not an
    interpolated stand-in (a classic trapezoidal rule would integrate a
    piecewise-LINEAR reconstruction, which DOES interpolate between anchor
    spectra -- ruled out). See `footprint_average_scene`'s own docstring
    for why this is real quadrature, not interpolation.

    Each scene position's spectrum is cached on that position's full
    parameter vector, so an iteration re-runs RT only where the state
    actually moved.

    ``state_interp`` names a :func:`scipy.interpolate.interp1d` ``kind`` --
    ``"linear"`` (default) or ``"nearest"`` (piecewise-constant: each anchor
    takes its single nearest bin's own value). EVERY row, free or frozen,
    goes through the same interpolation, always -- there is deliberately no
    bypass to exact truth here. If a row needs to be as-good-as-truth, that
    is a PRIOR-construction decision (``fields=``, ``prior_anchor_density``,
    ``native_res=True`` in ``state_spec_from_scene``/the diagnostic scripts),
    never something the renderer silently substitutes. (Found 2026-08-19,
    user: an earlier version of this function had a ``state_interp=False``
    branch that overrode frozen rows to ``als.STATE_FIELDS`` truth directly,
    ignoring whatever ``fields=`` built the prior with -- retired outright,
    not renamed, because "the way the FPA is rendered should be independent
    of the prior".)

    Parameters
    ----------
    spectrum : callable
        ``spectrum(params: dict) -> hi-res radiance``, where ``params`` is
        keyed exactly as :data:`geocarb_gert.along_slit_scene.STATE_FIELDS`.

        When the spec carries `surface`-target rows, it is called instead as
        ``spectrum(params, surface: dict)`` with the second dict keyed as
        :data:`geocarb_gert.along_slit_scene.SURFACE_FIELDS` -- i.e. the
        second argument appears only when there is something to put in it, so
        every pre-2026-08-18 one-argument `spectrum` keeps working untouched
        rather than needing a signature change it has no use for.
    n_workers : int, optional
        Anchor-level parallelism for `forward()`'s own cache-miss RT calls
        (2026-09-02, user). Default ``1`` (sequential, unchanged from
        before this parameter existed) -- NOT `None`/all-CPUs like
        `render_at_anchors`, because the common caller (`_solve_window`)
        usually already runs inside a window-level Pool worker; pass an
        explicit value > 1 only when windows are distributed some OTHER
        way (e.g. one SLURM job-array task per window via --task-id/
        --n-tasks) so this can safely use real anchor-level parallelism
        without nesting. Forced to 1 regardless when the calling process
        is itself a Pool worker (`mp.current_process().daemon`), since a
        daemon process cannot spawn its own child pool.
    min_parallel_anchors : int
        Skip the pool entirely (however many workers are configured) when
        fewer than this many anchors are actually cache-misses this call
        -- Pool creation/teardown overhead isn't worth paying for a
        handful of anchors.
    spatial_psf_fwhm_px : float
        Along-slit (N/S) PSF FWHM [detector pixels] the RETRIEVAL's own
        forward model assumes -- forwarded to `gd_render.
        predict_neighborhood` (2026-09-06, user: defocus experiments).
        Independent of whatever PSF the TRUTH was actually rendered with
        (see `render_at_anchors`'s own parameter of the same name) -- a
        mismatch here (e.g. truth rendered wide, retrieval still assuming
        the nominal 1.5px default) simulates an uncorrected/uncalibrated
        defocus event; matching values simulates a known, modeled one.
        Default 1.5 reproduces every existing caller's behavior exactly.
    instrument_ref : dict, optional
        ``{"zlo_ref": signal level}`` -- the radiance a zero-level-offset row's
        fraction multiplies (2026-11-24, geocarb_gert.instrument_state). Only
        needed when the spec has a ``zlo`` row or `fixed_instrument` sets one.
    fixed_instrument : dict, optional
        Instrument state for every instrument quantity the spec does NOT carry
        as a row (``disp``, ``ils_scale``, ``zlo``) -- e.g. a perturbed TRUTH
        instrument. ``None``: nominal (no shift, width scale 1, no offset), the
        behaviour before instrument rows existed.
    """
    import multiprocessing as mp
    from .instrument_state import instrument_from_spec
    from . import gd_render
    from .focalplane import footprint_average_scene
    from .gd_render import available_cpus

    scene_etas = np.asarray(scene_etas, dtype=float)
    order = np.argsort(scene_etas)
    scene_etas = scene_etas[order]
    n_scene = scene_etas.size
    # atmosphere rows only: `spectrum`'s first dict builds an
    # AtmosphericProfile, so a `surface` row there would be an unexpected
    # keyword. `instrument` rows are consumed at the ILS centring, not here.
    names = [p.name for p in spec.rows_for("atmosphere")]
    surf_names = [p.name for p in spec.rows_for("surface")]
    # the cache key must span BOTH, or a move in albedo alone would reuse a
    # stale spectrum computed at the previous albedo
    cache_key = np.full((n_scene, len(names) + len(surf_names)), np.nan)
    cache_S = [None] * n_scene

    n_workers_eff = available_cpus() if n_workers is None else n_workers
    if mp.current_process().daemon:
        # A window-level Pool worker (--n-workers>1, in-process) cannot
        # itself spawn a nested pool -- silently fall back to the
        # sequential loop rather than erroring. Real two-level
        # parallelism needs windows distributed as separate top-level
        # processes instead (--task-id/--n-tasks), where this guard never
        # fires.
        n_workers_eff = 1

    def forward(x):
        vals = spec.interp_to(scene_etas, x, state_interp=state_interp)
        key = np.column_stack([vals[n] for n in names + surf_names])
        missing = [g for g in range(n_scene)
                  if cache_S[g] is None or not np.array_equal(key[g], cache_key[g])]
        if n_workers_eff <= 1 or len(missing) < min_parallel_anchors:
            for g in missing:
                atm_p = {n: float(vals[n][g]) for n in names}
                cache_S[g] = (spectrum(atm_p, {n: float(vals[n][g]) for n in surf_names})
                              if surf_names else spectrum(atm_p))
                cache_key[g] = key[g]
        else:
            _BUILD_FORWARD_STATE_G.update(dict(names=names, surf_names=surf_names,
                                               vals=vals, spectrum=spectrum))
            ctx = mp.get_context("fork")
            with ctx.Pool(min(n_workers_eff, len(missing))) as pool:
                for g, S in pool.imap_unordered(_render_one_missing_anchor, missing, chunksize=2):
                    cache_S[g] = S
                    cache_key[g] = key[g]
        # No eta_range check here (the strict-bounds version raises) --
        # this window's own padded render rows (predict_neighborhood's
        # own `pad` rows beyond `rows_win`, for correct PSF-blur bleed)
        # can fall up to half a row outside `scene_etas`' own finite
        # coverage when the anchor-grid PAD equals the render pad exactly
        # (today's default: both 4). Those padded rows are discarded from
        # predict_neighborhood's own return value, so a graceful clamp to
        # the outermost anchor's own zone there (instead of raising) costs
        # nothing real -- every RETURNED row's own footprint is safely
        # inside scene_etas' coverage by construction (PAD >= pad).
        radiance = footprint_average_scene(scene_etas, cache_S)
        inst = instrument_from_spec(spec, x, fixed_instrument)
        img = gd_render.predict_neighborhood(fpa, rows_win, wn_hires, radiance,
                                             ils, pad=pad, footprint=True,
                                             spatial_psf_fwhm_px=spatial_psf_fwhm_px,
                                             instrument=inst).ravel()
        if inst["zlo"] != 0.0:
            img = img + inst["zlo"] * float((instrument_ref or {})["zlo_ref"])
        return img

    return forward
