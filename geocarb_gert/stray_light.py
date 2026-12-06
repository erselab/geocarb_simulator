"""Echelle-grating stray light as an extended 1D instrument line shape (2026-11-25).

The filled-slit ILS of a grating spectrometer is the nominal core plus light the grating scatters
along the dispersion direction. This module models that scattered light as an extended, unit-area
kernel in DETECTOR-PIXEL offsets ``x`` (spectral direction):

    K(x) = core(x)                                          slightly broadened nominal ILS
         + sum_k  g_k [core(x - k d) + core(x + k d)]       Rowland ghosts (periodic ruling error)
         + W(x)                                             long tail (random ruling error, roughness)

with ``W(x) = A (1 + (x/w)^2)^(-p/2)``, multiplied by ``asym`` on the short-wavelength side, and
smoothly rolled off beyond ``tail_extent_px``. Every amplitude (``g_k``, ``A``) is RELATIVE TO THE
CORE PEAK, the way the test data are plotted. The kernel is then normalised to unit area. Light at
wavelengths that fall off the chip but inside the order-sorting filter still scatters onto the chip
through the tail; the filter window enters as the extent of the high-resolution spectrum
(:func:`filter_window`), not through the kernel.

No instrument numbers live here: they are loaded from a parameter file
(:func:`load_params`). Values derived from the controlled test data are kept in the gitignored
``input/private/`` tree.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import yaml

_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


@dataclass
class StrayLightParams:
    """Parameters of the extended ILS of one band (pixel units, amplitudes relative to core peak)."""
    core_fwhm_px: float = 2.7            #: nominal ILS FWHM [px]
    core_broadening: float = 1.0         #: multiplier on the PSF core FWHM
    slit_width_px: float = 0.0           #: slit image width in the spectral direction [px]: the
                                         #: point-source PSF (core+ghosts+tail) is convolved with a
                                         #: top hat of this width to give the filled-slit ILSF; 0 = none
    ghost_spacing_px: float = 0.0        #: Rowland ghost period d [px]; 0 = no ghosts
    ghost_amps: tuple = ()               #: g_1, g_2, ... relative to the core peak
    tail_amp: float = 0.0                #: A, tail level at x = 0 relative to the core peak
    tail_width_px: float = 5.0           #: w, inner scale of the tail [px]
    tail_power: float = 0.5              #: p, far-tail decay |x|^-p
    tail_asym: float = 1.0               #: tail multiplier on the short-wavelength side
    tail_extent_px: float = 4096.0       #: tail rolled off (Gaussian taper) beyond this offset [px]
    tail_rolloff_px: float = 200.0       #: e-folding-ish width of that taper [px]
    filter_halfwidth_extra_px: float = 0.0  #: filter passband beyond each chip edge [px]
    short_wl_negative: bool = True       #: True when negative pixel offset = shorter wavelength
    source: str = ""                     #: provenance note

    def broadened_fwhm(self) -> float:
        return self.core_fwhm_px * self.core_broadening


def load_params(path) -> StrayLightParams:
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    if "ghost_amps" in d:
        d["ghost_amps"] = tuple(float(a) for a in d["ghost_amps"])
    return StrayLightParams(**d)


def save_params(p: StrayLightParams, path) -> None:
    d = asdict(p)
    d["ghost_amps"] = list(d["ghost_amps"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(d, f, sort_keys=False)


def _core(x, fwhm):
    """Gaussian core with unit PEAK."""
    return np.exp(-0.5 * (x / (fwhm * _FWHM_TO_SIGMA)) ** 2)


def components(x, p: StrayLightParams) -> dict:
    """Un-normalised components on pixel offsets ``x`` (core peak = 1)."""
    x = np.asarray(x, dtype=float)
    fw = p.broadened_fwhm()
    core = _core(x, fw)
    ghosts = np.zeros_like(x)
    for k, g in enumerate(p.ghost_amps, start=1):
        ghosts += g * (_core(x - k * p.ghost_spacing_px, fw) + _core(x + k * p.ghost_spacing_px, fw))
    tail = p.tail_amp * (1.0 + (x / p.tail_width_px) ** 2) ** (-0.5 * p.tail_power)
    short = x < 0 if p.short_wl_negative else x > 0
    tail = np.where(short, tail * p.tail_asym, tail)
    over = np.maximum(np.abs(x) - p.tail_extent_px, 0.0)
    tail = tail * np.exp(-0.5 * (over / p.tail_rolloff_px) ** 2)
    return {"core": core, "ghosts": ghosts, "tail": tail}


def slit_convolve(y, dx: float, width_px: float) -> np.ndarray:
    """Convolve samples ``y`` (uniform spacing ``dx`` px) with a unit-area top hat ``width_px`` wide.
    Fractional end weights keep the width exact for any ``dx``."""
    if width_px <= 0:
        return np.asarray(y, float)
    half = 0.5 * width_px / dx
    n = int(np.floor(half))
    w = np.ones(2 * n + 1)
    frac = half - n
    if frac > 0:
        w = np.concatenate([[frac], w, [frac]])
    w /= w.sum()
    return np.convolve(np.asarray(y, float), w, mode="same")


def psf(x, p: StrayLightParams) -> np.ndarray:
    """Point-source spectral profile (core peak = 1): what the laser-spot stray-light data measure."""
    c = components(x, p)
    return c["core"] + c["ghosts"] + c["tail"]


def ilsf(x, p: StrayLightParams) -> np.ndarray:
    """Filled-slit ILSF on uniform offsets ``x``: PSF convolved with the slit top hat, unit PEAK."""
    x = np.asarray(x, float)
    y = slit_convolve(psf(x, p), float(np.median(np.diff(x))), p.slit_width_px)
    return y / y.max()


def kernel(x, p: StrayLightParams, dx: float | None = None) -> np.ndarray:
    """Unit-area filled-slit ILSF sampled at uniform offsets ``x`` (spacing ``dx``, inferred if omitted)."""
    dx = float(np.median(np.diff(x))) if dx is None else dx
    k = slit_convolve(psf(x, p), dx, p.slit_width_px)
    return k / (k.sum() * dx)


def energy_budget(p: StrayLightParams, half_range_px: float = 1024.0, dx: float = 0.05) -> dict:
    """Fraction of the kernel's area in each component, within +-``half_range_px``
    and over the whole (rolled-off) tail. Computed on the PSF; the slit top hat conserves each
    component's area (it only moves a little energy across the 5-px and range boundaries)."""
    xmax = p.tail_extent_px + 6 * p.tail_rolloff_px
    x = np.arange(-xmax, xmax + dx, dx)
    c = components(x, p)
    tot = sum(v.sum() for v in c.values())
    inside = np.abs(x) <= half_range_px
    out = {k: float(v.sum() / tot) for k, v in c.items()}
    out["tail_within_range"] = float(c["tail"][inside].sum() / tot)
    out["beyond_5px"] = float(sum(v[np.abs(x) > 5].sum() for v in c.values()) / tot)
    return out


def convolve_to_pixels(wn_hires, S_hires, pix_wn, p: StrayLightParams, dnu_per_px: float,
                       extended: bool = True) -> np.ndarray:
    """Convolve a high-resolution spectrum with the extended kernel and sample at pixel centres.

    ``wn_hires`` must be uniform. The kernel is mapped to wavenumber with a constant dispersion
    ``dnu_per_px`` [cm-1/px], with negative pixel offsets on the short-wavelength (high-wn) side
    when ``p.short_wl_negative``. The kernel is the filled-slit ILSF (PSF convolved with the slit top
    hat). ``extended=False`` uses the core alone (still slit-convolved), for comparison.
    """
    wn_hires = np.asarray(wn_hires, float)
    dwn = float(wn_hires[1] - wn_hires[0])
    half_px = (p.tail_extent_px + 6 * p.tail_rolloff_px if extended
               else 8 * p.broadened_fwhm() + p.slit_width_px)
    n_half = int(np.ceil(half_px * dnu_per_px / dwn))
    off_wn = np.arange(-n_half, n_half + 1) * dwn
    # pixel offset of a source at wn_src seen at output wn_out: x = (wn_out - wn_src)/... with sign
    # chosen so a source at HIGHER wavenumber (shorter wavelength) than the output pixel sits at
    # negative x when short_wl_negative.
    sgn = 1.0 if p.short_wl_negative else -1.0
    x_px = sgn * off_wn / dnu_per_px          # off_wn = wn_out - wn_src
    if extended:
        k = kernel(x_px, p, dx=dwn / dnu_per_px)
    else:
        k = slit_convolve(_core(x_px, p.broadened_fwhm()), dwn / dnu_per_px, p.slit_width_px)
        k = k / (k.sum() * dwn / dnu_per_px)
    k = k * dwn / dnu_per_px                  # discrete weights, sum to 1
    # out(wn_out) = sum_src S(wn_src) k(wn_out - wn_src): a plain convolution
    from scipy.signal import fftconvolve
    full = fftconvolve(S_hires, k, mode="same")
    return np.interp(pix_wn, wn_hires, full)


def scale_to_wavelength(p: StrayLightParams, lam_ref_nm: float, lam_nm: float,
                        core_fwhm_px: float | None = None) -> StrayLightParams:
    """Carry a kernel measured at ``lam_ref_nm`` to another wavelength on the SAME echelle and camera.

    Grating physics (one grating, same pixel angular size, echelle near blaze so ``m * lambda`` is
    constant -- true to 3% across the GeoCarb bands from the GD dispersion):

    * Rowland ghosts: a periodic groove-position error of period Lambda diffracts at
      ``sin(beta_n) = sin(beta_0) + n lambda / Lambda``, so the ghost offset in ANGLE, hence in
      pixels, scales as ``lambda``; their strength scales with the phase error ``(2 pi m eps / d)^2``,
      i.e. as ``m^2 ~ lambda^-2``.
    * Tail (random groove errors, microroughness): total scattered fraction ~ ``(m eps)^2`` or
      ``(sigma/lambda)^2`` -- either way ``lambda^-2`` -- and its angular spread for a given error
      spectrum scales as ``lambda``, so in pixels it stretches by ``s = lambda/lambda_ref`` with the
      per-pixel level divided by ``s``.

    Amplitudes are relative to the core PEAK, so a change of core width (``core_fwhm_px``) rescales
    them by the ratio of core areas.
    """
    s = lam_nm / lam_ref_nm
    e = (lam_ref_nm / lam_nm) ** 2
    fw_new = p.core_fwhm_px if core_fwhm_px is None else core_fwhm_px
    area = fw_new / p.core_fwhm_px          # core area ratio (same shape, same broadening)
    from dataclasses import replace
    return replace(
        p, core_fwhm_px=fw_new,
        ghost_spacing_px=p.ghost_spacing_px * s,
        ghost_amps=tuple(g * e for g in p.ghost_amps),     # ghost has the core's shape: energy ratio = peak ratio
        tail_amp=p.tail_amp * e / s * area,
        tail_width_px=p.tail_width_px * s,
        tail_extent_px=p.tail_extent_px * s,
        tail_rolloff_px=p.tail_rolloff_px * s,
        source=(p.source + f" | scaled {lam_ref_nm:.0f}->{lam_nm:.0f} nm (ghost/tail lambda-scaling)").strip(" |"),
    )


# -- truth rendering (2026-12-05): stray light added to an exact per-pixel core convolution ------------

def split_kernel(p: StrayLightParams, dnu_per_px: float, dwn: float):
    """The PSF split into its core and the broad (ghosts + tail) part on a hi-res wavenumber grid.

    Returns ``(core_frac, off_wn, w_broad)``: the core's share of the unit-area PSF, and the broad
    part's discrete weights at offsets ``off_wn = wn_out - wn_src`` [cm-1] (they sum to
    ``1 - core_frac``). Slit convolution is not applied: in the renderer the core is the simulator's
    own (filled-slit) Gaussian ILS and only the scattered light is added to it.
    """
    from dataclasses import replace
    q = replace(p, slit_width_px=0.0)
    half_px = q.tail_extent_px + 6 * q.tail_rolloff_px
    n_half = int(np.ceil(half_px * dnu_per_px / dwn))
    off_wn = np.arange(-n_half, n_half + 1) * dwn
    sgn = 1.0 if q.short_wl_negative else -1.0
    c = components(sgn * off_wn / dnu_per_px, q)
    tot = c["core"].sum() + c["ghosts"].sum() + c["tail"].sum()
    return float(c["core"].sum() / tot), off_wn, (c["ghosts"] + c["tail"]) / tot


def broad_light(wn_hires, S, pix_wn, core_frac, off_wn, w_broad, dnu_per_px: float,
                filter_extra_px: float = 0.0, edge_frac: float = 0.02, deriv: bool = False) -> np.ndarray:
    """Scattered light (ghosts + tail) of spectrum ``S`` on uniform ``wn_hires``, sampled at ``pix_wn``.

    Light from beyond the hi-res grid but inside the order-sorting filter (``filter_extra_px`` pixels
    past each grid edge, top-hat filter) continues each side at the mean of the outermost ``edge_frac``
    of the spectrum on that side -- the off-chip spectrum itself is not computed. That level is LINEAR
    in ``S`` (2026-12-05; it was the 98th percentile, which is not), so a derivative spectrum pushed
    through this operator gives the exact derivative. ``deriv``: the derivative with respect to the
    sampling wavenumber instead (a dispersion shift moves the narrow ghosts too).
    """
    from scipy.signal import fftconvolve
    wn_hires = np.asarray(wn_hires, float)
    dwn = float(wn_hires[1] - wn_hires[0])
    n_pad = int(np.ceil(filter_extra_px * dnu_per_px / dwn))
    if n_pad:
        n_edge = max(1, int(round(edge_frac * S.size)))
        S = np.concatenate([np.full(n_pad, float(np.mean(S[:n_edge]))), S, np.full(n_pad, float(np.mean(S[-n_edge:])))])
        wn = wn_hires[0] + (np.arange(S.size) - n_pad) * dwn
    else:
        wn = wn_hires
    full = fftconvolve(S, w_broad, mode="same")
    if deriv:
        full = np.gradient(full, dwn)
    return np.interp(pix_wn, wn, full)


def band_params(p_ref: StrayLightParams, lam_ref_nm: float, lam_nm: float, nominal_fwhm_px: float):
    """The reference kernel carried to a band (echelle scaling), with that band's nominal core width."""
    return scale_to_wavelength(p_ref, lam_ref_nm, lam_nm, core_fwhm_px=nominal_fwhm_px)
