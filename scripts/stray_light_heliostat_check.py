"""Does the extended (stray-light) ILS reproduce the high-airmass line-floor offset? (2026-11-25)

Direct-sun (heliostat) O2 A-band spectrum at high solar zenith: TSIS solar irradiance times
exp(-airmass * tau), with tau from the gert ABSCO tables and the standard atmosphere. That 1D
spectrum, limited to the order-sorting filter window, is convolved with

  * the nominal Gaussian ILS (simulator default), and
  * the extended stray-light ILS of `geocarb_gert.stray_light` (broadened core + Rowland ghosts + tail),

for a range of filter widths beyond the chip edges, and sampled at the FPA0 centre-row pixel
wavenumbers. The metric is the offset at the deepest lines: the mean of (extended - nominal)
relative radiance over pixels where the nominal spectrum is below `--deep-threshold` of the
continuum. The target is the ~5% offset seen in the test data.

The tail shape (A, w, p) is fitted to digitised point-source (PSF) levels listed in the parameter
file (`ilsf_points`: [offset_px, level relative to peak]); with ``--no-fit`` the file's tail values
are used as given.

Parameter files derived from controlled test data live under input/private/ and the figure goes
to plots/private/ -- both gitignored.

    python scripts/stray_light_heliostat_check.py --params input/private/stray_light_fpa0.yml
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import yaml

from geocarb_gert import gd_polynomials as gdp
from geocarb_gert import stray_light as sl
from geocarb_gert.along_slit_scene import atmosphere_from_params
from geocarb_gert.paths import gert_root

from gert.absco import ABSCOTable
from gert.solar import SolarSpectrum


def kasten_young_airmass(sza_deg: float) -> float:
    z = float(sza_deg)
    return 1.0 / (np.cos(np.radians(z)) + 0.50572 * (96.07995 - z) ** -1.6364)


def total_tau(wn, atm, tables, dwn=0.01):
    """Column optical depth on `wn`; each table is evaluated on its own contiguous 0.01 cm-1 runs
    inside the window (the h2o table has gaps outside the band windows) and is zero elsewhere."""
    tau = np.zeros_like(wn)
    for tab in tables:
        g = tab.wavenumber
        idx = np.where((g >= wn[0] - 1e-6) & (g <= wn[-1] + 1e-6))[0]
        if idx.size < 2:
            continue
        breaks = np.where(np.diff(g[idx]) > 1.5 * dwn)[0]
        for seg in np.split(idx, breaks + 1):
            if seg.size < 2:
                continue
            lo, hi = float(g[seg[0]]), float(g[seg[-1]])
            t = tab.tau_layer(atm, lo, hi).sum(axis=1)
            tau += np.interp(wn, g[seg[0]:seg[-1] + 1], t, left=0.0, right=0.0)
        gaps = (np.diff(g[idx]) > 1.5 * dwn).sum()
        print(f"  {tab.molecule}: {g[idx[0]]:.2f}-{g[idx[-1]]:.2f} cm-1 in window, {gaps} gap(s)")
    return tau


def fit_tail(points, p: sl.StrayLightParams):
    """Fit tail A, w, p (log-space least squares) to [offset, level] points; ghosts excluded by
    the caller's choice of points. Asymmetry from the mean log ratio of short/long sides."""
    from scipy.optimize import least_squares
    pts = np.asarray(points, float)
    x, lv = pts[:, 0], pts[:, 1]
    short = x < 0 if p.short_wl_negative else x > 0

    def model(th):
        A, w, pw, asym = np.exp(th)
        q = dataclasses.replace(p, tail_amp=A, tail_width_px=w, tail_power=pw, tail_asym=asym)
        c = sl.components(x, q)
        return c["core"] + c["ghosts"] + c["tail"]

    th0 = np.log([p.tail_amp or 1e-3, p.tail_width_px, p.tail_power, p.tail_asym])
    r = least_squares(lambda th: np.log(model(th)) - np.log(lv), th0)
    A, w, pw, asym = np.exp(r.x)
    return dataclasses.replace(p, tail_amp=float(A), tail_width_px=float(w), tail_power=float(pw),
                               tail_asym=float(asym)), float(np.sqrt(np.mean(r.fun ** 2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True)
    ap.add_argument("--fpa", type=int, default=0)
    ap.add_argument("--sza", type=float, default=83.0)
    ap.add_argument("--p-surface", type=float, default=1013.0)
    ap.add_argument("--h2o-vmr", type=float, default=0.01)
    ap.add_argument("--filter-extra", type=str, default="0,100,200,400,600,800,1000,1200",
                    help="filter passband beyond each chip edge [px], comma list")
    ap.add_argument("--deep-threshold", type=float, default=0.05)
    ap.add_argument("--target", type=float, default=0.05)
    ap.add_argument("--no-fit", action="store_true")
    ap.add_argument("--core-from-band", action="store_true",
                    help="core FWHM = nu_c/R of the band (instrument yml) in this FPA's pixels")
    ap.add_argument("--ghost-spacing", type=float, default=None, help="override ghost period [px]")
    ap.add_argument("--tail-scale", type=float, default=1.0,
                    help="multiply the (fitted) tail amplitude, e.g. (0.765/lambda)^2 for roughness scatter")
    ap.add_argument("--scale-from-nm", type=float, default=None,
                    help="reference wavelength [nm] of the parameter file: carry ghosts and tail to this "
                         "band's centre wavelength with stray_light.scale_to_wavelength (overrides "
                         "--ghost-spacing/--tail-scale)")
    ap.add_argument("--deep-min", type=int, default=20,
                    help="if fewer pixels than this fall below --deep-threshold, use the N deepest")
    ap.add_argument("--out-tag", default="fpa0")
    ap.add_argument("--plot-dir", default="plots/private")
    a = ap.parse_args()

    raw = yaml.safe_load(open(a.params))
    ilsf_points = raw.pop("ilsf_points", None)
    p = sl.StrayLightParams(**{k: (tuple(v) if k == "ghost_amps" else v) for k, v in raw.items()})
    fit_rms = None
    if ilsf_points and not a.no_fit:
        p, fit_rms = fit_tail(ilsf_points, p)
    print("params:", p)
    if fit_rms is not None:
        print(f"tail fit to {len(ilsf_points)} ILSF points: rms log10 residual {fit_rms / np.log(10):.3f} dex")
    print("energy budget:", {k: round(v, 4) for k, v in sl.energy_budget(p).items()})

    # pixel wavenumbers, centre row
    cols = np.arange(1024.0)
    wl_um, _ = gdp.xy_to_wavelength_slit(a.fpa, cols, np.full(1024, 511.5))
    pix_wn = 1e4 / np.asarray(wl_um)
    dnu = float(np.median(np.abs(np.diff(pix_wn))))
    # pixel offsets: column increases toward LONGER wavelength on FPA0 => negative offset = shorter wl
    p = dataclasses.replace(p, short_wl_negative=bool(pix_wn[0] > pix_wn[-1]),
                            tail_amp=p.tail_amp * a.tail_scale)
    from geocarb_gert.mission_config import GeoCarbInstrumentConfig
    band = [b for b in GeoCarbInstrumentConfig.from_yaml().bands][a.fpa]
    label, _, _, mols, R = band
    fw_file = p.core_fwhm_px            # core width the file's amplitudes refer to
    if a.core_from_band:
        p = dataclasses.replace(p, core_fwhm_px=float(np.mean(pix_wn)) / R / dnu)
    if a.scale_from_nm is not None:
        lam_c = float(np.mean(1e7 / pix_wn))
        p = sl.scale_to_wavelength(dataclasses.replace(p, tail_amp=p.tail_amp / a.tail_scale,
                                                       core_fwhm_px=fw_file),
                                   a.scale_from_nm, lam_c, core_fwhm_px=p.core_fwhm_px)
        print(f"scaled {a.scale_from_nm:.1f} -> {lam_c:.1f} nm: ghosts {p.ghost_spacing_px:.1f} px, "
              f"amps {[f'{g:.2e}' for g in p.ghost_amps]}, tail amp {p.tail_amp:.2e}, width {p.tail_width_px:.1f} px")
    elif a.ghost_spacing is not None:
        p = dataclasses.replace(p, ghost_spacing_px=a.ghost_spacing)
    print(f"band {label}, molecules {list(mols)}; tail scale {a.tail_scale:.3f}; "
          f"energy budget now {dict((k, round(v, 4)) for k, v in sl.energy_budget(p).items())}")
    print(f"FPA{a.fpa}: {pix_wn.min():.1f}-{pix_wn.max():.1f} cm-1, {dnu:.4f} cm-1/px, "
          f"core FWHM {p.broadened_fwhm():.2f} px = {p.broadened_fwhm() * dnu:.3f} cm-1")

    extras = [float(v) for v in a.filter_extra.split(",")]
    dwn = 0.01
    margin = max(extras) * dnu + 5.0
    wn = np.round(np.arange(np.floor(pix_wn.min() - margin), np.ceil(pix_wn.max() + margin) + dwn / 2, dwn), 2)

    root = gert_root()
    h5 = str(root / "input" / "absco" / "absco.h5")
    tables = [ABSCOTable.from_h5(h5, m) for m in mols]
    atm = atmosphere_from_params(co2_ppm=410.0, ch4_ppb=1900.0, co_ppb=100.0,
                                 h2o_surface_vmr=a.h2o_vmr, p_surface_hpa=a.p_surface)
    am = kasten_young_airmass(a.sza)
    tau = total_tau(wn, atm, tables, dwn)
    solar = SolarSpectrum.load(str(root / "input" / "solar" / "solar.h5")).irradiance(wn)
    S = solar * np.exp(-am * tau)
    print(f"SZA {a.sza} -> airmass {am:.2f}; O2 ABSCO covers {tables[0].wavenumber[0]:.0f}-{tables[0].wavenumber[-1]:.0f} cm-1")

    # continuum normalisation: short-wavelength continuum end of the chip (like the test-data plot)
    cont_px = None  # set from the nominal spectrum below (its 98th-percentile pixels)
    nominal_p = dataclasses.replace(p, core_broadening=1.0, slit_width_px=0.0)  # simulator Gaussian nu/R

    def run(extra, params, extended):
        lo, hi = pix_wn.min() - extra * dnu, pix_wn.max() + extra * dnu
        filt = ((wn >= lo) & (wn <= hi)).astype(float)
        y = sl.convolve_to_pixels(wn, S * filt, pix_wn, params, dnu, extended=extended)
        return y / np.mean(y[cont_px]) if cont_px is not None else y

    # narrow-kernel references see the spectrum beyond the chip edge too (no half-kernel edge drop)
    y_nom = run(20.0, nominal_p, extended=False)           # simulator default: nominal Gaussian
    inner = np.arange(30, 994)
    cont_px = inner[y_nom[inner] >= np.percentile(y_nom[inner], 98)]   # continuum pixels
    y_nom = y_nom / np.mean(y_nom[cont_px])
    y_broad = run(20.0, p, extended=False)                 # broadened core only
    deep = y_nom < a.deep_threshold
    if deep.sum() < a.deep_min:
        deep = np.zeros_like(deep)
        deep[inner[np.argsort(y_nom[inner])[:a.deep_min]]] = True
        print(f"fewer than {a.deep_min} pixels below {a.deep_threshold}: using the {a.deep_min} deepest "
              f"(nominal {y_nom[deep].min():.3f}-{y_nom[deep].max():.3f})")
    print(f"deep pixels (nominal < {a.deep_threshold}): {deep.sum()}; nominal floor there "
          f"{y_nom[deep].mean():.4f}; broadened core only {y_broad[deep].mean():.4f}")
    rows = []
    curves = {}
    for ex in extras:
        y = run(ex, p, extended=True)
        curves[ex] = y
        off = float(np.mean(y[deep] - y_nom[deep]))
        rows.append((ex, off, float(np.mean(y[deep])), float(np.median(y[deep] - y_nom[deep]))))
        print(f"filter +{ex:5.0f} px ({ex * dnu:6.1f} cm-1 / {1e7 / (pix_wn.min() - ex * dnu) - 1e7 / pix_wn.min():5.1f} nm red side): "
              f"deep-line offset mean {off:.4f}, median {rows[-1][3]:.4f}; floor {rows[-1][2]:.4f}")
    offs = np.array([r[1] for r in rows])
    floors = np.array([r[2] for r in rows])
    for name, v in (("offset", offs), ("floor", floors)):
        if v.min() <= a.target <= v.max():
            print(f"filter extension giving a {a.target:.3f} deep-line {name}: ~{np.interp(a.target, v, extras):.0f} px beyond each chip edge")
        else:
            print(f"deep-line {name} spans {v.min():.4f}-{v.max():.4f}: target {a.target} not bracketed")

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path(a.plot_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.1, 1.6, 1]})
    xk = np.arange(-600, 600.01, 0.25)
    c = sl.components(xk, p)
    ax[0].semilogy(xk, sl.psf(xk, p), color="0.6", lw=1, label="PSF (point source)")
    ax[0].semilogy(xk, sl.ilsf(xk, p), color="k", lw=1, label=f"ILSF (slit {p.slit_width_px:g} px)")
    ax[0].semilogy(xk, c["tail"], color="C1", lw=1, ls="--", label="tail")
    if ilsf_points:
        pts = np.asarray(ilsf_points, float)
        ax[0].plot(pts[:, 0], pts[:, 1], "o", ms=4, color="C3", label="digitised data")
    ax[0].set_ylim(1e-5, 2); ax[0].set_xlabel("pixel offset (negative = shorter wavelength)")
    ax[0].set_ylabel("relative to core peak"); ax[0].legend(fontsize=8); ax[0].set_title("Extended ILS")
    wl_nm = 1e7 / pix_wn
    ax[1].plot(wl_nm, y_nom, color="C0", lw=0.8, label="nominal ILS")
    show = [extras[0], extras[len(extras) // 2], extras[-1]]
    for i, ex in enumerate(show):
        ax[1].plot(wl_nm, curves[ex], lw=0.8, color=f"C{i + 1}", label=f"extended, filter +{ex:.0f} px")
    ax[1].axhline(a.target, color="k", ls=":", lw=1, label=f"{a.target:.0%}")
    ax[1].set_xlabel("wavelength [nm]"); ax[1].set_ylabel("relative radiance")
    ax[1].set_title(f"Direct sun, SZA {a.sza:.0f} (airmass {am:.1f})"); ax[1].legend(fontsize=8)
    ax[1].set_ylim(0, 1.1)
    ax[2].plot(extras, offs, "o-", color="k")
    ax[2].axhline(a.target, color="C3", ls=":")
    ax[2].set_xlabel("filter passband beyond chip edge [px]")
    ax[2].set_ylabel(f"mean offset where nominal < {a.deep_threshold:.0%}")
    ax[2].set_title("Deep-line offset")
    fig.tight_layout()
    out = Path(a.plot_dir) / f"stray_light_heliostat_{a.out_tag}_sza{a.sza:.0f}.png"
    fig.savefig(out, dpi=130)
    print("wrote", out)
    np.savez(Path(a.plot_dir) / f"stray_light_heliostat_{a.out_tag}_sza{a.sza:.0f}.npz",
             pix_wn=pix_wn, y_nom=y_nom, y_broad=y_broad, extras=extras, offs=offs,
             **{f"y_ext_{int(e)}": v for e, v in curves.items()})


if __name__ == "__main__":
    main()
