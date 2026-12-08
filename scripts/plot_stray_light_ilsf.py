"""Exemplar extended ILSFs of the four bands on one wavelength-offset axis (2026-11-25).

The kernel in the parameter file (measured at ``--ref-nm``) is carried to each band's centre
wavelength with `stray_light.scale_to_wavelength` (Rowland ghosts and tail scaled for one echelle),
with each band's own nominal core width (nu/R in that band's pixels, times the file's broadening).
Pixel offsets become wavelength offsets through the band's centre-row dispersion; curves are
normalised to unit peak. The digitised data are point-source (laser spot) profiles, i.e. the PSF;
the ILSF plotted is that PSF convolved with the slit top hat (`slit_width_px`). Negative offset = shorter wavelength. The vertical ticks mark each
band's chip half-width.

Parameters derived from controlled test data -> the figure goes to plots/private/ (gitignored).
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import yaml

from geocarb_gert import gd_polynomials as gdp
from geocarb_gert import stray_light as sl
from geocarb_gert.mission_config import GeoCarbInstrumentConfig

COLORS = ["#2a6fdb", "#e0782f", "#2e9e6a", "#b4398f"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", required=True)
    ap.add_argument("--ref-nm", type=float, default=764.0)
    ap.add_argument("--fit", action="store_true", help="refit the tail to ilsf_points first (as the check script does)")
    ap.add_argument("--out", default="plots/private/stray_light_ilsf_all_bands.png")
    a = ap.parse_args()

    raw = yaml.safe_load(open(a.params))
    pts = raw.pop("ilsf_points", None)
    p0 = sl.StrayLightParams(**{k: (tuple(v) if k == "ghost_amps" else v) for k, v in raw.items()})
    if a.fit and pts:
        from stray_light_heliostat_check import fit_tail
        p0, _ = fit_tail(pts, p0)
    bands = GeoCarbInstrumentConfig.from_yaml().bands

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, az) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for f in range(4):
        wl, _ = gdp.xy_to_wavelength_slit(f, np.arange(1024.0), np.full(1024, 511.5))
        wl = np.asarray(wl) * 1e3
        dl = float(np.median(np.abs(np.diff(wl))))          # nm/px
        lam_c = float(wl.mean())
        label, _, _, _, R = bands[f]
        fw = (lam_c / R) / dl                               # nominal core FWHM [px]
        p = sl.scale_to_wavelength(p0, a.ref_nm, lam_c, core_fwhm_px=fw)
        xmax = 26.0 / dl                                    # +-25 nm in this band's pixels
        x = np.arange(-xmax, xmax + 1e-3, 0.05)             # px
        k = sl.ilsf(x, p)                                   # PSF convolved with the slit top hat
        dlam = x * dl                                       # negative px = shorter wavelength
        lab = f"FPA{f} {label.replace('_', ' ')} ({lam_c:.0f} nm)"
        for axx in (ax, az):
            axx.semilogy(dlam, k, color=COLORS[f], lw=1.1, label=lab)
        half = 512 * dl
        ax.plot([-half, half], [2.5e-6, 2.5e-6], "|", color=COLORS[f], ms=12, mew=2)
        above = x[k >= 0.5]
        fwhm_ilsf = above.max() - above.min()
        print(f"FPA{f}: {dl * 1e3:.1f} pm/px, PSF core FWHM {p.broadened_fwhm():.2f} px, ILSF FWHM {fwhm_ilsf:.2f} px = "
              f"{fwhm_ilsf * dl * 1e3:.0f} pm, ghosts every {p.ghost_spacing_px:.1f} px = "
              f"{p.ghost_spacing_px * dl:.3f} nm, chip half-width {half:.1f} nm")
    ax.set_xlim(-25, 25); ax.set_ylim(2e-6, 1.5)
    ax.set_xlabel("wavelength offset from line centre [nm]  (negative = shorter)")
    ax.set_ylabel("ILSF relative to peak")
    ax.set_title("Extended ILSF by band (ticks: chip half-width)")
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.legend(fontsize=9, loc="upper right")
    az.set_xlim(-6, 6); az.set_ylim(2e-6, 1.5)
    az.set_xlabel("wavelength offset [nm]")
    az.set_title("Core and Rowland ghosts")
    az.grid(alpha=0.25, which="both", lw=0.5)
    fig.text(0.01, 0.01, f"FPA0 PSF from point-source characterization, convolved with a {p0.slit_width_px:g}-px slit top hat; other bands carried from {a.ref_nm:.0f} nm "
             "by echelle scaling (ghost spacing ∝ λ, scattered energy ∝ λ⁻²) — extrapolated, not measured.",
             fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
