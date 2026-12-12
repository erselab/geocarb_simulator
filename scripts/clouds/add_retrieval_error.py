#!/usr/bin/env python
"""Add single-sounding XCO2 / XCH4 uncertainties to the GeoCarb footprint files (geocarb_clear_snr_grid.py --footprints).

Random error, Moore et al. (2018, Front. Environ. Sci. 6:109, Table 1) after O'Brien et al. (2016, AMT 9:4633, Table 8,
Eq. 8):
    sigma = a / (1 + b * SNR^c)
    XCO2: a = 10 ppm,  b = 0.068, c = 0.915   (SNR of the 1.61 um weak-CO2 band)
    XCH4: a = 100 ppb, b = 0.360, c = 0.852   (SNR of the 2.32 um CH4/CO band)
Systematic (correlated, does not average down) error, Moore et al. (2018): XCO2 0.3 ppm + 0.2 ppm (m - 2),
XCH4 6 ppb + 2 ppb (m - 2), m = 1/cos(SZA) + 1/cos(VZA).
Moore et al. screening: SNR >= 200 (CO2), >= 150 (CH4; their Table 1 note says 140), two-way slant optical depth
tau (1/cos SZA + 1/cos VZA) <= 0.6 (here tau = MERRA-2 AOD at 550 nm; clouds are handled by P(clear)).

Two SNR versions are written, because the curves were fitted to SNRs from a different instrument noise model than
the repo's current GeoCarb specs:
  *_repo   SNR as stored in the footprint files (input/geocarb_instrument.yml noise, W m-2 um-1 sr-1)
  *_moore  SNR from Moore et al. Table 2 noise coefficients (CO2: N0 0.1296, N1 0.00175; CH4/CO: N0 0.1071,
           N1 0.00165), ASSUMED to be in O'Brien et al. Table 3 units, nW (cm2 sr cm-1)^-1; the continuum radiance is
           recovered from the stored repo SNR by inverting sigma(I) = sqrt(N0^2 + N1 I) and converted to those units
           (L_nu = L_lambda lambda^2 / 1e4 per cm-1; 1 W m-2 = 1e5 nW cm-2).
O'Brien et al. found actual errors ~1.5x the posterior errors for XCO2 and XCH4; --inflate applies such a factor.

Columns added (float32): snr_moore_WCO2, snr_moore_CH4CO, and for v in (repo, moore): sig_xco2_<v>, sig_xch4_<v>,
pass_co2_<v>, pass_ch4_<v> (Moore screening); and sys_xco2, sys_xch4, slant_od.
  python scripts/clouds/add_retrieval_error.py [--inflate 1.0] [files ...]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

COEF = {"xco2": (10.0, 0.068, 0.915, "WCO2"), "xch4": (100.0, 0.360, 0.852, "CH4CO")}
MOORE_NOISE = {"WCO2": (0.1296, 0.00175), "CH4CO": (0.1071, 0.00165)}  # nW (cm2 sr cm-1)^-1 (assumed units)
SNR_MIN = {"xco2": 200.0, "xch4": 150.0}
OD_MAX = 0.6


def sigma_of_snr(snr, a, b, c):
    return a / (1.0 + b * np.power(np.clip(snr, 0, None), c))


def radiance_from_snr(snr, N0, N1):
    """Invert SNR = I / sqrt(N0^2 + N1 I) for I >= 0."""
    s2 = snr.astype(np.float64) ** 2
    return 0.5 * (s2 * N1 + np.sqrt(s2 ** 2 * N1 ** 2 + 4 * s2 * N0 ** 2))


def main():
    from geocarb_clear_snr_grid import band_constants
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--inflate", type=float, default=1.0, help="multiply the random errors (e.g. 1.5, O'Brien 2016)")
    a = ap.parse_args()
    bc = band_constants()
    files = a.files or sorted(glob.glob(os.path.join(REPO, "results/clouds/geocarb_snr/footprints*_20??-??-??.parquet")))
    for f in files:
        F = pd.read_parquet(f)
        m = 1 / np.cos(np.radians(F.sza.values)) + 1 / np.cos(np.radians(F.vza.values))
        F["slant_od"] = (F.aod550.values * m).astype(np.float32)
        F["sys_xco2"] = (0.3 + 0.2 * (m - 2)).astype(np.float32)
        F["sys_xch4"] = (6.0 + 2.0 * (m - 2)).astype(np.float32)
        for band in ("WCO2", "CH4CO"):
            c = bc[band]
            I = radiance_from_snr(F[f"snr_{band}"].values, c["N0"], c["N1"])  # W m-2 um-1 sr-1
            lam = c["lam_um"]
            I_nw = I * lam ** 2 / 1e4 * 1e5  # -> W m-2 sr-1 (cm-1)-1 -> nW cm-2 sr-1 (cm-1)-1
            N0, N1 = MOORE_NOISE[band]
            F[f"snr_moore_{band}"] = (I_nw / np.sqrt(N0 ** 2 + N1 * I_nw)).astype(np.float32)
        for gas, (aa, bb, cc, band) in COEF.items():
            for v, col in (("repo", f"snr_{band}"), ("moore", f"snr_moore_{band}")):
                snr = F[col].values
                F[f"sig_{gas}_{v}"] = (a.inflate * sigma_of_snr(snr, aa, bb, cc)).astype(np.float32)
                F[f"pass_{gas.replace('x', '')}_{v}"] = (snr >= SNR_MIN[gas]) & (F.slant_od.values <= OD_MAX)
        F.to_parquet(f + ".tmp")
        os.replace(f + ".tmp", f)
        w = F.p_abp12.values
        fo = F.ebf_pct.values >= 70

        def wmed(x, msk):
            x, ww = x[msk], w[msk]
            o = np.argsort(x)
            return float(np.interp(0.5 * ww.sum(), np.cumsum(ww[o]), x[o])) if ww.sum() > 0 else np.nan

        print(f"{os.path.basename(f)}: clear-weighted median sigma XCO2 repo {wmed(F.sig_xco2_repo.values, ~fo):.2f}/"
              f"{wmed(F.sig_xco2_repo.values, fo):.2f} ppm, moore {wmed(F.sig_xco2_moore.values, ~fo):.2f}/"
              f"{wmed(F.sig_xco2_moore.values, fo):.2f} (other/forest); XCH4 repo {wmed(F.sig_xch4_repo.values, ~fo):.1f}/"
              f"{wmed(F.sig_xch4_repo.values, fo):.1f} ppb, moore {wmed(F.sig_xch4_moore.values, ~fo):.1f}/"
              f"{wmed(F.sig_xch4_moore.values, fo):.1f}; Moore screen pass (P-weighted) CO2 repo "
              f"{np.average(F.pass_co2_repo, weights=w):.2f} moore {np.average(F.pass_co2_moore, weights=w):.2f}, CH4 repo "
              f"{np.average(F.pass_ch4_repo, weights=w):.2f} moore {np.average(F.pass_ch4_moore, weights=w):.2f}", flush=True)


if __name__ == "__main__":
    main()
