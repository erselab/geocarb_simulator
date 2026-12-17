#!/usr/bin/env python
"""Random XCO2 / XCH4 retrieval error of usable GeoCarb soundings for several footprint sizes and integration times,
on the hourly P(clear) maps (geocarb_hourly_grid.py).

Per 0.05 deg land cell and hourly ABI scan (scan-agnostic: as if GeoCarb looked at the cell at that hour):
  SNR at the reference pixel (input/geocarb_instrument.yml noise, 6 x 6 km, 10 s):
      I_b = F_sun,b cos(SZA) A_b exp(-m tau_b) / pi,  SNR_b = I_b / sqrt(N0_b^2 + N1_b I_b)     (as geocarb_clear_snr_grid)
  scaled to footprint area A_fp and integration time t (photon-limited):
      SNR = SNR_ref sqrt(A_fp / 36 km2) sqrt(t / 10 s)
  (--scaling noise instead keeps the detector noise model: I -> I A_fp t / (36 km2 10 s) in SNR = I / sqrt(N0^2 + N1 I))
  single-sounding random error sigma = a / (1 + b SNR^c), SNR of the band continuum (1.61 um XCO2, 2.32 um XCH4):
    --curve gert (default): fit to the 1D GERT nonlinear retrievals, profile state, ginput prior with ACOS
      covariances, aerosol scattering (run profile_ginput_v3, results/clouds/geocarb_1d_snr_fits.csv, E24).
      Over the fitted SNR range (about 50-850 at 1.61 um, 15-470 at 2.32 um) it is a power law,
      XCO2 ~ 40.35 SNR^-0.7335 ppm, XCH4 ~ 333.2 SNR^-0.7716 ppb; below that range it is extrapolated.
    --curve e13: Moore et al. 2018 Table 1 / O'Brien et al. 2016, XCO2 a = 10 ppm, b = 0.068, c = 0.915;
      XCH4 a = 100 ppb, b = 0.36, c = 0.852 (written with suffix _e13)
  usable soundings: P(QF=0) of the footprint-size texture model (_c02) x number of footprints in the cell
      (cell area / A_fp); information (inverse variance) = usable soundings / sigma^2.
Footprint sizes are the OCO-3 window sizes the P models were trained on: 3x4 6.9 x 6.8 km, 2x2 4.6 x 3.4 km,
1x2 2.3 x 3.4 km, 1x1 2.3 x 1.7 km.

Output results/clouds/geocarb_precision/precision_<date>.nc, aggregated to 0.25 deg x UTC hour:
  n_use[size, time, y, x]                expected usable soundings
  info_<gas>[size, tint, time, y, x]     sum of usable / sigma^2   (ppm^-2 or ppb^-2)
  hist_<gas>[size, tint, zone, hour_lst, bin]   usable-weighted histogram of single-sounding sigma, zone forest
                                         (EBF >= 70) / other land
Systematic errors are deliberately left out (random error only).
  python scripts/clouds/geocarb_precision.py --date 2022-07-13 [--tint 5,10,20,40] [--target qf0_all]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

SIZES = {"3x4": (6.9 * 6.8, ""), "2x2": (4.6 * 3.4, "_2x2"), "1x2": (2.3 * 3.4, "_1x2"), "1x1": (2.3 * 1.7, "_1x1")}
TARGET_3X4 = {"qf0_all": "qf0_all", "clear_all": "clear12", "abp_all": "abp12"}
REF_AREA, REF_T = 36.0, 10.0
CURVES = {
    "gert": {"xco2": (6.5641e8, 1.62674e7, 0.733506, "WCO2"), "xch4": (5.91711e14, 1.77607e12, 0.771605, "CH4CO")},
    "e13": {"xco2": (10.0, 0.068, 0.915, "WCO2"), "xch4": (100.0, 0.360, 0.852, "CH4CO")},
}
COEF = CURVES["gert"]
SIG_BINS = {"xco2": np.arange(0, 10.01, 0.05), "xch4": np.arange(0, 80.1, 0.4)}
AGG = 5


def sigma_of_snr(snr, a, b, c):
    return a / (1.0 + b * np.power(np.clip(snr, 0, None), c))


def main():
    from geocarb_clear_snr_grid import Modis, band_constants, merra2_day, view_zenith
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--target", default="qf0_all", choices=list(TARGET_3X4))
    ap.add_argument("--variant", default="_c02", help="P model suffix in the hourly files (_c02, _m2_c02, '')")
    ap.add_argument("--tint", default="5,10,20,40", help="integration times (s)")
    ap.add_argument("--scaling", default="sqrt", choices=["sqrt", "noise"])
    ap.add_argument("--sat-lon", type=float, default=-85.0)
    ap.add_argument("--in-dir", default=os.path.join(REPO, "results/clouds/geocarb_hourly"))
    ap.add_argument("--m2-dir", default=os.path.join(REPO, "results/clouds/merra2"))
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results/clouds/geocarb_precision"))
    ap.add_argument("--curve", default="gert", choices=list(CURVES), help="SNR -> sigma curve")
    a = ap.parse_args()
    global COEF
    COEF = CURVES[a.curve]
    T0 = time.time()
    tints = [float(x) for x in a.tint.split(",")]
    os.makedirs(a.out_dir, exist_ok=True)
    H = xr.open_dataset(os.path.join(a.in_dir, f"hourly_{a.date}.nc"))
    lat, lon = H.lat.values.astype(np.float64), H.lon.values.astype(np.float64)
    day = np.datetime64(a.date)
    import pandas as pd
    modis = Modis(pd.Timestamp(a.date).to_pydatetime())
    ii, jj = modis.index(lat, np.zeros_like(lat))[0], modis.index(np.zeros_like(lon), lon)[1]
    assert np.allclose(modis.lat0 + 0.05 * ii, lat, atol=1e-3) and np.allclose(modis.lon0 + 0.05 * jj, lon, atol=1e-3)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    land = H.land.values
    forest = H.ebf_pct.values >= 70
    vza = view_zenith(LA, LO, a.sat_lon)
    m2 = merra2_day(pd.Timestamp(a.date).to_pydatetime(), a.m2_dir, None)
    li = np.abs(m2.lat.values[:, None] - lat[None, :]).argmin(0)
    lj = np.abs(m2.lon.values[:, None] - lon[None, :]).argmin(0)
    bc = band_constants()
    alb = {g: modis.fill[f"bsa_{bc[COEF[g][3]]['modis']}"][np.ix_(ii, jj)] for g in COEF}
    cell_km2 = (111.32 * 0.05) ** 2 * np.cos(np.radians(LA))
    nt = H.sizes["time"]
    ny, nx = len(lat) // AGG, len(lon) // AGG

    def agg(x):
        return x[:ny * AGG, :nx * AGG].reshape(ny, AGG, nx, AGG).sum((1, 3))

    out = {"n_use": np.zeros((len(SIZES), nt, ny, nx), np.float32)}
    for g in COEF:
        out[f"info_{g}"] = np.zeros((len(SIZES), len(tints), nt, ny, nx), np.float32)
        out[f"hist_{g}"] = np.zeros((len(SIZES), len(tints), 2, 24, len(SIG_BINS[g]) - 1), np.float64)
    times = pd.to_datetime(H.time.values)
    for k in range(nt):
        if not bool(H.scan_ok.values[k]):
            continue
        utc_h = times[k].hour + times[k].minute / 60
        sza = H.sza.isel(time=k).values
        ok = land & np.isfinite(sza) & (sza < 80)
        cosz = np.cos(np.radians(np.where(ok, sza, 0)))
        hi = min(int(utc_h), m2.sizes["time"] - 1)
        aod = m2.TOTEXTTAU.values[hi][np.ix_(li, lj)]
        ang = m2.TOTANGSTR.values[hi][np.ix_(li, lj)]
        airm = 1 / np.where(ok, cosz, 1) + 1 / np.cos(np.radians(vza))
        lst = ((utc_h + LO / 15) % 24).astype(int)
        I = {}
        for g, (_, _, _, band) in COEF.items():
            b = bc[band]
            I[g] = b["F_sun"] * cosz * alb[g] * np.exp(-airm * aod * (b["lam_um"] / 0.55) ** (-ang)) / np.pi
        for si, (sz, (area, suf)) in enumerate(SIZES.items()):
            name = f"p_{TARGET_3X4[a.target] if sz == '3x4' else a.target}{suf}{a.variant}"
            p = H[name].isel(time=k).values.astype(np.float32)
            use = np.where(ok & np.isfinite(p), p, 0) * cell_km2 / area
            out["n_use"][si, k] = agg(use)
            for ti, t in enumerate(tints):
                f = area / REF_AREA * t / REF_T
                for g, (ca, cb, cc, band) in COEF.items():
                    b = bc[band]
                    if a.scaling == "sqrt":
                        snr = I[g] / np.sqrt(b["N0"] ** 2 + b["N1"] * I[g]) * np.sqrt(f)
                    else:
                        snr = f * I[g] / np.sqrt(b["N0"] ** 2 + b["N1"] * f * I[g])
                    sig = sigma_of_snr(np.nan_to_num(snr), ca, cb, cc)
                    good = ok & np.isfinite(I[g]) & (use > 0)
                    w = np.where(good, use, 0)
                    out[f"info_{g}"][si, ti, k] = agg(np.where(good, w / sig ** 2, 0))
                    for zi, zm in enumerate((forest, ~forest)):
                        m = good & zm
                        if not m.any():
                            continue
                        h2, _, _ = np.histogram2d(lst[m], sig[m], bins=[np.arange(25), SIG_BINS[g]], weights=w[m])
                        out[f"hist_{g}"][si, ti, zi] += h2
        print(f"  {times[k]:%H:%M} done ({time.time() - T0:.0f} s)", flush=True)
    clat = lat[:ny * AGG].reshape(ny, AGG).mean(1)
    clon = lon[:nx * AGG].reshape(nx, AGG).mean(1)
    sizes = list(SIZES)
    ds = xr.Dataset(coords=dict(size=sizes, tint=tints, time=H.time.values, lat=clat, lon=clon,
                                zone=["forest", "other"], hour_lst=np.arange(24)))
    ds["n_use"] = (("size", "time", "lat", "lon"), out["n_use"])
    for g in COEF:
        ds[f"info_{g}"] = (("size", "tint", "time", "lat", "lon"), out[f"info_{g}"])
        ds[f"hist_{g}"] = (("size", "tint", "zone", "hour_lst", f"bin_{g}"), out[f"hist_{g}"].astype(np.float32))
        ds = ds.assign_coords({f"bin_{g}": 0.5 * (SIG_BINS[g][1:] + SIG_BINS[g][:-1])})
    ds["footprint_km2"] = ("size", np.array([SIZES[s][0] for s in sizes], np.float32))
    ds["scan_ok"] = ("time", H.scan_ok.values)
    ds.attrs.update(date=a.date, target=a.target, variant=a.variant, scaling=a.scaling, curve=a.curve,
                    curve_coef=str({g: v[:3] for g, v in COEF.items()}), ref_area_km2=REF_AREA,
                    ref_tint_s=REF_T, script="scripts/clouds/geocarb_precision.py",
                    note="random error only; info = usable soundings / sigma^2; sigma units ppm (xco2), ppb (xch4)")
    enc = {v: dict(zlib=True, complevel=4) for v in ds.data_vars}
    tag = "" if (a.target == "qf0_all" and a.scaling == "sqrt") else f"_{a.target}_{a.scaling}"
    tag += "" if a.curve == "gert" else f"_{a.curve}"
    fn = os.path.join(a.out_dir, f"precision_{a.date}{tag}.nc")
    ds.to_netcdf(fn + ".tmp", encoding=enc)
    os.replace(fn + ".tmp", fn)
    print(f"wrote {fn} ({time.time() - T0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
