#!/usr/bin/env python
"""Prior covariance and truth-perturbation pool for the ginput-prior 1D retrievals.

delta = GEOS-Carb vNRT profile - ginput (TCCON GGG2020) prior, at the same pool point and time (random land points of
the study domain, 18 UTC, 19 days Feb-Sep 2026; scripts/clouds/geos_carb_profiles.py + ginput_priors.py), both
interpolated in log(p) to the 20 GERT pure-sigma levels (p = sigma * ps, ps = GEOS-Carb surface pressure).
Joint vector [co2 (20), ch4 (20), co (20)] in mol/mol.

Writes results/clouds/geoscarb_prof/profile_prior.nc:
  sigma (lev)                    GERT sigma levels
  delta_mean (j)                 pooled mean of delta (removed from the pool: priors are unbiased against the truth)
  delta (pool, j)                centred deltas: truth profile = ginput prior at the sounding + one random row
  Sa (j, j)                      cov(delta) -> prior covariance of the profile state (cross-gas terms included)
and prints the implied column prior sigmas and the mean column offsets.
"""
import argparse
import glob
import os
import sys

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from geocarb_1d_retrieval import xgas_weights, reference_atmosphere  # noqa: E402

GASES = (("co2", 1e6, "XCO2 ppm"), ("ch4", 1e9, "XCH4 ppb"), ("co", 1e9, "XCO ppb"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gc", default=os.path.join(REPO, "results/clouds/geoscarb_prof"))
    ap.add_argument("--ginput", default=os.path.join(REPO, "results/clouds/ginput_pool"))
    a = ap.parse_args()
    sig = reference_atmosphere(p_surface_pa=100000.0).p_levels / 100000.0
    L = sig.size
    rows, pss = [], []
    for f in sorted(glob.glob(os.path.join(a.gc, "prof_*.nc"))):
        gc = xr.open_dataset(f)
        gi_f = os.path.join(a.ginput, f"ginput_{gc.attrs['date'].replace('-', '')}.nc")
        if not os.path.exists(gi_f):
            print("no ginput for", gc.attrs["date"]); continue
        gi = xr.open_dataset(gi_f)
        for k in range(gc.sizes["point"]):
            j = int(np.flatnonzero(gi["sounding"].values == k)[0])
            ps = float(gc.ps[k]); lp = np.log(sig * ps)
            lgc = np.log(gc.p_mid[k].values); lgi = np.log(gi.pressure_hpa[j].values * 100.0)
            d = []
            for gas, _, _ in GASES:
                v_gc = np.interp(lp, lgc, gc[gas][k].values)
                v_gi = np.interp(lp, lgi, gi[f"{gas}_prior"][j].values)
                d.append(v_gc - v_gi)
            if all(np.all(np.isfinite(x)) for x in d):
                rows.append(np.concatenate(d)); pss.append(ps)
    D = np.array(rows)
    mu = D.mean(0)
    Dc = D - mu
    Sa = np.cov(Dc, rowvar=False)
    ev = np.linalg.eigvalsh(Sa)
    atm = reference_atmosphere(p_surface_pa=float(np.median(pss)))
    print(f"pool: {D.shape[0]} profiles, {L} levels x 3 gases; Sa min eigenvalue {ev.min():.3e} (max {ev.max():.3e})")
    for g, (gas, fac, lab) in enumerate(GASES):
        b = slice(g * L, (g + 1) * L)
        h = xgas_weights(atm, gas)
        print(f"{lab}: mean column offset GEOS-Carb - ginput {h @ mu[b] * fac:+.2f}; column prior sigma "
              f"{np.sqrt(h @ Sa[b, b] @ h) * fac:.2f}; per-level sigma {np.sqrt(np.diag(Sa[b, b])).min() * fac:.2f}-"
              f"{np.sqrt(np.diag(Sa[b, b])).max() * fac:.2f}")
    sd = np.sqrt(np.diag(Sa)); C = Sa / np.outer(sd, sd)
    hc = [xgas_weights(atm, gas) for gas, _, _ in GASES]
    cols = np.array([[hc[g] @ Dc[i, g * L:(g + 1) * L] for g in range(3)] for i in range(Dc.shape[0])])
    print("column correlation (co2, ch4, co):\n", np.corrcoef(cols, rowvar=False).round(2))
    out = xr.Dataset(dict(sigma=("lev", sig), delta_mean=("j", mu), delta=(("pool", "j"), Dc), Sa=(("j", "j2"), Sa),
                          corr=(("j", "j2"), C), ps=("pool", np.array(pss))))
    out.attrs.update(order="j = [co2 lev0..19, ch4 lev0..19, co lev0..19], lev0 = top (sigma 0.001), mol/mol",
                     source="GEOS-Carb vNRT (results/clouds/geoscarb_prof) minus ginput (results/clouds/ginput_pool)",
                     script=os.path.relpath(__file__, REPO))
    out.to_netcdf(os.path.join(a.gc, "profile_prior.nc"))
    print("wrote", os.path.join(a.gc, "profile_prior.nc"))


if __name__ == "__main__":
    main()
