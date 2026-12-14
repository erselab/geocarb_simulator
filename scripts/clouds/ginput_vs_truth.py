#!/usr/bin/env python
"""Compare ginput (TCCON GGG2020) prior columns with the GEOS-Carb truth columns of the 1D-retrieval soundings.

ginput 72-layer profiles (results/clouds/ginput/ginput_<date>.nc) are interpolated in log(p) to the GERT levels of
reference_atmosphere(ps_true) and turned into XCO2/XCH4/XCO with the same level weights the retrievals use
(xgas_weights: column_xgas is linear in the level VMRs). Truth = xco2/xch4/xco_true of the scale run
(results/clouds/geocarb_1d/soundings.csv).

Writes results/clouds/ginput/ginput_on_gert.nc (per sounding: level VMRs on GERT levels, prior and truth columns) and
prints prior-minus-truth statistics.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from geocarb_1d_retrieval import xgas_weights, reference_atmosphere  # noqa: E402

GASES = (("co2", 1e6, "xco2"), ("ch4", 1e9, "xch4"), ("co", 1e9, "xco"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(REPO, "results/clouds/ginput"))
    ap.add_argument("--soundings", default=os.path.join(REPO, "results/clouds/geocarb_1d/soundings.csv"))
    a = ap.parse_args()
    snd = pd.read_csv(a.soundings)
    rows, profs = [], []
    for f in sorted(glob.glob(os.path.join(a.dir, "ginput_2*.nc"))):
        d = xr.open_dataset(f)
        date = d.attrs["date"]
        s = snd[snd.date == date].set_index(["chunk", "sounding"])
        for k in range(d.sizes["sounding"]):
            key = (int(d["chunk"].values[k]), int(d["sounding"].values[k]))
            t = s.loc[key]
            atm = reference_atmosphere(p_surface_pa=float(t.ps))
            lp_g = np.log(d.pressure_hpa[k].values * 100.0)          # space-to-surface, increasing
            lp = np.log(atm.p_levels)
            r = dict(date=date, chunk=key[0], sounding=key[1], lat=t.lat, lon=t.lon, ps=t.ps)
            pr = {}
            for gas, fac, x in GASES:
                v = np.interp(lp, lp_g, d[f"{gas}_prior"][k].values)  # constant beyond the ginput range
                h = xgas_weights(atm, gas)
                r[f"{x}_ginput"] = float(h @ v) * fac
                r[f"{x}_true"] = float(t[f"{x}_true"])
                pr[gas] = v
            rows.append(r); profs.append(pr)
    df = pd.DataFrame(rows)
    nlev = len(profs[0]["co2"])
    out = xr.Dataset({c: ("snd", df[c].to_numpy()) for c in df.columns})
    for gas, _, _ in GASES:
        out[f"{gas}_ginput_levels"] = (("snd", "lev"), np.array([p[gas] for p in profs]))
    out.attrs["note"] = "ginput priors on GERT reference_atmosphere(ps) levels (dmf); columns with GERT xgas_weights"
    out.to_netcdf(os.path.join(a.dir, "ginput_on_gert.nc"))
    print(f"{len(df)} soundings on {df.date.nunique()} days (GERT levels: {nlev})")
    for _, _, x in GASES:
        dd = df[f"{x}_ginput"] - df[f"{x}_true"]
        print(f"{x}: ginput - truth  median {dd.median():+.2f}  mean {dd.mean():+.2f}  sd {dd.std():.2f}  "
              f"p5 {dd.quantile(.05):+.2f}  p95 {dd.quantile(.95):+.2f}")


if __name__ == "__main__":
    main()
