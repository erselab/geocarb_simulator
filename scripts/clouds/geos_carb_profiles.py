#!/usr/bin/env python
"""GEOS-Carb vNRT CO2/CH4/CO profiles at random land points of the study domain, one 3-hourly field per call.

Pool for the prior covariance and truth profiles of the profile-state 1D retrievals:
  Sa = cov(GEOS-Carb - ginput) on GERT levels, truth = ginput prior at the sounding + a draw from that pool.

Reads one vNRT file (0.125 deg, 72 levels; CO2, CH4, CO, QW, PS) over HTTP range requests (geos_carb.HTTPRangeFile),
keeps --n random land points (land mask of results/clouds/geocarb_scene/scene_<date>.nc, nearest GEOS-Carb cell) and
writes results/clouds/geoscarb_prof/prof_<date>_<HH>.nc:
  co2, ch4, co (mol/mol, as stored), qw (kg/kg), p_mid (Pa; layer mid pressure from scripts/clouds/geos72_dak_dbk.txt,
  p_top = 1 Pa), delp (Pa), ps (Pa); level 1 = top.
It also appends nothing to any shared file: build the ginput sounding list with --pool-csv after all days are done.
"""
import argparse
import glob
import os
import sys
import time
from datetime import datetime, timedelta

import h5py
import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from geos_carb import BOX, URLS, HTTPRangeFile  # noqa: E402

P_TOP = 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date")
    ap.add_argument("--hour", type=int, default=18)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", default=os.path.join(REPO, "results/clouds/geoscarb_prof"))
    ap.add_argument("--pool-csv", action="store_true", help="write <out>/pool.csv (ginput sounding list) and exit")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.pool_csv:
        rows = []
        for f in sorted(glob.glob(os.path.join(a.out, "prof_*.nc"))):
            d = xr.open_dataset(f)
            rows.append(pd.DataFrame(dict(date=d.attrs["date"], chunk=0, sounding=np.arange(d.sizes["point"]),
                                          time=pd.Timestamp(d.attrs["time"]), lat=d.lat.values, lon=d.lon.values,
                                          xco2_true=np.nan, xch4_true=np.nan, xco_true=np.nan, ps=d.ps.values)))
        pd.concat(rows).to_csv(os.path.join(a.out, "pool.csv"), index=False)
        print("pool.csv:", sum(len(r) for r in rows), "points")
        return
    T0 = time.time()
    t = datetime.fromisoformat(a.date) + timedelta(hours=a.hour)
    out = os.path.join(a.out, f"prof_{t:%Y%m%d_%H}.nc")
    if os.path.exists(out):
        print("exists", out); return
    sc = xr.open_dataset(os.path.join(REPO, f"results/clouds/geocarb_scene/scene_{a.date}.nc"))
    land = sc["land"].values.astype(bool)
    rng = np.random.default_rng(int(a.date.replace("-", "")) * 100 + a.hour)
    iy, ix = np.nonzero(land)
    k = rng.choice(iy.size, size=min(a.n, iy.size), replace=False)
    plat, plon = sc.lat.values[iy[k]], sc.lon.values[ix[k]]

    fh = HTTPRangeFile(URLS["vNRT"].format(t=t))
    with h5py.File(fh, "r") as f:
        lat, lon = f["lat"][...], f["lon"][...]
        i = np.where((lat >= BOX[0]) & (lat <= BOX[1]))[0]
        j = np.where((lon >= BOX[2]) & (lon <= BOX[3]))[0]
        si, sj = slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1)
        glat, glon = lat[si], lon[sj]
        gi = np.array([int(np.argmin(np.abs(glat - v))) for v in plat])
        gj = np.array([int(np.argmin(np.abs(glon - v))) for v in plon])
        zl = f["ZL"][0, [0, -1], si, sj]
        assert np.nanmean(zl[0]) > np.nanmean(zl[1]), "expected level 1 = top"
        fields = {}
        for v in ("CO2", "CH4", "CO", "QW"):
            if v not in f:                     # some early-Feb 2026 vNRT files have no QW (not needed for Sa)
                fields[v.lower()] = np.full((gi.size, 72), np.nan); continue
            a3 = f[v][0, :, si, sj]
            fields[v.lower()] = a3[:, gi, gj].T.astype(np.float64)        # (point, lev)
        ps = f["PS"][0, si, sj][gi, gj].astype(np.float64)
        gb = fh.nbytes / 1e9
    c = np.loadtxt(os.path.join(HERE, "geos72_dak_dbk.txt"))
    delp = c[None, :, 0] + c[None, :, 1] * ps[:, None]
    p_edge = P_TOP + np.concatenate([np.zeros((ps.size, 1)), np.cumsum(delp, 1)], 1)
    p_mid = 0.5 * (p_edge[:, 1:] + p_edge[:, :-1])
    ds = xr.Dataset({k_: (("point", "lev"), v) for k_, v in fields.items()},
                    coords=dict(point=np.arange(ps.size), lev=np.arange(1, 73)))
    ds["p_mid"] = (("point", "lev"), p_mid); ds["delp"] = (("point", "lev"), delp)
    ds["ps"] = ("point", ps); ds["lat"] = ("point", glat[gi]); ds["lon"] = ("point", glon[gj])
    ds["land_lat"] = ("point", plat); ds["land_lon"] = ("point", plon)
    ds.attrs.update(date=a.date, time=f"{t:%Y-%m-%dT%H:%M}", source=URLS["vNRT"].format(t=t),
                    script=os.path.relpath(__file__, REPO), levels="GEOS 72, level 1 = top",
                    note="co2/ch4/co as stored in vNRT (mol/mol); p_mid from geos72_dak_dbk.txt with p_top = 1 Pa")
    ds.to_netcdf(out + ".part"); os.replace(out + ".part", out)
    print(f"wrote {out}: {ps.size} points, {gb:.1f} GB read ({time.time() - T0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
