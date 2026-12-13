#!/usr/bin/env python
"""Hourly MERRA-2 aerosol, cloud and meteorology over the GeoCarb domain, one small netCDF per day.

Candidate predictors of the OCO-3 QF=0 screen that ABI's cloud mask does not see (aerosol load and type, thin
cirrus, moisture, convection, boundary layer), all with a diurnal cycle. Subsets are fetched through the Earthdata
Cloud OPeNDAP service (the GES DISC OPeNDAP server is retired), so only the domain and variables are transferred.

  M2T1NXAER  TOTEXTTAU TOTANGSTR DUEXTTAU OCEXTTAU BCEXTTAU SUEXTTAU SSEXTTAU     (550 nm AOD by species)
  M2T1NXRAD  CLDHGH CLDMID CLDLOW CLDTOT TAUHGH TAUMID TAULOW                    (cloud fraction, optical depth)
  M2T1NXSLV  TQV TQI TQL PS U10M V10M T2M OMEGA500 CLDPRS                         (water/ice/liquid paths, ...)
  M2T1NXFLX  PBLH PRECCON PRECTOT

Hourly means centred at HH:30 UTC, 0.5 x 0.625 deg, lat -37..22, lon -87.5..-27.5.
Output: results/clouds/merra2_hourly/m2h_<YYYYMMDD>.nc (float32, zlib)

    python scripts/clouds/merra2_hourly.py --days results/clouds/training_days.txt [--extra 2026-05-19 ...]
"""
import argparse
import os
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from oco3_aband_soundings import opener  # noqa: E402

OUT = f"{ROOT}/results/clouds/merra2_hourly"
COLL = {  # short name: (CMR concept id, file tag, variables)
    "M2T1NXAER": ("C1276812830-GES_DISC", "tavg1_2d_aer_Nx",
                  ["TOTEXTTAU", "TOTANGSTR", "DUEXTTAU", "OCEXTTAU", "BCEXTTAU", "SUEXTTAU", "SSEXTTAU"]),
    "M2T1NXRAD": ("C1276812851-GES_DISC", "tavg1_2d_rad_Nx",
                  ["CLDHGH", "CLDMID", "CLDLOW", "CLDTOT", "TAUHGH", "TAUMID", "TAULOW"]),
    "M2T1NXSLV": ("C1276812863-GES_DISC", "tavg1_2d_slv_Nx",
                  ["TQV", "TQI", "TQL", "PS", "U10M", "V10M", "T2M", "OMEGA500", "CLDPRS"]),
    "M2T1NXFLX": ("C1276812838-GES_DISC", "tavg1_2d_flx_Nx", ["PBLH", "PRECCON", "PRECTOT"]),
}
ILAT, ILON = (106, 224), (148, 244)  # lat = -90 + 0.5 i, lon = -180 + 0.625 j


def stream(day):
    y = day.year
    return 100 if y < 1992 else 200 if y < 2001 else 300 if y < 2011 else 400


def fetch(op, short, day, tmp):
    cid, tag, vars_ = COLL[short]
    sl = f"[0:1:23][{ILAT[0]}:1:{ILAT[1]}][{ILON[0]}:1:{ILON[1]}]"
    ce = ";".join([f"/{v}{sl}" for v in vars_] + [f"/lat[{ILAT[0]}:1:{ILAT[1]}]", f"/lon[{ILON[0]}:1:{ILON[1]}]",
                                                   "/time"])
    last = None
    for s in (stream(day), stream(day) + 1):  # reprocessed months are stream 401
        g = f"{short}.5.12.4:MERRA2_{s}.{tag}.{day:%Y%m%d}.nc4"
        url = (f"https://opendap.earthdata.nasa.gov/collections/{cid}/granules/{g}.dap.nc4?dap4.ce="
               + urllib.parse.quote(ce, safe="/:"))
        for i in range(5):
            try:
                b = op.open(url, timeout=600).read()
                p = os.path.join(tmp, f"{short}_{day:%Y%m%d}.nc")
                open(p, "wb").write(b)
                with xr.open_dataset(p) as ds:
                    return ds.load()
            except Exception as e:  # noqa: BLE001
                last = e
                if getattr(e, "code", None) in (400, 404):
                    break  # wrong stream: try the next one
                time.sleep(15 * (i + 1))
    raise RuntimeError(f"{short} {day:%Y-%m-%d}: {last}")


def one_day(day, tmp):
    out = f"{OUT}/m2h_{day:%Y%m%d}.nc"
    if os.path.exists(out):
        return out, "exists"
    op = opener()
    parts = [fetch(op, s, day, tmp) for s in COLL]
    ds = xr.merge([p.drop_attrs() for p in parts], compat="override", join="exact")
    for v in ds.data_vars:
        ds[v].attrs = parts[[v in p for p in parts].index(True)][v].attrs
    ds.attrs = dict(title="MERRA-2 hourly subset for the GeoCarb domain (QF=0 predictor study)",
                    source="Earthdata Cloud OPeNDAP, " + ", ".join(COLL), created=pd.Timestamp.now().isoformat())
    enc = {v: dict(zlib=True, complevel=4, dtype="float32") for v in ds.data_vars}
    ds.to_netcdf(out + ".part", encoding=enc)
    os.replace(out + ".part", out)
    for s in COLL:
        p = os.path.join(tmp, f"{s}_{day:%Y%m%d}.nc")
        if os.path.exists(p):
            os.remove(p)
    return out, "written"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", help="file of day numbers since 1993-01-01 (as in the training tables)")
    ap.add_argument("--extra", nargs="*", default=[], help="additional dates YYYY-MM-DD")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    a = ap.parse_args()
    days = set(pd.Timestamp(x) for x in a.extra)
    if a.days:
        days |= set(pd.Timestamp("1993-01-01") + pd.to_timedelta(np.loadtxt(a.days, dtype=int), "D"))
    days = sorted(days)
    os.makedirs(OUT, exist_ok=True)
    print(f"{len(days)} days -> {OUT}", flush=True)
    bad, t0 = [], time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        futs = {ex.submit(one_day, d, a.tmp): d for d in days}
        for k, f in enumerate(as_completed(futs), 1):
            d = futs[f]
            try:
                _, st = f.result()
            except Exception as e:  # noqa: BLE001
                bad.append(d)
                print(f"FAILED {d:%Y-%m-%d}: {e}", flush=True)
                continue
            if k % 25 == 0 or k == len(days):
                print(f"{k}/{len(days)} done ({time.time() - t0:.0f} s)", flush=True)
    print(f"finished: {len(days) - len(bad)} ok, {len(bad)} failed", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
