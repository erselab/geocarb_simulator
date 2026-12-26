#!/usr/bin/env python
"""MODIS MCD43C3 (v061, 0.05 deg CMG) white- and black-sky albedo in bands 2, 6 and 7 over the Americas domain.

Signal-to-noise proxy for OCO-3 / GeoCarb retrievals: band 2 (0.86 um) stands in for the O2 A-band, band 6
(1.64 um) for the weak CO2 band and band 7 (2.13 um) for the strong CO2 band; dark scenes give fewer good
retrievals. MCD43 dailies are fits to a 16-day window, so one file every --step days (default 8) samples it fully.

The analysis environment has no HDF4 reader for Python, so each layer is dumped with the HDF4 `hdp` tool
(native-endian int16, 3600 x 7200, row 0 at 90N, column 0 at 180W) and cropped to the domain.

Output: results/clouds/landcover/mcd43c3_albedo_<start>_<end>.nc with (time, lat, lon) int16 albedo x 1000 for
bsa_b2, bsa_b6, bsa_b7, wsa_b2, wsa_b6, wsa_b7 (fill 32767), plus quality (0 best .. 5 not usable; 255 fill)
and percent snow. Needs an Earthdata login in ~/.netrc.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(__file__))
from oco3_aband_soundings import opener  # noqa: E402

HDP = os.path.join(os.path.dirname(sys.executable), "hdp")
LAYERS = {"bsa_b2": (1, np.int16), "bsa_b6": (5, np.int16), "bsa_b7": (6, np.int16),
          "wsa_b2": (11, np.int16), "wsa_b6": (15, np.int16), "wsa_b7": (16, np.int16),
          "quality": (20, np.uint8), "snow_pct": (23, np.uint8)}
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"


def granule_url(d: date):
    q = (f"{CMR}?short_name=MCD43C3&version=061&temporal={d.isoformat()}T00:00:00Z,{d.isoformat()}T23:59:59Z"
         "&page_size=10")
    for e in json.load(urllib.request.urlopen(q, timeout=120))["feed"]["entry"]:
        if f".A{d.year}{d.timetuple().tm_yday:03d}." in e["title"]:
            for link in e["links"]:
                if link["href"].startswith("https") and link["href"].endswith(".hdf"):
                    return link["href"]
    raise RuntimeError(f"no MCD43C3 granule for {d}")


def process(d: date, op, tmp, rows, cols):
    url = granule_url(d)
    path = os.path.join(tmp, os.path.basename(url))
    for i in range(5):
        try:
            with op.open(url, timeout=600) as r, open(path, "wb") as f:
                f.write(r.read())
            break
        except Exception:
            if i == 4:
                raise
            time.sleep(15 * (i + 1))
    out = {}
    try:
        for name, (idx, dt) in LAYERS.items():
            raw = path + f".{idx}.bin"
            subprocess.run([HDP, "dumpsds", "-i", str(idx), "-d", "-b", "-o", raw, path], check=True,
                           stdout=subprocess.DEVNULL)
            a = np.fromfile(raw, dt)  # hdp -b writes native byte order (checked: Amazon B2 ~0.27, B7 ~0.04)
            os.remove(raw)
            out[name] = a.reshape(3600, 7200)[rows, cols][::-1]  # ascending latitude
    finally:
        os.remove(path)
    return d, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2021-12-01")
    ap.add_argument("--end", default="2022-11-30")
    ap.add_argument("--step", type=int, default=8, help="days between samples")
    ap.add_argument("--lat", default="-60,60")
    ap.add_argument("--lon", default="-135,-15")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out-dir", default="results/clouds/landcover")
    a = ap.parse_args()
    la0, la1 = map(float, a.lat.split(","))
    lo0, lo1 = map(float, a.lon.split(","))
    r0, r1 = int(round((90 - la1) / 0.05)), int(round((90 - la0) / 0.05))
    c0, c1 = int(round((lo0 + 180) / 0.05)), int(round((lo1 + 180) / 0.05))
    rows, cols = slice(r0, r1), slice(c0, c1)
    lat = (90 - 0.05 * (np.arange(r0, r1) + 0.5))[::-1]
    lon = -180 + 0.05 * (np.arange(c0, c1) + 0.5)
    d0, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
    dates = [d0 + timedelta(days=k) for k in range(0, (d1 - d0).days + 1, a.step)]
    tmp = os.path.join(a.tmp, f"mcd43_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    op = opener()
    res, t = {}, time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        for i, (d, out) in enumerate(ex.map(lambda d: process(d, op, tmp, rows, cols), dates), 1):
            res[d] = out
            print(f"  {i}/{len(dates)} {d} ({time.time() - t:.0f} s)", flush=True)
    os.rmdir(tmp)
    times = sorted(res)
    ds = xr.Dataset({k: (("time", "lat", "lon"), np.stack([res[d][k] for d in times])) for k in LAYERS},
                    coords=dict(time=np.array(times, dtype="datetime64[ns]"), lat=lat, lon=lon))
    for k in LAYERS:
        if k.startswith(("bsa", "wsa")):
            ds[k].attrs.update(scale_factor=0.001, _FillValue=np.int16(32767), units="1",
                               long_name=f"MCD43C3 {'black' if k[0] == 'b' else 'white'}-sky albedo, MODIS band {k[-1]}")
    ds["quality"].attrs.update(_FillValue=np.uint8(255), long_name="MCD43C3 Albedo_Quality (0 best ... 5 not usable)")
    ds["snow_pct"].attrs.update(_FillValue=np.uint8(255), long_name="MCD43C3 Percent_Snow")
    ds.attrs.update(source="MODIS MCD43C3 v061 (LP DAAC)", step_days=a.step, script=os.path.relpath(__file__))
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"mcd43c3_albedo_{a.start}_{a.end}.nc")
    # encode raw (already scaled ints); xarray must not rescale
    enc = {k: {"zlib": True, "complevel": 4} for k in LAYERS}
    for k in LAYERS:
        ds[k].encoding.update(enc[k])
    ds.to_netcdf(out + ".part", encoding=enc, format="NETCDF4")  # readers glob *.nc: publish atomically
    os.replace(out + ".part", out)
    print(f"wrote {out}: {len(times)} dates", flush=True)


if __name__ == "__main__":
    main()
