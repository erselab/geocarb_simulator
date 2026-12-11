#!/usr/bin/env python
"""Pixel-scale clear-sky statistics from ISCCP-H HXG, by location and local time, for comparison with ABI.

ISCCP-H HXG holds one global 0.1-degree map per 3-hourly UTC slot of the pixel-level cloud mask from the
geostationary imagers (GOES-East/West over the Americas). Pixels are about 10 km, sampled; HXG fills grid points
between sampled pixels by replication (`fill_type`), and only observed points (fill_type = 0) are counted here.

For each month-of-year (e.g. July) over a range of years, counts of valid (clear or cloud) and clear pixels in
daytime (solar zenith angle below --sza-max) are summed onto a lat/lon grid (default 0.5 deg) by local solar time
(half-hour bins). Clear probability = clear / valid applies to an ISCCP pixel, i.e. a footprint of roughly 10 km,
and corresponds to ABI footprint size k = 5 pixels (scripts/clouds/abi_clear_footprints.py).

Files are streamed from NCEI and deleted after use.

Output: results/clouds/isccp/isccp_clear_<MM>_<y0>-<y1>.nc with dimensions (lat, lon, hour) and per-year counts.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(__file__))
from abi_clear_footprints import _get, local_time_and_sza  # noqa: E402

BASE = ("https://www.ncei.noaa.gov/data/international-satellite-cloud-climate-project-isccp-h-series-data/"
        "access/isccp/hxg")


def list_month(year, month):
    txt = _get(f"{BASE}/{year}{month:02d}/").decode()
    return sorted(set(re.findall(r'href="(ISCCP\.HXG[^"]+\.nc)"', txt)))


def file_time(name):
    y, m, d, hm = re.search(r"GLOBAL\.(\d{4})\.(\d{2})\.(\d{2})\.(\d{4})", name).groups()
    return datetime(int(y), int(m), int(d), int(hm[:2]), int(hm[2:]), tzinfo=timezone.utc)


_W = {}


def _init(cfg):
    _W.update(cfg=cfg)


def _process(item):
    """Counts for one file: returns (year, valid, clear) flattened over (lat, lon, hour), or None."""
    year, name = item
    cfg = _W["cfg"]
    path = os.path.join(cfg["tmp"], name)
    try:
        with open(path, "wb") as f:
            f.write(_get(f"{BASE}/{year}{name.split('.GLOBAL.')[1][5:7]}/{name}"))
        with xr.open_dataset(path) as ds:
            lat = ds.lat.values
            lon = np.where(ds.lon.values > 180, ds.lon.values - 360, ds.lon.values)
            i = (lat >= cfg["lat"][0]) & (lat < cfg["lat"][1])
            j = (lon >= cfg["lon"][0]) & (lon < cfg["lon"][1])
            cloud = ds.cloud.values[np.ix_(i, j)]
            fill = ds.fill_type.values[np.ix_(i, j)]
    except Exception as e:
        print(f"skip {name}: {e!r}", file=sys.stderr, flush=True)
        return None
    finally:
        if os.path.exists(path):
            os.remove(path)
    LA, LO = np.meshgrid(lat[i], lon[j], indexing="ij")
    lst, sza = local_time_and_sza(file_time(name), LA, LO)
    use = (fill == 0) & (cloud <= 1) & (sza < cfg["sza_max"])
    g = cfg["grid"]
    nlat = int(round((cfg["lat"][1] - cfg["lat"][0]) / g))
    nlon = int(round((cfg["lon"][1] - cfg["lon"][0]) / g))
    il = np.floor((LA - cfg["lat"][0]) / g).astype(np.int64)
    jl = np.floor((LO - cfg["lon"][0]) / g).astype(np.int64)
    hb = np.minimum((lst * cfg["nhour"] / 24.0).astype(np.int64), cfg["nhour"] - 1)
    idx = ((il * nlon + jl) * cfg["nhour"] + hb)[use]
    n = nlat * nlon * cfg["nhour"]
    valid = np.bincount(idx, minlength=n).astype(np.uint32)
    clear = np.bincount(idx[(cloud == 0)[use]], minlength=n).astype(np.uint32)
    return year, valid, clear


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", type=int, required=True)
    ap.add_argument("--years", default="2007-2016")
    ap.add_argument("--grid-deg", type=float, default=0.5)
    ap.add_argument("--lat", default="-60,60")
    ap.add_argument("--lon", default="-135,-15")
    ap.add_argument("--nhour", type=int, default=48)
    ap.add_argument("--sza-max", type=float, default=80.0)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out-dir", default="results/clouds")
    a = ap.parse_args()

    y0, y1 = map(int, a.years.split("-"))
    years = list(range(y0, y1 + 1))
    lat_lim = tuple(map(float, a.lat.split(",")))
    lon_lim = tuple(map(float, a.lon.split(",")))
    tmp = os.path.join(a.tmp, f"isccp_{a.month:02d}_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    out_dir = os.path.join(a.out_dir, "isccp")
    os.makedirs(out_dir, exist_ok=True)

    la, lo = np.meshgrid(np.arange(*lat_lim, 1.0), np.arange(*lon_lim, 1.0))
    items = []
    for y in years:
        for name in list_month(y, a.month):
            if (local_time_and_sza(file_time(name), la, lo)[1] < a.sza_max).any():
                items.append((y, name))
    if a.max_files:
        items = items[: a.max_files]
    print(f"month {a.month:02d}, {y0}-{y1}: {len(items)} daytime files", flush=True)

    nlat = int(round((lat_lim[1] - lat_lim[0]) / a.grid_deg))
    nlon = int(round((lon_lim[1] - lon_lim[0]) / a.grid_deg))
    n = nlat * nlon * a.nhour
    valid = np.zeros((len(years), n), np.uint32)
    clear = np.zeros((len(years), n), np.uint32)
    nfiles = np.zeros(len(years), np.int32)
    cfg = dict(tmp=tmp, lat=lat_lim, lon=lon_lim, grid=a.grid_deg, nhour=a.nhour, sza_max=a.sza_max)
    t = time.time()
    done = 0
    with Pool(max(1, min(a.workers, len(items))), initializer=_init, initargs=(cfg,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_process, items), 1):
            if r is not None:
                k = years.index(r[0])
                valid[k] += r[1]
                clear[k] += r[2]
                nfiles[k] += 1
                done += 1
            if i % 100 == 0 or i == len(items):
                print(f"  {i}/{len(items)} files, {done} used, {time.time() - t:.0f} s", flush=True)
    os.rmdir(tmp)

    shp = (len(years), nlat, nlon, a.nhour)
    le = lat_lim[0] + a.grid_deg * np.arange(nlat + 1)
    oe = lon_lim[0] + a.grid_deg * np.arange(nlon + 1)
    ds = xr.Dataset(
        dict(valid=(("year", "lat", "lon", "hour"), valid.reshape(shp)),
             clear=(("year", "lat", "lon", "hour"), clear.reshape(shp)),
             files=(("year",), nfiles)),
        coords=dict(year=years, lat=0.5 * (le[1:] + le[:-1]), lon=0.5 * (oe[1:] + oe[:-1]),
                    hour=("hour", (np.arange(a.nhour) + 0.5) * 24.0 / a.nhour,
                          {"long_name": "local solar time", "units": "h"})),
        attrs=dict(source="ISCCP-H HXG v01r00 (NCEI)", month=a.month, years=a.years, sza_max=a.sza_max,
                   files_used=done, files_listed=len(items),
                   definitions="valid: observed (fill_type=0) pixel with cloud mask clear or cloud; clear: cloud=0",
                   script=os.path.relpath(__file__)))
    enc = {v: {"zlib": True, "complevel": 4} for v in ("valid", "clear")}
    out = os.path.join(out_dir, f"isccp_clear_{a.month:02d}_{a.years}{'_test' if a.max_files else ''}.nc")
    ds.to_netcdf(out, encoding=enc)
    print(f"wrote {out}: {done} files used, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
