#!/usr/bin/env python
"""Footprint-scale clear-sky statistics from the GOES ABI Clear Sky Mask, by location and local time.

For every ABI full-disk Clear Sky Mask (ABI-L2-ACMF) in a month, a footprint of k x k ABI pixels is centred on
every pixel (a sliding box, so the result does not depend on any scan pattern). The footprint is

    valid   if every pixel in it has a mask value of good quality,
    strict  if every pixel is "clear" (ACM = 0),
    lenient if every pixel is "clear" or "probably clear" (ACM <= 1),
    buffer  if every pixel of the (k+2) x (k+2) box around it is "clear" (strict plus a one-pixel ring,
            a crude guard against cloud edges and adjacency).

Counts of each are summed onto a lat/lon grid (default 0.25 deg) by local mean solar time (half-hour bins), for
daytime footprints only (solar zenith angle at the footprint centre below --sza-max). The clear probability for a
footprint size at a place and local hour is clear / valid.

Footprint size. ABI mask pixels are 56 urad (2 km at the ABI sub-satellite point). A GeoCarb footprint of
s km at its own nadir subtends s / 35786 km, so k ABI pixels ~ a 2k km GeoCarb footprint, and both grow similarly
off nadir. Sizes are therefore given in ABI pixels: k = 1, 2, 3, 5 ~ 2, 4, 6, 10 km.

One process handles one month: files are streamed from the public NOAA bucket (s3 over https, no credentials), each
worker keeps its own accumulator and deletes every file after use; the parent sums the workers' results.

Output: results/clouds/abi_<year>/abi_clear_<sat>_<YYYY-MM>.nc with dimensions (size, lat, lon, hour).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from multiprocessing import Barrier, Pool

import numpy as np
import xarray as xr
from scipy.ndimage import minimum_filter

BUCKET = "https://{sat}.s3.amazonaws.com"
VARIANTS = ("valid", "strict", "lenient", "buffer")


# --------------------------------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------------------------------
def fixed_grid_latlon(x, y, lon0_deg, h_pp, r_eq, r_pol):
    """Geodetic lat/lon [deg] of ABI fixed-grid scan angles x, y [rad] (GOES-R PUG vol. 4, sec. 4.2.8)."""
    X, Y = np.meshgrid(x, y)
    H = h_pp + r_eq
    a = np.sin(X) ** 2 + np.cos(X) ** 2 * (np.cos(Y) ** 2 + (r_eq / r_pol) ** 2 * np.sin(Y) ** 2)
    b = -2.0 * H * np.cos(X) * np.cos(Y)
    c = H ** 2 - r_eq ** 2
    disc = b ** 2 - 4 * a * c
    with np.errstate(invalid="ignore"):
        rs = (-b - np.sqrt(disc)) / (2 * a)
        sx = rs * np.cos(X) * np.cos(Y)
        sy = -rs * np.sin(X)
        sz = rs * np.cos(X) * np.sin(Y)
        lat = np.degrees(np.arctan((r_eq / r_pol) ** 2 * sz / np.sqrt((H - sx) ** 2 + sy ** 2)))
        lon = lon0_deg - np.degrees(np.arctan(sy / (H - sx)))
    lat[disc < 0] = np.nan
    lon[disc < 0] = np.nan
    return lat.astype(np.float32), lon.astype(np.float32)


def solar_terms(t: datetime):
    """Solar declination [rad] and equation of time [min] (NOAA low-precision formulas)."""
    doy = t.timetuple().tm_yday
    g = 2 * np.pi / 365.0 * (doy - 1 + (t.hour - 12) / 24.0)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    return decl, eot


def local_time_and_sza(t: datetime, lat, lon):
    """True local solar time [h, 0-24) and solar zenith angle [deg]."""
    decl, eot = solar_terms(t)
    utc_h = t.hour + t.minute / 60 + t.second / 3600
    lst = np.mod(utc_h + lon / 15.0 + eot / 60.0, 24.0)
    ha = np.radians(15.0 * (lst - 12.0))
    la = np.radians(lat)
    cosz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return lst, np.degrees(np.arccos(np.clip(cosz, -1, 1)))


# --------------------------------------------------------------------------------------------------------------
# file listing and download
# --------------------------------------------------------------------------------------------------------------
def list_month(sat: str, product: str, year: int, month: int):
    """All object keys of one product for one month (S3 ListObjectsV2 over https)."""
    keys = []
    d = datetime(year, month, 1)
    while d.month == month:
        prefix = f"{product}/{d.year}/{d.timetuple().tm_yday:03d}/"
        token = None
        while True:
            url = f"{BUCKET.format(sat=sat)}/?list-type=2&prefix={prefix}"
            if token:
                url += "&continuation-token=" + urllib.parse.quote(token)
            txt = _get(url).decode()
            keys += re.findall(r"<Key>([^<]+)</Key>", txt)
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", txt)
            if not m:
                break
            token = m.group(1)
        d += timedelta(days=1)
    return [k for k in keys if k.endswith(".nc")]


def key_time(key: str) -> datetime:
    """Scan start time from an ABI file name (..._sYYYYJJJHHMMSSs_...)."""
    s = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key).groups()
    return (datetime(int(s[0]), 1, 1, tzinfo=timezone.utc)
            + timedelta(days=int(s[1]) - 1, hours=int(s[2]), minutes=int(s[3]), seconds=int(s[4])))


def _get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:  # network hiccups: back off and retry
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


# --------------------------------------------------------------------------------------------------------------
# per-file processing (runs in workers)
# --------------------------------------------------------------------------------------------------------------
_W = {}


def _init_worker(cfg, barrier):
    """Each worker loads the shared geometry once and keeps its own accumulator."""
    g = np.load(cfg["geom"])
    _W.update(cfg=cfg, lat=g["lat"], lon=g["lon"], cell=g["cell"], rows=slice(*g["rows"]), cols=slice(*g["cols"]),
              acc=np.zeros((len(cfg["sizes"]), len(VARIANTS), cfg["ncell"] * cfg["nhour"]), np.uint32),
              nfiles=0, nskip=0, barrier=barrier)


def _process(key):
    cfg = _W["cfg"]
    path = os.path.join(cfg["tmp"], os.path.basename(key))
    t0 = key_time(key) + timedelta(minutes=5)  # full-disk scans take ~10 min
    try:
        with open(path, "wb") as f:
            f.write(_get(f"{BUCKET.format(sat=cfg['sat'])}/{key}"))
        with xr.open_dataset(path, mask_and_scale=True) as ds:
            acm = ds["ACM"].values[_W["rows"], _W["cols"]]
            dqf = ds["DQF"].values[_W["rows"], _W["cols"]]
    except Exception as e:
        print(f"skip {key}: {e!r}", file=sys.stderr, flush=True)
        _W["nskip"] += 1
        return 0
    finally:
        if os.path.exists(path):
            os.remove(path)

    lat, lon, cell = _W["lat"], _W["lon"], _W["cell"]
    lst, sza = local_time_and_sza(t0, np.nan_to_num(lat), np.nan_to_num(lon))
    day = (sza < cfg["sza_max"]) & (cell >= 0)
    if not day.any():
        return 0
    good = np.isfinite(acm) & (dqf == 0)
    clear = good & (acm == 0)
    lclear = good & (acm <= 1)
    hbin = np.minimum((lst * cfg["nhour"] / 24.0).astype(np.int32), cfg["nhour"] - 1)
    idx = (cell.astype(np.int64) * cfg["nhour"] + hbin)[day]
    n = cfg["ncell"] * cfg["nhour"]
    for i, k in enumerate(cfg["sizes"]):
        fields = (minimum_filter(good, size=k, mode="constant", cval=False),
                  minimum_filter(clear, size=k, mode="constant", cval=False),
                  minimum_filter(lclear, size=k, mode="constant", cval=False),
                  minimum_filter(clear, size=k + 2, mode="constant", cval=False))
        valid = fields[0]
        for j, fld in enumerate(fields):
            w = (fld & valid)[day]
            _W["acc"][i, j] += np.bincount(idx[w], minlength=n).astype(np.uint32)
    _W["nfiles"] += 1
    return 1


def _finish(_):
    """Write this worker's accumulator. Mapped over exactly n_workers items; the barrier makes every call wait
    until all workers have one, so each worker writes its part exactly once."""
    out = os.path.join(_W["cfg"]["tmp"], f"part_{os.getpid()}.npz")
    np.savez(out, acc=_W["acc"], nfiles=_W["nfiles"], nskip=_W["nskip"])
    _W["barrier"].wait(timeout=600)
    return out


# --------------------------------------------------------------------------------------------------------------
def build_geometry(sample_path, grid_deg, lat_lim, lon_lim, out):
    with xr.open_dataset(sample_path) as ds:
        p = ds.goes_imager_projection.attrs
        lat, lon = fixed_grid_latlon(ds.x.values, ds.y.values, p["longitude_of_projection_origin"],
                                     p["perspective_point_height"], p["semi_major_axis"], p["semi_minor_axis"])
    inside = (np.isfinite(lat) & (lat >= lat_lim[0]) & (lat < lat_lim[1]) & (lon >= lon_lim[0]) & (lon < lon_lim[1]))
    r = np.where(inside.any(1))[0]
    c = np.where(inside.any(0))[0]
    rows, cols = (r[0], r[-1] + 1), (c[0], c[-1] + 1)
    lat, lon, inside = (a[rows[0]:rows[1], cols[0]:cols[1]] for a in (lat, lon, inside))
    lat_edges = np.arange(lat_lim[0], lat_lim[1] + 1e-9, grid_deg)
    lon_edges = np.arange(lon_lim[0], lon_lim[1] + 1e-9, grid_deg)
    nlat, nlon = len(lat_edges) - 1, len(lon_edges) - 1
    il = np.floor((np.nan_to_num(lat) - lat_lim[0]) / grid_deg).astype(np.int64)
    jl = np.floor((np.nan_to_num(lon) - lon_lim[0]) / grid_deg).astype(np.int64)
    cell = np.where(inside, il * nlon + jl, -1).astype(np.int32)
    np.savez(out, lat=lat, lon=lon, cell=cell, rows=rows, cols=cols, lat_edges=lat_edges, lon_edges=lon_edges)
    return nlat, nlon


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--sat", default="noaa-goes16")
    ap.add_argument("--product", default="ABI-L2-ACMF")
    ap.add_argument("--sizes", default="1,2,3,5", help="footprint sizes in ABI pixels (k ABI px ~ 2k km GeoCarb)")
    ap.add_argument("--grid-deg", type=float, default=0.25)
    ap.add_argument("--lat", default="-60,60")
    ap.add_argument("--lon", default="-135,-15")
    ap.add_argument("--nhour", type=int, default=48, help="local-time bins per day (48 = half hour)")
    ap.add_argument("--sza-max", type=float, default=80.0)
    ap.add_argument("--every", type=int, default=1, help="use every n-th file (1 = all, 10-min sampling)")
    ap.add_argument("--utc-hours", default="", help="keep only these UTC hours, e.g. 14,18 (tests)")
    ap.add_argument("--max-files", type=int, default=0, help="limit for tests (0 = all)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out-dir", default="results/clouds")
    a = ap.parse_args()

    year, month = map(int, a.month.split("-"))
    sizes = tuple(int(s) for s in a.sizes.split(","))
    tmp = os.path.join(a.tmp, f"abi_{a.month}_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    out_dir = os.path.join(a.out_dir, f"abi_{year}")
    os.makedirs(out_dir, exist_ok=True)

    t = time.time()
    keys = sorted(list_month(a.sat, a.product, year, month))
    if a.utc_hours:
        hrs = {int(h) for h in a.utc_hours.split(",")}
        keys = [k for k in keys if key_time(k).hour in hrs]
    # drop files with no daylight anywhere in the domain (checked on a 1-degree grid), so they are never downloaded
    la, lo = np.meshgrid(np.arange(*map(float, a.lat.split(",")), 1.0), np.arange(*map(float, a.lon.split(",")), 1.0))
    keys = [k for k in keys if (local_time_and_sza(key_time(k) + timedelta(minutes=5), la, lo)[1] < a.sza_max).any()]
    keys = keys[:: a.every]
    if a.max_files:
        keys = keys[: a.max_files]
    print(f"{a.month}: {len(keys)} files ({time.time() - t:.0f} s to list)", flush=True)

    sample = os.path.join(tmp, "sample.nc")
    with open(sample, "wb") as f:
        f.write(_get(f"{BUCKET.format(sat=a.sat)}/{keys[0]}"))
    geom = os.path.join(tmp, "geom.npz")
    nlat, nlon = build_geometry(sample, a.grid_deg, tuple(map(float, a.lat.split(","))),
                                tuple(map(float, a.lon.split(","))), geom)
    os.remove(sample)
    cfg = dict(sat=a.sat, tmp=tmp, geom=geom, sizes=sizes, ncell=nlat * nlon, nhour=a.nhour, sza_max=a.sza_max)

    t = time.time()
    nw = max(1, min(a.workers, len(keys)))
    barrier = Barrier(nw)
    with Pool(nw, initializer=_init_worker, initargs=(cfg, barrier)) as pool:
        done = 0
        for i, ok in enumerate(pool.imap_unordered(_process, keys, chunksize=1), 1):
            done += ok
            if i % 100 == 0 or i == len(keys):
                print(f"  {i}/{len(keys)} files, {done} used, {time.time() - t:.0f} s", flush=True)
        parts = set(pool.map(_finish, range(nw), chunksize=1))
    if len(parts) != nw:
        sys.exit(f"expected {nw} worker parts, got {len(parts)}")

    acc = np.zeros((len(sizes), len(VARIANTS), nlat * nlon * a.nhour), np.uint64)
    nfiles = nskip = 0
    for p in parts:
        z = np.load(p)
        acc += z["acc"]
        nfiles += int(z["nfiles"])
        nskip += int(z["nskip"])
        os.remove(p)
    if nfiles != done:
        sys.exit(f"worker parts cover {nfiles} files but {done} were used: a worker part is missing")

    g = np.load(geom)
    le, oe = g["lat_edges"], g["lon_edges"]
    acc = acc.reshape(len(sizes), len(VARIANTS), nlat, nlon, a.nhour)
    ds = xr.Dataset(
        {v: (("size", "lat", "lon", "hour"), acc[:, j].astype(np.uint32)) for j, v in enumerate(VARIANTS)},
        coords=dict(size=("size", np.array(sizes), {"long_name": "footprint size", "units": "ABI pixels",
                                                    "comment": "k ABI pixels ~ 2k km GeoCarb nadir footprint"}),
                    size_km=("size", 2.0 * np.array(sizes)),
                    lat=0.5 * (le[1:] + le[:-1]), lon=0.5 * (oe[1:] + oe[:-1]),
                    hour=("hour", (np.arange(a.nhour) + 0.5) * 24.0 / a.nhour, {"long_name": "local solar time",
                                                                                 "units": "h"})),
        attrs=dict(source=f"{a.sat} {a.product}", month=a.month, files_used=done, files_skipped=nskip,
                   files_listed=len(keys), sza_max=a.sza_max, every_nth_file=a.every,
                   definitions="valid: all pixels good quality; strict: all ACM=0; lenient: all ACM<=1; "
                               "buffer: all ACM=0 in a (k+2)^2 box; counts are footprint-centre samples",
                   script=os.path.relpath(__file__)))
    enc = {v: {"zlib": True, "complevel": 4} for v in VARIANTS}
    out = os.path.join(out_dir, f"abi_clear_{a.sat.split('-')[-1]}_{a.month}{'_test' if a.max_files else ''}.nc")
    ds.to_netcdf(out, encoding=enc)
    os.remove(geom)
    os.rmdir(tmp)
    print(f"wrote {out}: {done} files used, {nskip} skipped, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
