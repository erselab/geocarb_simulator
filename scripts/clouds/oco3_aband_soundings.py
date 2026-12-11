#!/usr/bin/env python
"""Per-sounding OCO-3 A-band preprocessor (ABP) cloud flags in the GeoCarb domain, for one month.

OCO-3 (on the ISS, precessing orbit) samples all local times of day, so its A-band cloud screen gives an
independent, diurnally resolved estimate of the clear-sounding fraction at ~2 km footprint scale, from the same
kind of O2 A-band test a GeoCarb retrieval would apply. Compared against ABI clear probabilities
(scripts/clouds/abi_clear_footprints.py).

Granules are found through NASA CMR (bounding box = domain) and downloaded over HTTPS from GES DISC; an Earthdata
login in ~/.netrc is required. Kept per sounding: time, lat, lon, solar zenith, land fraction, operation mode,
quality flag and ABP cloud flag (0 clear, 1 cloudy, 2 not classified). Soundings outside the domain are dropped.

With --short-name OCO3_L2_IMAPDOAS the same is done for the IMAP-DOAS preprocessor (IDP): per sounding the IDP
cloud flag (-2 unusable, -1 not converged, 0 definitely cloudy, 1 probably cloudy, 2 probably clear, 3 very clear) and
the weak/strong-band CO2 and H2O ratios it is based on (the IDP test is the one sensitive to thin cirrus). The two
files are joined on sounding_id.

Output: results/clouds/oco3/oco3_abp_<YYYY-MM>.npz  (or oco3_idp_<YYYY-MM>.npz)
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import h5py
import numpy as np

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"


def opener():
    """urllib opener that logs in to Earthdata with ~/.netrc and keeps the session cookie."""
    import netrc
    login, _, password = netrc.netrc().authenticators("urs.earthdata.nasa.gov")
    pm = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    pm.add_password(None, "https://urs.earthdata.nasa.gov", login, password)
    return urllib.request.build_opener(urllib.request.HTTPBasicAuthHandler(pm),
                                       urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))


def granule_urls(short_name, version, month, bbox):
    y, m = map(int, month.split("-"))
    end = f"{y + (m == 12)}-{m % 12 + 1:02d}-01T00:00:00Z"
    urls, page = [], 1
    while True:
        q = (f"{CMR}?short_name={short_name}&version={version}&temporal={y}-{m:02d}-01T00:00:00Z,{end}"
             f"&bounding_box={bbox}&page_size=2000&page_num={page}")
        items = json.load(urllib.request.urlopen(q, timeout=120))["items"]
        for it in items:
            for r in it["umm"]["RelatedUrls"]:
                if r.get("Type") == "GET DATA" and r["URL"].startswith("https") and r["URL"].endswith(".h5"):
                    urls.append(r["URL"])
        if len(items) < 2000:
            return sorted(set(urls))
        page += 1


def product_fields(short_name):
    """Extra per-sounding datasets for a product, {output name: HDF5 path}."""
    if "IMAPDOAS" in short_name:
        return dict(cloud="DOASCloudScreen/cloud_flag_idp", co2_ratio="DOASCloudScreen/co2_ratio_idp",
                    h2o_ratio="DOASCloudScreen/h2o_ratio_idp")
    return dict(cloud="ABandRetrieval/cloud_flag_abp")


def fetch(op, url, tmp, lat_lim, lon_lim, fields, tries=5):
    path = os.path.join(tmp, os.path.basename(url))
    for i in range(tries):
        try:
            with op.open(url, timeout=300) as r, open(path, "wb") as f:
                f.write(r.read())
            break
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(10 * (i + 1))
    try:
        with h5py.File(path, "r") as f:
            g = f["SoundingGeometry"]
            lat = g["sounding_latitude"][...].ravel()
            lon = g["sounding_longitude"][...].ravel()
            keep = (lat >= lat_lim[0]) & (lat < lat_lim[1]) & (lon >= lon_lim[0]) & (lon < lon_lim[1])
            out = dict(lat=lat[keep], lon=lon[keep],
                       tai93=g["sounding_time_tai93"][...].ravel()[keep],
                       sza=g["sounding_solar_zenith"][...].ravel()[keep],
                       land=g["sounding_land_fraction"][...].ravel()[keep],
                       mode=g["sounding_operation_mode"][...].ravel()[keep].astype("U3"),
                       qual=g["sounding_qual_flag"][...].ravel()[keep],
                       sounding_id=g["sounding_id"][...].ravel()[keep])
            for k, v in fields.items():
                out[k] = f[v][...].ravel()[keep]
    finally:
        os.remove(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--short-name", default="OCO3_L2_ABand")
    ap.add_argument("--version", default="11r")
    ap.add_argument("--lat", default="-60,60")
    ap.add_argument("--lon", default="-135,-15")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out-dir", default="results/clouds")
    a = ap.parse_args()

    lat_lim = tuple(map(float, a.lat.split(",")))
    lon_lim = tuple(map(float, a.lon.split(",")))
    bbox = f"{lon_lim[0]},{lat_lim[0]},{lon_lim[1]},{lat_lim[1]}"
    urls = granule_urls(a.short_name, a.version, a.month, bbox)
    if a.max_files:
        urls = urls[: a.max_files]
    print(f"{a.month}: {len(urls)} granules intersect the domain", flush=True)
    tmp = os.path.join(a.tmp, f"oco3_{a.month}_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    op = opener()
    parts, failed, t = [], [], time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        fields = product_fields(a.short_name)
        futs = {ex.submit(fetch, op, u, tmp, lat_lim, lon_lim, fields): u for u in urls}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                parts.append(fu.result())
            except Exception as e:
                failed.append(futs[fu])
                print(f"failed {os.path.basename(futs[fu])}: {e!r}", file=sys.stderr, flush=True)
            if i % 50 == 0 or i == len(urls):
                print(f"  {i}/{len(urls)} granules, {time.time() - t:.0f} s", flush=True)
    os.rmdir(tmp)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}
    os.makedirs(os.path.join(a.out_dir, "oco3"), exist_ok=True)
    tag = "idp" if "IMAPDOAS" in a.short_name else "abp"
    out = os.path.join(a.out_dir, "oco3", f"oco3_{tag}_{a.month}{'_test' if a.max_files else ''}.npz")
    np.savez_compressed(out, **data, granules=np.array([os.path.basename(u) for u in urls]),
                        failed=np.array(failed, dtype="U200"), short_name=a.short_name, version=a.version)
    n = len(data.get("lat", []))
    print(f"wrote {out}: {n} soundings from {len(parts)} granules, {len(failed)} failed", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
