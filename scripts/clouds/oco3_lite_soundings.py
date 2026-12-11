#!/usr/bin/env python
"""Per-sounding OCO-3 Lite (OCO3_L2_Lite_FP v11r) selection and quality flags in the GeoCarb domain, for one month.

Two kinds of record are kept, both keyed by sounding_id so they join onto the ABP/IDP files
(scripts/clouds/oco3_aband_soundings.py):

  sel_*   every L1b sounding in the Lite file's L1b group (frames x 8) with its L2FP selection flag
          (0 = selected for full-physics retrieval, otherwise not), i.e. what the operational cloud screening
          let through. The L1b group has no sounding_id; it is rebuilt as YYYYMMDD * 1e8 + hhmmssm * 10 + footprint.
  (rest)  every sounding that has a full-physics retrieval in the Lite file, with xco2_quality_flag (0 good) and
          a few retrieval / preprocessor diagnostics useful as predictors or for checking signal-to-noise.

Output: results/clouds/oco3/oco3_lite_<YYYY-MM>.npz
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import h5py
import numpy as np

from oco3_aband_soundings import CMR, opener

LITE = {  # output name: path in the Lite file
    "sounding_id": "sounding_id", "lat": "latitude", "lon": "longitude", "sza": "solar_zenith_angle",
    "qf": "xco2_quality_flag", "xco2": "xco2", "xco2_raw": "Retrieval/xco2_raw",
    "mode": "Sounding/operation_mode", "land": "Sounding/land_fraction", "surface_type": "Retrieval/surface_type",
    "snr_o2a": "Sounding/snr_o2a", "snr_wco2": "Sounding/snr_wco2", "snr_sco2": "Sounding/snr_sco2",
    "albedo_o2a": "Retrieval/albedo_o2a", "albedo_wco2": "Retrieval/albedo_wco2", "albedo_sco2": "Retrieval/albedo_sco2",
    "aod_total": "Retrieval/aod_total", "dp": "Retrieval/dp", "co2_ratio": "Preprocessors/co2_ratio",
    "h2o_ratio": "Preprocessors/h2o_ratio", "dp_abp": "Preprocessors/dp_abp",
}


def granule_urls(short_name, version, month, bbox):
    y, m = map(int, month.split("-"))
    end = f"{y + (m == 12)}-{m % 12 + 1:02d}-01T00:00:00Z"
    q = (f"{CMR}?short_name={short_name}&version={version}&temporal={y}-{m:02d}-01T00:00:00Z,{end}"
         f"&bounding_box={bbox}&page_size=2000")
    urls = [r["URL"] for it in json.load(urllib.request.urlopen(q, timeout=120))["items"]
            for r in it["umm"]["RelatedUrls"]
            if r.get("Type") == "GET DATA" and r["URL"].startswith("https") and r["URL"].endswith(".nc4")]
    # the temporal query also returns the last file of the previous month: keep only this month's days
    tag = f"_{y % 100:02d}{m:02d}"
    return sorted({u for u in urls if tag in os.path.basename(u)})


def fetch(op, url, tmp, lat_lim, lon_lim, tries=5):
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
    yymmdd = re.search(r"LtCO2_(\d{6})_", url).group(1)
    try:
        with h5py.File(path, "r") as f:
            lat, lon = f["latitude"][...], f["longitude"][...]
            keep = (lat >= lat_lim[0]) & (lat < lat_lim[1]) & (lon >= lon_lim[0]) & (lon < lon_lim[1])
            out = {k: f[v][...][keep] for k, v in LITE.items()}
            g = f["L1b"]
            slat, slon = g["latitude"][...], g["longitude"][...]
            t = g["time"][...].astype(np.int64)  # hhmmssm, per frame
            sid = (int("20" + yymmdd) * 10**8 + t[:, None] * 10 + np.arange(1, 9)[None, :])
            sk = (slat >= lat_lim[0]) & (slat < lat_lim[1]) & (slon >= lon_lim[0]) & (slon < lon_lim[1])
            out.update(sel_sounding_id=sid[sk].astype(np.uint64), sel_flag=g["selection_flag_sel"][...][sk],
                       sel_l1b_qual=g["sounding_l1b_quality_flag"][...][sk], sel_mode=g["operation_mode"][...][sk])
    finally:
        os.remove(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--short-name", default="OCO3_L2_Lite_FP")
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
    urls = granule_urls(a.short_name, a.version, a.month, f"{lon_lim[0]},{lat_lim[0]},{lon_lim[1]},{lat_lim[1]}")
    if a.max_files:
        urls = urls[: a.max_files]
    print(f"{a.month}: {len(urls)} Lite files", flush=True)
    tmp = os.path.join(a.tmp, f"oco3lite_{a.month}_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    op = opener()
    parts, failed = [], []
    with ThreadPoolExecutor(a.threads) as ex:
        futs = {ex.submit(fetch, op, u, tmp, lat_lim, lon_lim): u for u in urls}
        for fu in as_completed(futs):
            try:
                parts.append(fu.result())
            except Exception as e:
                failed.append(futs[fu])
                print(f"failed {os.path.basename(futs[fu])}: {e!r}", file=sys.stderr, flush=True)
    os.rmdir(tmp)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}
    os.makedirs(os.path.join(a.out_dir, "oco3"), exist_ok=True)
    out = os.path.join(a.out_dir, "oco3", f"oco3_lite_{a.month}{'_test' if a.max_files else ''}.npz")
    np.savez_compressed(out, **data, granules=np.array([os.path.basename(u) for u in urls]),
                        failed=np.array(failed, dtype="U200"), short_name=a.short_name, version=a.version)
    print(f"wrote {out}: {len(data.get('qf', []))} retrievals, {len(data.get('sel_flag', []))} L1b soundings, "
          f"from {len(parts)} files, {len(failed)} failed", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
