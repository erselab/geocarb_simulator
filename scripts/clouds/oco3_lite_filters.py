#!/usr/bin/env python
"""OCO-3 v11r Lite quality-filter attribution: the xco2_quality_flag bit flags and every filter variable, for one month.

xco2_quality_flag is a set of thresholds on retrieval and preprocessor covariates. The Lite file records which ones
a sounding failed in xco2_qf_bitflag (uint64): bit i is set when the i-th variable of its qf_variables attribute is
outside its allowed range (bit 0 = co2_ratio_bc, ..., 36 variables in v11r), and the coarse grouping in
xco2_qf_simple_bitflag (bits 0 direct exclusion, 1 signal, 2 preprocessor, 3 surface reflectivity, 4 cloud+aerosol,
5 fit quality, 6 other retrieval variables). Both are kept, with the filter variables and a few extra aerosol /
meteorology retrievals, keyed by sounding_id so they join onto results/clouds/oco3/oco3_lite_<YYYY-MM>.npz.

Output: results/clouds/oco3/oco3_litefilt_<YYYY-MM>.npz (+ qf_variables: the bit order, read from the files)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import h5py
import numpy as np

from oco3_aband_soundings import opener
from oco3_lite_soundings import granule_urls

VARS = {  # output name: path in the Lite file (all filter variables of qf_variables, plus extras)
    "sounding_id": "sounding_id", "qf": "xco2_quality_flag", "qf_bits": "xco2_qf_bitflag",
    "qf_simple": "xco2_qf_simple_bitflag", "xco2_uncertainty": "xco2_uncertainty",
    "co2_ratio_bc": "Preprocessors/co2_ratio_bc", "h2o_ratio_bc": "Preprocessors/h2o_ratio_bc",
    "color_slice_noise_ratio_wco2": "Preprocessors/color_slice_noise_ratio_wco2",
    "max_declocking_o2a": "Preprocessors/max_declocking_o2a", "dp_abp": "Preprocessors/dp_abp",
    "xco2_strong_idp": "Preprocessors/xco2_strong_idp", "xco2_weak_idp": "Preprocessors/xco2_weak_idp",
    "altitude_stddev": "Sounding/altitude_stddev", "airmass": "Sounding/airmass", "glint_angle": "Sounding/glint_angle",
    "dp_o2a": "Retrieval/dp_o2a", "dp_sco2": "Retrieval/dp_sco2", "dpfrac": "Retrieval/dpfrac",
    "chi2_wco2": "Retrieval/chi2_wco2", "chi2_sco2": "Retrieval/chi2_sco2", "co2_grad_del": "Retrieval/co2_grad_del",
    "albedo_slope_sco2": "Retrieval/albedo_slope_sco2", "albedo_wco2": "Retrieval/albedo_wco2",
    "albedo_sco2": "Retrieval/albedo_sco2",
    "aod_water": "Retrieval/aod_water", "water_height": "Retrieval/water_height", "aod_ice": "Retrieval/aod_ice",
    "ice_height": "Retrieval/ice_height", "aod_dust": "Retrieval/aod_dust", "dust_height": "Retrieval/dust_height",
    "aod_seasalt": "Retrieval/aod_seasalt", "aod_sulfate": "Retrieval/aod_sulfate", "aod_oc": "Retrieval/aod_oc",
    "aod_bc": "Retrieval/aod_bc", "aod_strataer": "Retrieval/aod_strataer", "aod_total": "Retrieval/aod_total",
    "dws": "Retrieval/dws", "eof1_3_rel": "Retrieval/eof1_3_rel", "eof2_2_rel": "Retrieval/eof2_2_rel",
    "eof3_1_rel": "Retrieval/eof3_1_rel", "eof3_2_rel": "Retrieval/eof3_2_rel", "rms_rel_wco2": "Retrieval/rms_rel_wco2",
    "fs_rel": "Retrieval/fs_rel", "deltaT": "Retrieval/deltaT", "s32": "Retrieval/s32",
    "windspeed": "Retrieval/windspeed", "windspeed_apriori": "Retrieval/windspeed_apriori",
    "tcwv": "Retrieval/tcwv", "psurf": "Retrieval/psurf", "psurf_apriori": "Retrieval/psurf_apriori",
}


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
    try:
        with h5py.File(path, "r") as f:
            lat, lon = f["latitude"][...], f["longitude"][...]
            keep = (lat >= lat_lim[0]) & (lat < lat_lim[1]) & (lon >= lon_lim[0]) & (lon < lon_lim[1])
            out = {k: f[v][...][keep] for k, v in VARS.items()}
            qv = f["xco2_qf_bitflag"].attrs["qf_variables"]
            qv = qv[0] if not isinstance(qv, (str, bytes)) else qv
            qv = qv.decode() if isinstance(qv, bytes) else str(qv)
    finally:
        os.remove(path)
    return out, qv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--short-name", default="OCO3_L2_Lite_FP")
    ap.add_argument("--version", default="11r")
    ap.add_argument("--lat", default="-60,60")
    ap.add_argument("--lon", default="-135,-15")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out-dir", default="results/clouds")
    a = ap.parse_args()
    lat_lim = tuple(map(float, a.lat.split(",")))
    lon_lim = tuple(map(float, a.lon.split(",")))
    urls = granule_urls(a.short_name, a.version, a.month, f"{lon_lim[0]},{lat_lim[0]},{lon_lim[1]},{lat_lim[1]}")
    print(f"{a.month}: {len(urls)} Lite files", flush=True)
    tmp = os.path.join(a.tmp, f"oco3litefilt_{a.month}_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    op = opener()
    parts, qvs, failed = [], set(), []
    with ThreadPoolExecutor(a.threads) as ex:
        futs = {ex.submit(fetch, op, u, tmp, lat_lim, lon_lim): u for u in urls}
        for fu in as_completed(futs):
            try:
                p, qv = fu.result()
                parts.append(p)
                qvs.add(qv)
            except Exception as e:  # noqa: BLE001
                failed.append(futs[fu])
                print(f"failed {os.path.basename(futs[fu])}: {e!r}", file=sys.stderr, flush=True)
    os.rmdir(tmp)
    if len(qvs) > 1:
        print(f"WARNING: bit order differs between files: {qvs}", file=sys.stderr, flush=True)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}
    out = os.path.join(a.out_dir, "oco3", f"oco3_litefilt_{a.month}.npz")
    np.savez_compressed(out, **data, qf_variables=np.array([s.strip() for s in sorted(qvs)[0].split(",")]),
                        granules=np.array([os.path.basename(u) for u in urls]),
                        failed=np.array(failed, dtype="U200"), short_name=a.short_name, version=a.version)
    print(f"wrote {out}: {len(data.get('qf', []))} retrievals from {len(parts)} files, {len(failed)} failed", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
