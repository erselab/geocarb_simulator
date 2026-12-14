#!/usr/bin/env python
"""TCCON GGG2020 a priori profiles (ginput, Laughner et al. 2023) for the 1D-retrieval soundings, one day per call.

Run with the separate `ginput` conda env (ginput itself is used from source at $GINPUT_ROOT, default
/scratch/scrowel3_lab/ginput):
    ~/miniforge3/envs/ginput/bin/python scripts/clouds/ginput_priors.py --date 2026-08-12

Soundings: results/clouds/geocarb_1d/soundings.csv (date, chunk, sounding, time, lat, lon, ...), the soundings of the
scale-state 1D run, so the priors pair with both the scale and the profile runs.

Inputs, all from the NCCS GEOS FP OPeNDAP server (no whole-file downloads):
  * Sounding meteorology (ginput "geocarb" resampled-met layout, space-to-surface, 72 GEOS levels): EPV, T, PL, H, PHIS
    from inst3_3d_asm_Nv; TROPPB, TROPT from inst3_2d_asm_Nx; CO from inst3_3d_chm_Nv. Nearest 0.25 x 0.3125 deg column,
    linear in time between the bracketing 3-hourly fields.
  * Equivalent latitude: ginput builds EqL(PV, theta) from global native-level DELP, EPV, T. These are read every 4th
    point (1 x 1.25 deg) and written as reduced GEOS.fp.asm.inst3_3d_asm_Nv.<YYYYMMDD_HHMM>.V01.nc4 files (cached).
    Checked on 2018-01-01 18Z against the full 0.25 deg file: EqL differences SD 0.25 deg, p99 0.3 deg above 380 K,
    1.9 deg at 300-380 K.
  * MLO/SMO records: NOAA monthly flask files (getnoaa, through Dec 2025) at --records/{ML,SMO}_monthly_obs_{gas}.txt;
    no MLO/SMO truncation (the record is used as observed).
OPeNDAP time index = (t - 2017-12-01 00Z) / 3 h (verified against a portal file; the GrADS "days since 1-1-1" axis is
off by 2 days when decoded with cftime).

Output: results/clouds/ginput/ginput_<date>.nc with per-sounding 72-level profiles (space-to-surface) of the CO2 (ppm),
CH4 (ppb), CO (ppb) priors, pressure (hPa), altitude (km), plus the ginput HDF5 (priors_<date>.h5) and met file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time

import h5py
import netCDF4
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.environ.get("GINPUT_ROOT", "/scratch/scrowel3_lab/ginput"))
from ginput.priors import acos_interface as aci  # noqa: E402
from ginput.common_utils.versioning import GeosSource  # noqa: E402

# ginput's satellite interface never sets mod_data['constants']['co_source'], so the GeoCarb CO prior fails with
# "Unknown CO source: UNKNOWN". Our CO profiles are GEOS FP, so tag them as such (ginput source left unmodified).
_orig_construct = aci._construct_mod_dict


def _construct_mod_dict_fp(acos_data_dict, i_sounding, i_foot):
    d = _orig_construct(acos_data_dict, i_sounding, i_foot)
    d.setdefault("constants", {})["co_source"] = GeosSource.FP
    return d


aci._construct_mod_dict = _construct_mod_dict_fp

DODS = "https://opendap.nccs.nasa.gov/dods/GEOS-5/fp/0.25_deg/assim/"
BASE_T = dt.datetime(2017, 12, 1)
G0 = 9.80665
STRIDE = 4


def tindex(t):
    s = (t - BASE_T).total_seconds()
    assert s % 10800 == 0
    return int(s // 10800)


def opendap(coll, tries=6):
    for k in range(tries):
        try:
            return netCDF4.Dataset(DODS + coll)
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))


# Plausible ranges: OPeNDAP occasionally returns garbage without raising (seen: EPV +/-3e38, T all zeros).
PLAUSIBLE = dict(delp=(0.0, 1e4), epv=(-1e3, 1e3), t=(100.0, 400.0), pl=(0.0, 1.2e5), h=(-1e3, 1e6),
                 co=(0.0, 1e-4), phis=(-1e4, 1e5), troppb=(0.0, 1.2e5), tropt=(100.0, 400.0))


def read(ds, var, idx, tries=6):
    """Read with retries on I/O errors and on implausible values (re-read once per try)."""
    for k in range(tries):
        try:
            a = np.asarray(ds[var][idx], dtype=np.float64)
            lo, hi = PLAUSIBLE.get(var, (-np.inf, np.inf))
            if np.isfinite(a).all() and a.min() >= lo and a.max() <= hi:
                return a
            msg = f"implausible {var}: min {np.nanmin(a):.3g} max {np.nanmax(a):.3g} nan {np.isnan(a).mean():.3f}"
            if k == tries - 1:
                raise ValueError(msg)
            print("retry:", msg, flush=True)
        except (OSError, RuntimeError):
            if k == tries - 1:
                raise
        time.sleep(10 * (k + 1))


def eqlat_file(t, cache, asm):
    """Reduced global native-level file (DELP, EPV, T every STRIDE points) that ginput's EqL code reads."""
    path = os.path.join(cache, f"GEOS.fp.asm.inst3_3d_asm_Nv.{t:%Y%m%d_%H%M}.V01.nc4")
    if os.path.exists(path):
        return path
    i = tindex(t)
    lat = read(asm, "lat", slice(None, None, STRIDE)); lon = read(asm, "lon", slice(None, None, STRIDE))
    data = {v.upper(): read(asm, v, (i, slice(None), slice(None, None, STRIDE), slice(None, None, STRIDE)))
            for v in ("delp", "epv", "t")}
    tmp = f"{path}.{os.getpid()}.part"   # per-process: two jobs may share the cache
    with netCDF4.Dataset(tmp, "w") as nc:
        nc.createDimension("time", 1); nc.createDimension("lev", 72)
        nc.createDimension("lat", lat.size); nc.createDimension("lon", lon.size)
        nc.createVariable("time", "f8", ("time",))[:] = 0.0
        nc.createVariable("lev", "f8", ("lev",))[:] = np.arange(1, 73)
        nc.createVariable("lat", "f8", ("lat",))[:] = lat
        nc.createVariable("lon", "f8", ("lon",))[:] = lon
        for k, a in data.items():
            v = nc.createVariable(k, "f4", ("time", "lev", "lat", "lon"), zlib=True, complevel=1)
            v[0] = a
        nc.LatitudeResolution = str(0.25 * STRIDE)
        nc.LongitudeResolution = str(0.3125 * STRIDE)
        nc.note = f"GEOS FP {t:%Y-%m-%d %H}Z from NCCS OPeNDAP, every {STRIDE}th point, for ginput equivalent latitude"
    os.replace(tmp, path)
    return path


def sounding_met(snd, times, asm, nx, chm):
    """Nearest-column GEOS FP met at each sounding, linear in time between bracketing 3-hourly fields."""
    # One OPeNDAP request per variable: the box around the day's soundings over all bracketing times (a single-column
    # request costs about as much as the whole-domain box, 3.5 s, so per-sounding reads are ~10x slower).
    lat = read(asm, "lat", slice(None)); lon = read(asm, "lon", slice(None))
    iys = np.array([int(np.argmin(np.abs(lat - v))) for v in snd.lat])
    ixs = np.array([int(np.argmin(np.abs(((lon - v) + 180) % 360 - 180))) for v in snd.lon])
    y0, y1, x0, x1 = iys.min(), iys.max() + 1, ixs.min(), ixs.max() + 1
    i0, i1 = tindex(times[0]), tindex(times[-1]) + 1
    box3 = (slice(i0, i1), slice(None), slice(y0, y1), slice(x0, x1))
    box2 = (slice(i0, i1), slice(y0, y1), slice(x0, x1))
    f = dict(epv=read(asm, "epv", box3), t=read(asm, "t", box3), pl=read(asm, "pl", box3), h=read(asm, "h", box3),
             co=read(chm, "co", box3), phis=read(asm, "phis", box2), troppb=read(nx, "troppb", box2),
             tropt=read(nx, "tropt", box2))
    n = len(snd)
    out = {k: np.full((n, 72), np.nan) for k in ("epv", "t", "pl", "h", "co")}
    out.update({k: np.full(n, np.nan) for k in ("phis", "troppb", "tropt")})
    for j, r in enumerate(snd.itertuples()):
        t = pd.Timestamp(r.time).to_pydatetime()
        k0 = tindex_floor(t) - i0
        w = (t - (BASE_T + dt.timedelta(hours=3 * (k0 + i0)))).total_seconds() / 10800.0
        y, x = iys[j] - y0, ixs[j] - x0
        for k in out:
            a = f[k]
            out[k][j] = (1 - w) * a[k0, ..., y, x] + w * a[k0 + 1, ..., y, x]
    return out


def tindex_floor(t):
    return int((t - BASE_T).total_seconds() // 10800)


def write_met(path, snd, met):
    n = len(snd)
    tstr = np.array([pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S.000Z").encode() for t in snd.time])
    with h5py.File(path, "w") as h:
        m = h.create_group("Meteorology"); s = h.create_group("SoundingGeometry")
        m["epv_profile_met"] = met["epv"].reshape(n, 1, 72)
        m["temperature_profile_met"] = met["t"].reshape(n, 1, 72)
        m["vector_pressure_levels_met"] = met["pl"].reshape(n, 1, 72)
        m["height_profile_met"] = met["h"].reshape(n, 1, 72)
        m["co_profile_met"] = met["co"].reshape(n, 1, 72)
        m["blended_tropopause_pressure_met"] = met["troppb"].reshape(n, 1)
        m["tropopause_temperature_met"] = met["tropt"].reshape(n, 1)
        m["gph_met"] = (met["phis"] / G0).reshape(n, 1)
        s["sounding_time_string"] = tstr.reshape(n, 1)
        s["sounding_latitude"] = snd.lat.to_numpy(float).reshape(n, 1)
        s["sounding_longitude"] = snd.lon.to_numpy(float).reshape(n, 1)
        s["sounding_qual_flag"] = np.zeros((n, 1), np.int32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--soundings", default=os.path.join(REPO, "results/clouds/geocarb_1d/soundings.csv"))
    ap.add_argument("--records", default="/scratch/scrowel3_lab/ginput_met/noaa_20261214")
    ap.add_argument("--out", default=os.path.join(REPO, "results/clouds/ginput"))
    ap.add_argument("--cache", default="/scratch/scrowel3_lab/ginput_met/eqlat_cache")
    ap.add_argument("--nprocs", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.cache, exist_ok=True)
    t_start = time.time()

    snd = pd.read_csv(a.soundings, parse_dates=["time"])
    snd = snd[snd.date == a.date].sort_values(["chunk", "sounding"]).reset_index(drop=True)
    if snd.empty:
        sys.exit(f"no soundings for {a.date}")
    times = sorted({BASE_T + dt.timedelta(hours=3 * k) for t in snd.time
                    for k in (tindex_floor(t.to_pydatetime()), tindex_floor(t.to_pydatetime()) + 1)})

    asm, nx, chm = opendap("inst3_3d_asm_Nv"), opendap("inst3_2d_asm_Nx"), opendap("inst3_3d_chm_Nv")
    geos_files = [eqlat_file(t, a.cache, asm) for t in times]
    tag = a.date.replace("-", "")
    met_path = os.path.join(a.out, f"met_{tag}.h5"); pri_path = os.path.join(a.out, f"priors_{tag}.h5")
    met_npz = os.path.join(a.out, f"met_{tag}.npz")
    if os.path.exists(met_npz):
        met = dict(np.load(met_npz))
    else:
        met = sounding_met(snd, times, asm, nx, chm)
        np.savez(met_npz, **met)
    write_met(met_path, snd, met)

    aci.acos_interface_main("geocarb", met_path, geos_files, pri_path,
                            mlo_co2_file=os.path.join(a.records, "ML_monthly_obs_{gas}.txt"),
                            smo_co2_file=os.path.join(a.records, "SMO_monthly_obs_{gas}.txt"),
                            truncate_mlo_smo_by=None, nprocs=a.nprocs, include_o2=False)  # O2 group is re-created per gas (ginput bug)

    # Collect the priors into one tidy netCDF (space-to-surface, as in the met file).
    with h5py.File(pri_path, "r") as h:
        groups = {g: {k: h[g][k][:] for k in h[g].keys()} for g in h.keys() if g.endswith("_priors")}
    n = len(snd)
    ds = {"pressure_hpa": met["pl"] / 100.0, "altitude_km": met["h"] / 1000.0}
    for g, d in groups.items():
        gas = g.split("_")[0]
        key = f"{gas}_prior"
        ds[f"{gas}_prior"] = np.asarray(d[key], float).reshape(n, -1)
    with netCDF4.Dataset(os.path.join(a.out, f"ginput_{tag}.nc"), "w") as nc:
        nc.createDimension("sounding", n); nc.createDimension("lev", 72)
        for k in ("chunk", "sounding"):
            nc.createVariable(k, "i4", ("sounding",))[:] = snd[k].to_numpy()
        nc.createVariable("lat", "f8", ("sounding",))[:] = snd.lat.to_numpy()
        nc.createVariable("lon", "f8", ("sounding",))[:] = snd.lon.to_numpy()
        nc.createVariable("time", "f8", ("sounding",))[:] = (snd.time - pd.Timestamp("2000-01-01")).dt.total_seconds()
        nc["time"].units = "seconds since 2000-01-01"
        for k, v in ds.items():
            var = nc.createVariable(k, "f8", ("sounding", "lev")); var[:] = v
        nc.createVariable("troppb_hpa", "f8", ("sounding",))[:] = met["troppb"] / 100.0
        nc.date = a.date; nc.levels = "GEOS 72 layers, space-to-surface"
        nc.source = ("ginput (TCCON GGG2020 priors) geocarb mode, GEOS FP via NCCS OPeNDAP, NOAA MLO/SMO monthly "
                     f"flask records from {a.records}; script scripts/clouds/ginput_priors.py")
    print(f"{a.date}: {n} soundings, {len(times)} GEOS times, {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
