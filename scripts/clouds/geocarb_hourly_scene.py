#!/usr/bin/env python
"""Scene conditions on the hourly P(clear) grid (geocarb_hourly_grid.py): surface, aerosol, water vapour and model trace
gases for every 0.05 deg cell at every hourly ABI scan time, so usable soundings can be given realistic truth fields.

Fields (same lat / lon / time as results/clouds/geocarb_hourly/hourly_<date>.nc):
  surface (static per day, MODIS):
    alb_bsa_b2/b6/b7     MCD43C3 black-sky albedo 0.86 / 1.64 / 2.13 um, gap-filled as in geocarb_clear_snr_grid.Modis
                         (nearest valid 8-day sample within 32 days, then nearest cell <= 10 cells)
    alb_wsa_b7, alb_quality, alb_snow_pct   nearest-sample raw values (quality > 3 -> NaN albedo)
    ebf_pct, forest_pct, water_pct           MCD12C1 2022 land cover
  geometry: vza (deg, from --sat-lon), sza (copied from the hourly file), airmass = 1/cos SZA + 1/cos VZA
  MERRA-2 hourly (tavg1, the hour containing the scan; nearest 0.5 x 0.625 deg cell):
    aod_total, aod_dust, aod_seasalt, aod_bc, aod_oc, aod_sulfate (550 nm), angstrom, ps_m2 (Pa), tqv (kg m-2),
    xh2o (ppm) = column-average dry-air mole fraction of water vapour = (tqv / M_w) / ((ps/g - tqv) / M_d)
  GEOS carbon (3-hourly instantaneous column averages from geos_carb.py; linear in time, bilinear in space):
    xco2 (ppm, dry air), xch4 (ppb, dry air; vNRT / 2026 only, NaN for 2022 vPRE), co2_product
  GEOS FP tavg3_2d_chm_Nx cocl (CO column burden, kg m-2; centred 3-hourly means; linear in time, bilinear in space,
    cached in results/clouds/geosfp/geosfp_cocl_<date>.nc):
    xco_fp_raw (ppb, dry air) = (cocl / M_co) / ((ps/g - tqv) / M_d)
    xco (ppb) = XCO_SCALE x xco_fp_raw, XCO_SCALE = 1.249: GEOS FP is ~20 % low against the assimilated GEOS carbon
    vNRT CO (2026-03-12 and 08-12, land daylight, 27 scans: ratio of means 1.249 +- 0.023, spatial r 0.86-0.90;
    compare_co_h2o_sources.py); the pattern is kept, plumes stay ~20 % weaker than vNRT
Output results/clouds/geocarb_scene/scene_<date>.nc (int16-packed, zlib).
  python scripts/clouds/geocarb_hourly_scene.py --date 2026-08-12
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import timedelta

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

G0 = 9.80665
M_D, M_W, M_CO = 28.9647e-3, 18.01528e-3, 28.0101e-3
XCO_SCALE = 1.249  # vNRT / GEOS FP column-mean XCO, see the docstring
GEOSFP_CHM = "https://opendap.nccs.nasa.gov/dods/GEOS-5/fp/0.25_deg/assim/tavg3_2d_chm_Nx"
M2_VARS = {"aod_total": "TOTEXTTAU", "aod_dust": "DUEXTTAU", "aod_seasalt": "SSEXTTAU", "aod_bc": "BCEXTTAU",
           "aod_oc": "OCEXTTAU", "aod_sulfate": "SUEXTTAU", "angstrom": "TOTANGSTR", "ps_m2": "PS", "tqv": "TQV"}
# packing (scale, offset) for int16 storage; fill -32768
PACK = {"alb_bsa_b2": (1e-4, 0), "alb_bsa_b6": (1e-4, 0), "alb_bsa_b7": (1e-4, 0), "alb_wsa_b7": (1e-4, 0),
        "alb_quality": (1, 0), "alb_snow_pct": (0.01, 0), "ebf_pct": (0.01, 0), "forest_pct": (0.01, 0),
        "water_pct": (0.01, 0), "vza": (0.01, 0), "sza": (0.01, 0), "airmass": (1e-3, 0),
        "aod_total": (1e-4, 0), "aod_dust": (1e-4, 0), "aod_seasalt": (1e-4, 0), "aod_bc": (1e-5, 0),
        "aod_oc": (1e-4, 0), "aod_sulfate": (1e-4, 0), "angstrom": (1e-4, 0), "ps_m2": (2.0, 70000),
        "tqv": (0.004, 0), "xh2o": (1.0, 0), "xco2": (1e-3, 420), "xch4": (0.01, 1900), "xco": (0.02, 300), "xco_fp_raw": (0.02, 300)}
UNITS = {"alb_bsa_b2": "1", "alb_bsa_b6": "1", "alb_bsa_b7": "1", "alb_wsa_b7": "1", "alb_quality": "1",
         "alb_snow_pct": "%", "ebf_pct": "%", "forest_pct": "%", "water_pct": "%", "vza": "deg", "sza": "deg",
         "airmass": "1", "ps_m2": "Pa", "tqv": "kg m-2", "xh2o": "ppm", "xco2": "ppm", "xch4": "ppb", "xco": "ppb", "xco_fp_raw": "ppb"}


def bilin_weights(grid, x):
    i = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
    w = np.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0, 1)
    return i, w


def interp_grid(field_t, tt, t, glat, glon, lat, lon):
    """Linear in time, bilinear in space, from a (time, glat, glon) field to the (lat, lon) grid at time t."""
    k = int(np.clip(np.searchsorted(tt, t) - 1, 0, len(tt) - 2))
    wt = float(np.clip((t - tt[k]) / (tt[k + 1] - tt[k]), 0, 1))
    F = (1 - wt) * field_t[k] + wt * field_t[k + 1]
    i, wy = bilin_weights(glat, lat)
    j, wx = bilin_weights(glon, lon)
    return ((1 - wy)[:, None] * ((1 - wx)[None, :] * F[np.ix_(i, j)] + wx[None, :] * F[np.ix_(i, j + 1)])
            + wy[:, None] * ((1 - wx)[None, :] * F[np.ix_(i + 1, j)] + wx[None, :] * F[np.ix_(i + 1, j + 1)]))


def geosfp_cocl(day, cache_dir, box=(-35.5, 20.5, -85.5, -29.5)):
    out = os.path.join(cache_dir, f"geosfp_cocl_{day:%Y%m%d}.nc")
    if not os.path.exists(out):
        la0, la1, lo0, lo1 = box
        for i in range(5):
            try:
                ds = xr.open_dataset(GEOSFP_CHM)
                s = ds[["cocl"]].sel(time=slice(day - timedelta(hours=2), day + timedelta(hours=26)),
                                     lat=slice(la0 - 0.5, la1 + 0.5), lon=slice(lo0 - 0.5, lo1 + 0.5)).load()
                break
            except Exception:
                if i == 4:
                    raise
                time.sleep(30 * (i + 1))
        s.attrs.update(source=GEOSFP_CHM, variable="cocl: CO column burden (kg m-2)")
        s.to_netcdf(out + ".tmp")
        os.replace(out + ".tmp", out)
    return xr.open_dataset(out).load()


def carbon_file(date):
    d = date.replace("-", "")
    base = os.path.join(REPO, "results/clouds/geoscarb")
    for prod, f in (("vNRT", f"geoscarb_vNRT_xgas_{d}.nc"), ("vPRE", f"geoscarb_vPRE_xgas_{d}.nc"),
                    ("vPRE (provisional total-air file; xco2 = total-air)", f"totalair_provisional/geoscarb_vPRE_xgas_{d}.nc")):
        if os.path.exists(os.path.join(base, f)):
            return prod, xr.open_dataset(os.path.join(base, f)).load()
    return None, None


def main():
    from geocarb_clear_snr_grid import Modis, view_zenith
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--sat-lon", type=float, default=-85.0)
    ap.add_argument("--in-dir", default=os.path.join(REPO, "results/clouds/geocarb_hourly"))
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results/clouds/geocarb_scene"))
    ap.add_argument("--fp-dir", default=os.path.join(REPO, "results/clouds/geosfp"))
    a = ap.parse_args()
    T0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    H = xr.open_dataset(os.path.join(a.in_dir, f"hourly_{a.date}.nc"))
    lat, lon = H.lat.values.astype(np.float64), H.lon.values.astype(np.float64)
    times = H.time.values
    day = pd.Timestamp(a.date).to_pydatetime()
    nt, ny, nx = len(times), len(lat), len(lon)

    modis = Modis(day)
    ii = modis.index(lat, np.zeros_like(lat))[0]
    jj = modis.index(np.zeros_like(lon), lon)[1]
    out2 = {}
    for b in ("b2", "b6", "b7"):
        out2[f"alb_bsa_{b}"] = modis.fill[f"bsa_{b}"][np.ix_(ii, jj)]
    out2["alb_wsa_b7"] = modis.raw["wsa_b7"][np.ix_(ii, jj)]
    out2["alb_quality"] = modis.raw["quality"][np.ix_(ii, jj)]
    out2["alb_snow_pct"] = modis.raw["snow_pct"][np.ix_(ii, jj)]
    for k, v in (("ebf_pct", "ebf"), ("forest_pct", "forest"), ("water_pct", "water")):
        out2[k] = modis.lc[v][np.ix_(ii, jj)]
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    out2["vza"] = view_zenith(LA, LO, a.sat_lon).astype(np.float32)

    m2 = xr.open_dataset(os.path.join(REPO, "results/clouds/merra2_hourly", f"m2h_{a.date.replace('-', '')}.nc")).load()
    li = np.abs(m2.lat.values[:, None] - lat[None, :]).argmin(0)
    lj = np.abs(m2.lon.values[:, None] - lon[None, :]).argmin(0)
    m2t = m2.time.values
    prod, C = carbon_file(a.date)
    fp = geosfp_cocl(day, a.fp_dir)
    fpt = fp.time.values
    names3 = ["sza", "airmass"] + list(M2_VARS) + ["xh2o", "xco2", "xch4", "xco", "xco_fp_raw"]
    out3 = {k: np.full((nt, ny, nx), np.nan, np.float32) for k in names3}
    for k, t in enumerate(times):
        sza = H.sza.isel(time=k).values
        out3["sza"][k] = sza
        with np.errstate(invalid="ignore", divide="ignore"):
            out3["airmass"][k] = 1 / np.cos(np.radians(sza)) + 1 / np.cos(np.radians(out2["vza"]))
        h = int(np.clip(np.searchsorted(m2t, t, side="right") - 1, 0, len(m2t) - 1))  # tavg hour containing t
        h = h if abs((m2t[h] - t) / np.timedelta64(1, "m")) <= 30 else int(np.abs(m2t - t).argmin())
        for name, v in M2_VARS.items():
            out3[name][k] = m2[v].values[h][np.ix_(li, lj)]
        dry = out3["ps_m2"][k] / G0 - out3["tqv"][k]  # kg m-2 of dry air
        out3["xh2o"][k] = (out3["tqv"][k] / M_W) / (dry / M_D) * 1e6
        if C is not None:
            out3["xco2"][k] = interp_grid(C.xco2.values, C.time.values, t, C.lat.values, C.lon.values, lat, lon)
            if "xch4" in C:
                out3["xch4"][k] = interp_grid(C.xch4.values, C.time.values, t, C.lat.values, C.lon.values, lat, lon)
        cocl = interp_grid(fp.cocl.values, fpt, t, fp.lat.values, fp.lon.values, lat, lon)
        out3["xco_fp_raw"][k] = (cocl / M_CO) / (dry / M_D) * 1e9
        out3["xco"][k] = XCO_SCALE * out3["xco_fp_raw"][k]
    ds = xr.Dataset(coords=dict(time=times, lat=H.lat.values, lon=H.lon.values))
    for k, v in out2.items():
        ds[k] = (("lat", "lon"), v.astype(np.float32))
    for k, v in out3.items():
        ds[k] = (("time", "lat", "lon"), v)
    ds["scan_ok"] = ("time", H.scan_ok.values)
    ds["land"] = (("lat", "lon"), H.land.values)
    for k in ds.data_vars:
        if k in UNITS:
            ds[k].attrs["units"] = UNITS[k]
    ds.attrs.update(date=a.date, co2_product=str(prod), sat_lon=a.sat_lon, script="scripts/clouds/geocarb_hourly_scene.py",
                    note="see the script docstring for sources and definitions; xch4 NaN where the carbon product has "
                         "no CH4 (2022 vPRE); xco = 1.249 x GEOS FP cocl XCO (scaled to the assimilated "
                         "GEOS carbon vNRT level; xco_fp_raw unscaled)", xco_scale=XCO_SCALE)
    enc = {}
    for k in ds.data_vars:
        if k in PACK:
            s, o = PACK[k]
            enc[k] = dict(dtype="int16", scale_factor=s, add_offset=o, _FillValue=-32768, zlib=True, complevel=4)
        else:
            enc[k] = dict(zlib=True, complevel=4)
    fn = os.path.join(a.out_dir, f"scene_{a.date}.nc")
    ds.to_netcdf(fn + ".tmp", encoding=enc)
    os.replace(fn + ".tmp", fn)
    msg = " ".join(f"{k} {np.nanmedian(out3[k][H.scan_ok.values][:, H.land.values]):.4g}"
                   for k in ("aod_total", "tqv", "xh2o", "xco2", "xch4", "xco"))
    print(f"wrote {fn} ({os.path.getsize(fn) / 1e6:.0f} MB, {time.time() - T0:.0f} s; {prod}); land medians: {msg}",
          flush=True)


if __name__ == "__main__":
    main()
