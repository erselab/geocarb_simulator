#!/usr/bin/env python
"""Check our vPRE column averages (geos_carb.py) against GMAO's own daily dry-air XCO2.

GMAO's vPRE ghg_tavg_day_glo_L1440x721_slv XCO2 ("CO2 dry-air column average", daily mean) is compared with the mean
of our eight instantaneous 3-hourly columns (00-21 UTC) over BOX, both the dry-air version (GEOS FP humidity) and the
total-air version, as bias / RMS / correlation, plus the dry-minus-total difference and its relation to total column
water vapour (proxied by the difference itself and its spatial pattern).

  python scripts/clouds/validate_vpre_columns.py [dates ...]
Output: results/clouds/geoscarb/validate_vpre_columns.csv, plots/clouds/validate_vpre_columns_<date>.png (first date)
"""
import argparse
import glob
import os
import re
import sys
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DAILY = ("https://portal.nccs.nasa.gov/datashare/gmao/geos_carb/carbon/vPRE/netcdf/ghg_tavg_day_glo_L1440x721_slv/"
         "{d:%Y}/{d:%m}/geos_carbon_vPRE.ghg_tavg_day_glo_L1440x721_slv.{d:%Y%m%d}.nc4")


def gmao_daily(d, cache):
    p = os.path.join(cache, f"gmao_vPRE_daily_{d:%Y%m%d}.nc4")
    if not os.path.exists(p):
        urllib.request.urlretrieve(DAILY.format(d=d), p + ".part")
        os.replace(p + ".part", p)
    return xr.open_dataset(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dates", nargs="*")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(REPO, "results/clouds/geoscarb/geoscarb_vPRE_xgas_*.nc")))
    if a.dates:
        files = [f for f in files if any(d.replace("-", "") in f for d in a.dates)]
    cache = os.path.join(REPO, "results/clouds/geoscarb/gmao_daily")
    os.makedirs(cache, exist_ok=True)
    rows = []
    for k, f in enumerate(files):
        ds = xr.open_dataset(f)
        if "xco2_totalair" not in ds:
            print(f"skip {os.path.basename(f)} (no total-air field: old file)")
            continue
        d = pd.Timestamp(re.search(r"(\d{8})", os.path.basename(f)).group(1))
        if pd.Timestamp(ds.time.values[0]).hour != 0 or ds.sizes["time"] < 8:
            print(f"skip {os.path.basename(f)}: needs the full day (geos_carb.py --hours 0,24) for a daily mean")
            continue
        ours = ds.isel(time=slice(0, 8)).mean("time")  # 00-21 UTC
        g = gmao_daily(d, cache)
        ref = (g.XCO2.isel(time=0) * 1e6).sel(lat=ds.lat, lon=ds.lon, method="nearest")
        r = dict(date=f"{d:%Y-%m-%d}")
        for v in ("xco2", "xco2_totalair"):
            diff = (ours[v] - ref.values).values
            r[f"{v}_bias"] = float(np.nanmean(diff))
            r[f"{v}_rms"] = float(np.sqrt(np.nanmean(diff ** 2)))
            r[f"{v}_corr"] = float(np.corrcoef(ours[v].values.ravel(), ref.values.ravel())[0, 1])
        dw = (ours.xco2 - ours.xco2_totalair).values
        r.update(dry_minus_total_mean=float(np.nanmean(dw)), dry_minus_total_p05=float(np.nanpercentile(dw, 5)),
                 dry_minus_total_p95=float(np.nanpercentile(dw, 95)))
        rows.append(r)
        print({k2: (round(v2, 3) if isinstance(v2, float) else v2) for k2, v2 in r.items()}, flush=True)
        if k == 0:
            fig, axes = plt.subplots(1, 4, figsize=(19, 4.4), constrained_layout=True)
            ext = (float(ds.lon[0]), float(ds.lon[-1]), float(ds.lat[0]), float(ds.lat[-1]))
            panels = ((ref.values, "GMAO daily dry-air XCO2 (ppm)", "viridis", None),
                      (ours.xco2.values - ref.values, "ours dry-air - GMAO (ppm)", "RdBu_r", 0.5),
                      (ours.xco2_totalair.values - ref.values, "ours total-air - GMAO (ppm)", "RdBu_r", 0.5),
                      (dw, "dry-air - total-air (ppm)", "RdBu_r", 0.5))
            for ax, (v, t, cm, lim) in zip(axes, panels):
                kw = dict(vmin=-lim, vmax=lim) if lim else {}
                im = ax.imshow(v, origin="lower", extent=ext, cmap=cm, **kw)
                ax.set_title(t, fontsize=10)
                fig.colorbar(im, ax=ax, shrink=0.8)
            fig.suptitle(f"vPRE column averages, {d:%Y-%m-%d}: mean of 3-hourly instantaneous columns vs GMAO daily XCO2")
            fig.savefig(os.path.join(REPO, f"plots/clouds/validate_vpre_columns_{d:%Y-%m-%d}.png"), dpi=110)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(REPO, "results/clouds/geoscarb/validate_vpre_columns.csv"), index=False)
    print(T.drop(columns="date").describe().loc[["mean", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
