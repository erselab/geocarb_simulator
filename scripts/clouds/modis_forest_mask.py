#!/usr/bin/env python
"""Forest-cover fractions from MODIS MCD12C1 (0.05 deg, IGBP Land_Cover_Type_1_Percent) as NetCDF.

The analysis environment has no HDF4 reader for Python, but it has the HDF4 `hdp` tool, so the layer is first
dumped to raw bytes (3600 x 7200 x 17 uint8, row 0 at 90N, column 0 at 180W):

    hdp dumpsds -i 2 -d -b -o lc1pct.bin MCD12C1.A2022001.061.hdf
    python scripts/clouds/modis_forest_mask.py lc1pct.bin --year 2022

Source: https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/MCD12C1.061/ (Earthdata login).
IGBP classes: 0 water, 1 evergreen needleleaf, 2 evergreen broadleaf, 3 deciduous needleleaf,
4 deciduous broadleaf, 5 mixed forest, ...

Output: results/clouds/landcover/mcd12c1_<year>_forest.nc with ebf (class 2) and forest (classes 1-5), percent.
"""
import argparse
import os

import numpy as np
import xarray as xr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--out-dir", default="results/clouds/landcover")
    a = ap.parse_args()
    pct = np.fromfile(a.raw, np.uint8).reshape(3600, 7200, 17)
    lat = 90 - 0.05 * (np.arange(3600) + 0.5)
    lon = -180 + 0.05 * (np.arange(7200) + 0.5)
    ds = xr.Dataset(dict(ebf=(("lat", "lon"), pct[:, :, 2]),
                         forest=(("lat", "lon"), pct[:, :, 1:6].sum(-1, dtype=np.uint16).astype(np.uint8)),
                         water=(("lat", "lon"), pct[:, :, 0])),
                    coords=dict(lat=lat, lon=lon),
                    attrs=dict(source=f"MODIS MCD12C1.A{a.year}001.061 Land_Cover_Type_1_Percent (IGBP)",
                               units="percent of 0.05 deg cell", ebf="IGBP 2 evergreen broadleaf forest",
                               forest="IGBP 1-5 all forest", script=os.path.relpath(__file__)))
    ds = ds.isel(lat=slice(None, None, -1))  # ascending latitude
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"mcd12c1_{a.year}_forest.nc")
    ds.to_netcdf(out, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    print("wrote", out, "| EBF at (-3,-60):", int(ds.ebf.sel(lat=-3, lon=-60, method="nearest")),
          "| EBF at (35,-100):", int(ds.ebf.sel(lat=35, lon=-100, method="nearest")))


if __name__ == "__main__":
    main()
