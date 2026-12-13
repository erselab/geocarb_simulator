"""Attach hourly MERRA-2 aerosol / cloud / meteorology (results/clouds/merra2_hourly/m2h_<YYYYMMDD>.nc, written by
merra2_hourly.py) to any table with lat, lon and a time, as m2_<VAR> columns.

The value is the hourly mean (HH:00-HH+1:00 UTC, stored at HH:30) of the hour that contains the time, at the nearest
0.5 x 0.625 deg cell. Rows whose day file is missing get NaN. Also adds m2_WS10 (10 m wind speed).
"""
import os

import numpy as np
import pandas as pd
import xarray as xr

M2_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "clouds", "merra2_hourly")
M2_VARS = ["TOTEXTTAU", "TOTANGSTR", "DUEXTTAU", "OCEXTTAU", "BCEXTTAU", "SUEXTTAU", "SSEXTTAU",
           "CLDHGH", "CLDMID", "CLDLOW", "CLDTOT", "TAUHGH", "TAUMID", "TAULOW",
           "TQV", "TQI", "TQL", "PS", "U10M", "V10M", "T2M", "OMEGA500", "CLDPRS", "PBLH", "PRECCON", "PRECTOT"]
EPOCH = pd.Timestamp("1993-01-01")


def add_merra2(df, utc_seconds_since_1993, m2_dir=M2_DIR, verbose=True):
    """utc_seconds_since_1993: array of seconds since 1993-01-01 00 UTC (tai93 is close enough: 37 s offset)."""
    t = np.asarray(utc_seconds_since_1993, dtype=float)
    day = np.floor(t / 86400).astype(np.int64)
    hour = np.clip(np.floor((t - day * 86400) / 3600).astype(int), 0, 23)
    out = {v: np.full(len(df), np.nan, np.float32) for v in M2_VARS}
    lat, lon = df["lat"].to_numpy(float), df["lon"].to_numpy(float)
    missing = 0
    order = np.argsort(day, kind="stable")
    bounds = np.flatnonzero(np.diff(day[order])) + 1
    for idx in np.split(order, bounds):
        if len(idx) == 0:
            continue
        d = EPOCH + pd.Timedelta(days=int(day[idx[0]]))
        f = os.path.join(m2_dir, f"m2h_{d:%Y%m%d}.nc")
        if not os.path.exists(f):
            missing += len(idx)
            continue
        with xr.open_dataset(f) as ds:
            la, lo = ds.lat.values, ds.lon.values
            i = np.clip(np.rint((lat[idx] - la[0]) / (la[1] - la[0])).astype(int), 0, len(la) - 1)
            j = np.clip(np.rint((lon[idx] - lo[0]) / (lo[1] - lo[0])).astype(int), 0, len(lo) - 1)
            h = hour[idx]
            for v in M2_VARS:
                out[v][idx] = ds[v].values[h, i, j]
    for v in M2_VARS:
        df[f"m2_{v}"] = out[v]
    df["m2_WS10"] = np.hypot(df.m2_U10M, df.m2_V10M).astype(np.float32)
    if verbose:
        print(f"MERRA-2: {len(df) - missing:,} of {len(df):,} rows matched ({missing:,} without a day file)", flush=True)
    return df
