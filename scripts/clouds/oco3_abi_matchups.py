#!/usr/bin/env python
"""Coincident GOES-16 ABI clear-sky-mask features for OCO-3 ~7 km windows, for one month.

Builds the fixed-grid 3-frame x 4-footprint OCO-3 windows of scripts/clouds/prototype_window_predictor.py (targets
n_clear / n_qf0, geometry, MODIS and ABI-climatology features) and adds features from the ABI-L2-ACMF full-disk scan
nearest in time to each window (scan midpoint = start + 5 min, so |dt| <= ~5 min). The window centre is located on the
ABI fixed grid by the inverse of the GOES projection (GOES-R PUG vol. 4, 4.2.8.1), and statistics are taken over
square boxes of ABI pixels centred on it (ABI pixel ~2 km at nadir, ~2.2-2.6 km over the Amazon):

  inst_clear_b{n}    fraction of good-quality pixels with ACM = 0 (clear) in an n x n box, n = 3, 5, 7, 11, 21
  inst_lclear_b{n}   same with ACM <= 1 (clear or probably clear), n = 3, 7, 21
  inst_all3 / all5   all pixels of the 3x3 / 5x5 box good and clear (the ABI '6 km strict' / '10 km' footprint)
  inst_dcloud        distance (pixels, capped at 15) from the centre to the nearest pixel with ACM >= 2
  inst_good_b7       fraction of good-quality (DQF 0) pixels in the 7x7 box
  inst_acm_c         ACM of the centre pixel
  inst_dt_min        window time minus scan midpoint (min)

The large boxes and the cloud distance carry information about cloud edges and about parallax (ABI places a cloud at
10 km height several km away from where OCO-3 sees it). The same features can be computed around GeoCarb footprints
from any ABI scan, which is how the trained model is applied to a GeoCarb scan schedule.

--shapes builds several window sizes in one pass (frames x footprints, e.g. 3x4 ~7 km, 2x2 ~4 km, 1x2 ~3 km,
1x1 = single sounding ~2 km); each ABI scan is read once for all of them.

Output: results/clouds/predictor/windows_inst/windows_<shape>_<YYYY-MM>.parquet (one file per shape)
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, os.path.dirname(__file__))
from abi_clear_footprints import BUCKET, _get, key_time  # noqa: E402
from prototype_window_predictor import add_abi, add_modis, load_soundings, windows_of  # noqa: E402

SAT = "noaa-goes16"  # default; per-time bucket via abi_inst_features.sat_for (GOES-19 from 2025-04-07)
HALF = 10  # patch half-width (pixels): 21 x 21 box
TAI93 = datetime(1993, 1, 1, tzinfo=timezone.utc)


def list_hour(t):
    prefix = f"ABI-L2-ACMF/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/"
    from abi_inst_features import sat_for
    txt = _get(f"{BUCKET.format(sat=sat_for(t))}/?list-type=2&prefix={prefix}").decode()
    return [k for k in re.findall(r"<Key>([^<]+)</Key>", txt) if k.endswith(".nc")]


def latlon_to_scan(lat, lon, p):
    """Inverse GOES fixed-grid projection: geodetic lat/lon (deg) -> scan angles x, y (rad); NaN if not visible."""
    r_eq, r_pol, H = p["semi_major_axis"], p["semi_minor_axis"], p["perspective_point_height"] + p["semi_major_axis"]
    lam0 = np.radians(p["longitude_of_projection_origin"])
    phi = np.radians(lat)
    lam = np.radians(lon)
    e2 = (r_eq ** 2 - r_pol ** 2) / r_eq ** 2
    phic = np.arctan(r_pol ** 2 / r_eq ** 2 * np.tan(phi))
    rc = r_pol / np.sqrt(1 - e2 * np.cos(phic) ** 2)
    sx = H - rc * np.cos(phic) * np.cos(lam - lam0)
    sy = -rc * np.cos(phic) * np.sin(lam - lam0)
    sz = rc * np.sin(phic)
    vis = H * (H - sx) >= sy ** 2 + (r_eq / r_pol) ** 2 * sz ** 2
    n = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)
    x, y = np.arcsin(-sy / n), np.arctan(sz / sx)
    x[~vis], y[~vis] = np.nan, np.nan
    return x, y


def scan_features(path, lat, lon):
    """ABI features around each (lat, lon) from one ACMF file."""
    with xr.open_dataset(path) as ds:
        p = ds.goes_imager_projection.attrs
        xs, ys = ds.x.values, ds.y.values
        x, y = latlon_to_scan(lat, lon, p)
        col = np.rint((x - xs[0]) / (xs[1] - xs[0]))
        row = np.rint((y - ys[0]) / (ys[1] - ys[0]))
        ok = np.isfinite(col) & np.isfinite(row) & (col >= HALF) & (col < len(xs) - HALF) & (row >= HALF) \
            & (row < len(ys) - HALF)
        r0, c0 = int(np.nanmin(row[ok])) - HALF, int(np.nanmin(col[ok])) - HALF
        r1, c1 = int(np.nanmax(row[ok])) + HALF + 1, int(np.nanmax(col[ok])) + HALF + 1
        acm = ds["ACM"].isel(y=slice(r0, r1), x=slice(c0, c1)).values
        dqf = ds["DQF"].isel(y=slice(r0, r1), x=slice(c0, c1)).values
    n = len(lat)
    out = {k: np.full(n, np.nan, np.float32) for k in
           [f"inst_clear_b{b}" for b in (3, 5, 7, 11, 21)] + [f"inst_lclear_b{b}" for b in (3, 7, 21)]
           + ["inst_all3", "inst_all5", "inst_dcloud", "inst_good_b7", "inst_acm_c"]}
    if not ok.any():
        return out
    ri, ci = row[ok].astype(int) - r0, col[ok].astype(int) - c0
    off = np.arange(-HALF, HALF + 1)
    R = ri[:, None, None] + off[None, :, None]
    C = ci[:, None, None] + off[None, None, :]
    A, Q = acm[R, C], dqf[R, C]  # (m, 21, 21)
    good = np.isfinite(A) & (Q == 0)
    clear, lclear, cloudy = good & (A == 0), good & (A <= 1), good & (A >= 2)
    d = np.hypot(off[:, None], off[None, :])

    def box(b):
        h = b // 2
        return slice(HALF - h, HALF + h + 1)

    def frac(f, b):
        s = box(b)
        ng = good[:, s, s].sum((1, 2))
        return np.where(ng > 0, f[:, s, s].sum((1, 2)) / np.maximum(ng, 1), np.nan)

    idx = np.where(ok)[0]
    for b in (3, 5, 7, 11, 21):
        out[f"inst_clear_b{b}"][idx] = frac(clear, b)
    for b in (3, 7, 21):
        out[f"inst_lclear_b{b}"][idx] = frac(lclear, b)
    for b, k in ((3, "inst_all3"), (5, "inst_all5")):
        s = box(b)
        out[k][idx] = (good[:, s, s].all((1, 2)) & clear[:, s, s].all((1, 2))).astype(np.float32)
    s7 = box(7)
    out["inst_good_b7"][idx] = good[:, s7, s7].mean((1, 2))
    out["inst_dcloud"][idx] = np.min(np.where(cloudy, d[None], 15.0), axis=(1, 2)).clip(max=15)
    out["inst_acm_c"][idx] = A[:, HALF, HALF]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--in-dir", default="results/clouds")
    ap.add_argument("--land-min", type=float, default=90.0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-dt", type=float, default=6.0, help="max |window - scan midpoint| (min)")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--shapes", default="3x4", help="comma list of frames x footprints, e.g. 3x4,2x2,1x2,1x1")
    a = ap.parse_args()
    shapes = [tuple(map(int, s.split("x"))) for s in a.shapes.split(",")]
    t0 = time.time()

    df = load_soundings(a.in_dir, [a.month], a.land_min, lite=True)
    df = df[df.abp <= 1].reset_index(drop=True)
    df["cclear"] = (df.abp == 0) & (df.sel == 0)
    df = add_modis(df, os.path.join(a.in_dir, "landcover", "mcd12c1_2022_forest.nc"),
                   glob.glob(os.path.join(a.in_dir, "landcover", "mcd43c3_albedo_*.nc")))
    df = add_abi(df, os.path.join(a.in_dir, "abi_2022"))
    W = pd.concat([windows_of(df, shape=sh).assign(shape=f"{sh[0]}x{sh[1]}") for sh in shapes], ignore_index=True)
    del df
    W["utc"] = [TAI93 + timedelta(seconds=float(s) - 10.0) for s in W.tai93.values]  # TAI-UTC = 37 s; -10 s as elsewhere
    print(f"{a.month}: {len(W):,} windows ({time.time() - t0:.0f} s)", flush=True)

    # scans: list the hours the windows fall in (and the hour before, for scans starting before the hour)
    hours = sorted({(u - timedelta(minutes=m)).replace(minute=0, second=0, microsecond=0)
                    for u in W.utc for m in (0, 10)})
    with ThreadPoolExecutor(8) as ex:
        keys = [k for ks in ex.map(list_hour, hours) for k in ks]
    mid = np.array([(key_time(k) + timedelta(minutes=5)).timestamp() for k in keys])
    order = np.argsort(mid)
    keys, mid = [keys[i] for i in order], mid[order]
    wt = np.array([u.timestamp() for u in W.utc])
    j = np.clip(np.searchsorted(mid, wt), 1, len(mid) - 1)
    j = np.where(np.abs(mid[j - 1] - wt) < np.abs(mid[j] - wt), j - 1, j)
    W["inst_dt_min"] = ((wt - mid[j]) / 60).astype(np.float32)
    use = np.abs(W.inst_dt_min.values) <= a.max_dt
    groups = pd.Series(np.where(use)[0]).groupby(j[use])
    print(f"  {len(groups)} ABI scans for {use.sum():,} windows ({(~use).sum()} without a scan within "
          f"{a.max_dt} min)", flush=True)

    feats = {}
    tmp = os.path.join(a.tmp, f"acm_{a.month}_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)

    def work(item):
        jj, rows = item
        rows = rows.values
        path = os.path.join(tmp, os.path.basename(keys[jj]))
        try:
            with open(path, "wb") as f:
                from abi_inst_features import sat_of_key
                f.write(_get(f"{BUCKET.format(sat=sat_of_key(keys[jj]))}/{keys[jj]}"))
            return rows, scan_features(path, W.lat.values[rows], W.lon.values[rows])
        except Exception as e:
            print(f"  skip {os.path.basename(keys[jj])}: {e!r}", flush=True)
            return rows, None
        finally:
            if os.path.exists(path):
                os.remove(path)

    done = 0
    with ThreadPoolExecutor(a.threads) as ex:
        for rows, f in ex.map(work, list(groups)):
            done += 1
            if f is not None:
                for k, v in f.items():
                    feats.setdefault(k, np.full(len(W), np.nan, np.float32))[rows] = v
            if done % 25 == 0:
                print(f"  {done}/{len(groups)} scans ({time.time() - t0:.0f} s)", flush=True)
    os.rmdir(tmp)
    for k, v in feats.items():
        W[k] = v
    out_dir = os.path.join(a.in_dir, "predictor", "windows_inst")
    os.makedirs(out_dir, exist_ok=True)
    for sh, Ws in W.groupby("shape"):
        out = os.path.join(out_dir, f"windows_{sh}_{a.month}.parquet")
        Ws.drop(columns=["utc", "shape"]).reset_index(drop=True).to_parquet(out)
        m = Ws.inst_all3.notna()
        allc = Ws.n_abp_clear[m] == Ws.n_sound[m]
        print(f"wrote {out}: {m.sum():,} of {len(Ws):,} windows with ABI; OCO-3 all A-band clear {allc.mean():.3f}, "
              f"ABI 3x3 all-clear {Ws.inst_all3[m].mean():.3f}, agreement "
              f"{np.mean(allc == (Ws.inst_all3[m] == 1)):.3f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
