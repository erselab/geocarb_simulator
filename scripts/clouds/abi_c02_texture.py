#!/usr/bin/env python
"""ABI band 2 (0.64 um, 0.5 km) reflectance texture around every OCO-3 window of one month, from the full-disk scan
nearest in time: a sub-ABI-cloud-mask-pixel measure of broken / shallow cloud, which the QF=0 attribution
(qf_attribution.py) shows dominates the losses after OCO-3's own cloud screening over the humid tropics.

Only the 226 x 226 HDF5 chunks around the windows are read from the public NOAA bucket (HTTP range requests through
http_range_file.HTTPRangeFile), not the 479 MB files. Reflectance factor R = Rad * kappa0 / cos(SZA) (SZA of the
window). Features, for centred boxes of 7, 15 and 31 pixels (~3.5, 7.5, 15.5 km at nadir, larger off nadir):
  c02_mean_b{7,15,31}    mean R
  c02_std_b{7,15,31}     standard deviation of R
  c02_cv_b{15,31}        std / mean
  c02_rng_b{15,31}       90th - 10th percentile of R
  c02_max_b15            maximum R
  c02_bright_b{7,15,31}  fraction of pixels brighter than the 31-box 5th percentile + 0.05 (above the local dark
                         surface: a surface-independent broken-cloud fraction)
  c02_dt_min             window time - scan midpoint (min)
Input:  results/clouds/predictor/windows_inst/windows_<shape>_<YYYY-MM>.parquet (oco3_abi_matchups.py)
Output: results/clouds/predictor/windows_inst/windows_<shape>_<YYYY-MM>_c02.parquet, same rows and order
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from abi_clear_footprints import BUCKET, _get, key_time  # noqa: E402
from abi_inst_features import sat_for, sat_of_key  # noqa: E402
from http_range_file import HTTPRangeFile  # noqa: E402
from oco3_abi_matchups import latlon_to_scan  # noqa: E402

TAI93 = datetime(1993, 1, 1, tzinfo=timezone.utc)
SHAPES = ["3x4", "2x2", "1x2", "1x1"]
BOXES = (7, 15, 31)
HALF = 15
CH = 226


def list_hour(t):
    prefix = f"ABI-L1b-RadF/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/"
    txt = _get(f"{BUCKET.format(sat=sat_for(t))}/?list-type=2&prefix={prefix}").decode()
    return [k for k in re.findall(r"<Key>([^<]+)</Key>", txt) if "M6C02" in k or "M3C02" in k]


def texture(P):
    """P: (n, 31, 31) reflectance patches -> dict of features (NaN where the patch has missing pixels)."""
    out = {}
    c = HALF
    base = np.nanpercentile(P.reshape(len(P), -1), 5, axis=1)
    for b in BOXES:
        h = b // 2
        q = P[:, c - h:c + h + 1, c - h:c + h + 1].reshape(len(P), -1)
        m, s = np.nanmean(q, 1), np.nanstd(q, 1)
        out[f"c02_mean_b{b}"], out[f"c02_std_b{b}"] = m, s
        out[f"c02_bright_b{b}"] = np.mean(q > (base + 0.05)[:, None], 1)
        if b >= 15:
            out[f"c02_cv_b{b}"] = s / np.maximum(m, 1e-3)
            p10, p90 = np.nanpercentile(q, [10, 90], axis=1)
            out[f"c02_rng_b{b}"] = p90 - p10
        if b == 15:
            out["c02_max_b15"] = np.nanmax(q, 1)
    bad = np.isnan(P).reshape(len(P), -1).any(1)
    for k in out:
        out[k] = np.where(bad, np.nan, out[k]).astype(np.float32)
    return out


def scan_texture(key, lat, lon, cos_sza, path=None):
    """Texture features at points (lat, lon) from scan `key`, read by HTTP range requests, or from the local copy
    `path` when given (geocarb_hourly_grid.py downloads whole files when it needs most of the disk)."""
    f = path if path is not None else HTTPRangeFile(f"{BUCKET.format(sat=sat_of_key(key))}/{key}")
    with h5py.File(f, "r") as h:
        R = h["Rad"]
        sf, off = float(R.attrs["scale_factor"][0]), float(R.attrs["add_offset"][0])
        fill = int(R.attrs["_FillValue"][0])
        kappa0 = float(h["kappa0"][()])
        proj = {k: float(np.atleast_1d(v)[0]) for k, v in h["goes_imager_projection"].attrs.items()
                if k in ("semi_major_axis", "semi_minor_axis", "perspective_point_height",
                         "longitude_of_projection_origin")}
        xs, ys = h["x"], h["y"]
        x0 = float(xs[0]) * float(xs.attrs["scale_factor"][0]) + float(xs.attrs["add_offset"][0])
        dx = float(xs.attrs["scale_factor"][0])
        y0 = float(ys[0]) * float(ys.attrs["scale_factor"][0]) + float(ys.attrs["add_offset"][0])
        dy = float(ys.attrs["scale_factor"][0])
        nr, nc = R.shape
        x, y = latlon_to_scan(lat, lon, proj)
        col = np.rint((x - x0) / dx).astype(float)
        row = np.rint((y - y0) / dy).astype(float)
        ok = np.isfinite(col) & np.isfinite(row) & (row >= HALF) & (row < nr - HALF) & (col >= HALF) & (col < nc - HALF)
        feats = {}
        idx = np.flatnonzero(ok)
        r, c = row[idx].astype(int), col[idx].astype(int)
        cache = {}

        def chunk(i, j):
            if (i, j) not in cache:
                a = R[i * CH:(i + 1) * CH, j * CH:(j + 1) * CH].astype(np.float32)
                a[a == fill] = np.nan
                cache[(i, j)] = a * sf + off
            return cache[(i, j)]

        P = np.full((len(idx), 2 * HALF + 1, 2 * HALF + 1), np.nan, np.float32)
        ci, cj = (r - HALF) // CH, (c - HALF) // CH  # chunk of each patch's top-left corner
        for (i, j), g in pd.Series(np.arange(len(idx))).groupby([ci, cj]):
            g = g.values
            M = np.full((2 * CH, 2 * CH), np.nan, np.float32)  # 2 x 2 chunk mosaic covers any 31-px patch
            for di in (0, 1):
                for dj in (0, 1):
                    if (i + di) * CH < nr and (j + dj) * CH < nc:
                        a = chunk(i + di, j + dj)
                        M[di * CH:di * CH + a.shape[0], dj * CH:dj * CH + a.shape[1]] = a
            rr, cc = r[g] - HALF - i * CH, c[g] - HALF - j * CH
            k = np.arange(2 * HALF + 1)
            P[g] = M[rr[:, None, None] + k[None, :, None], cc[:, None, None] + k[None, None, :]]
        P *= kappa0 / np.maximum(cos_sza[idx], 0.17)[:, None, None]
        for k, v in texture(P).items():
            feats[k] = np.full(len(lat), np.nan, np.float32)
            feats[k][idx] = v
    return feats, (os.path.getsize(path) if path is not None else f.nbytes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True)
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-dt", type=float, default=6.0)
    ap.add_argument("--max-scans", type=int, default=0, help="testing: only the first N scans")
    a = ap.parse_args()
    t0 = time.time()
    wdir = f"{ROOT}/results/clouds/predictor/windows_inst"
    shapes = a.shapes.split(",")
    parts = []
    for sh in shapes:
        w = pd.read_parquet(f"{wdir}/windows_{sh}_{a.month}.parquet", columns=["lat", "lon", "sza", "tai93"])
        parts.append(w.assign(shape=sh, row=np.arange(len(w))))
    W = pd.concat(parts, ignore_index=True)
    utc = np.array([(TAI93 + timedelta(seconds=float(s) - 10.0)).timestamp() for s in W.tai93.values])
    hours = sorted({datetime.fromtimestamp(u - m * 60, timezone.utc).replace(minute=0, second=0, microsecond=0)
                    for u in utc[:: max(1, len(utc) // 200000)] for m in (0, 10)}
                   | {datetime.fromtimestamp(u, timezone.utc).replace(minute=0, second=0, microsecond=0) for u in utc})
    with ThreadPoolExecutor(8) as ex:
        keys = sorted({k for ks in ex.map(list_hour, hours) for k in ks}, key=key_time)
    mid = np.array([(key_time(k) + timedelta(minutes=5)).timestamp() for k in keys])
    j = np.clip(np.searchsorted(mid, utc), 1, len(mid) - 1)
    j = np.where(np.abs(mid[j - 1] - utc) < np.abs(mid[j] - utc), j - 1, j)
    dt = (utc - mid[j]) / 60
    use = np.abs(dt) <= a.max_dt
    groups = list(pd.Series(np.flatnonzero(use)).groupby(j[use]))
    if a.max_scans:
        groups = groups[: a.max_scans]
    print(f"{a.month}: {len(W):,} windows ({', '.join(shapes)}), {len(groups)} band-2 scans, "
          f"{(~use).sum():,} without a scan within {a.max_dt} min", flush=True)
    feats, nbytes = {}, [0]
    cos_sza = np.cos(np.radians(W.sza.values))

    def work(item):
        jj, rows = item
        rows = rows.values
        try:
            f, nb = scan_texture(keys[jj], W.lat.values[rows], W.lon.values[rows], cos_sza[rows])
            return rows, f, nb
        except Exception as e:  # noqa: BLE001
            print(f"  skip {os.path.basename(keys[jj])}: {e!r}", flush=True)
            return rows, None, 0

    with ThreadPoolExecutor(a.threads) as ex:
        for k, (rows, f, nb) in enumerate(ex.map(work, groups), 1):
            nbytes[0] += nb
            if f is not None:
                for n, v in f.items():
                    feats.setdefault(n, np.full(len(W), np.nan, np.float32))[rows] = v
            if k % 20 == 0 or k == len(groups):
                print(f"  {k}/{len(groups)} scans, {nbytes[0]/1e9:.1f} GB read ({time.time() - t0:.0f} s)", flush=True)
    F = pd.DataFrame(feats)
    F["c02_dt_min"] = np.where(use, dt, np.nan).astype(np.float32)
    if a.max_scans:
        print(F.describe().T.round(3).to_string())
        return
    for sh in shapes:
        m = (W["shape"] == sh).values
        out = F[m].reset_index(drop=True)
        out.to_parquet(f"{wdir}/windows_{sh}_{a.month}_c02.parquet")
        print(f"wrote windows_{sh}_{a.month}_c02.parquet: {out.c02_mean_b15.notna().mean():.3f} of {len(out):,} "
              f"windows with band-2 texture", flush=True)


if __name__ == "__main__":
    main()
