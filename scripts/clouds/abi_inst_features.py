"""Instantaneous ABI clear-sky-mask features at arbitrary points, from one ABI-L2-ACMF full-disk scan.

The features are those of oco3_abi_matchups.scan_features (which the screening model was trained on), computed as
whole fields over a crop and then sampled, so that many points (a grid, or every GeoCarb footprint of a scan block)
cost one pass per scan:

  inst_clear_b{3,5,7,11,21}  fraction of good (DQF 0) pixels with ACM 0 in an n x n box
  inst_lclear_b{3,7,21}      same with ACM <= 1
  inst_all3, inst_all5       all pixels of the 3x3 / 5x5 box good and clear
  inst_dcloud                Euclidean distance (pixels) to the nearest ACM >= 2 pixel within the 21 x 21 box, else 15
  inst_good_b7               fraction of good pixels in the 7x7 box
  inst_acm_c                 ACM of the centre pixel
plus abi6_clear: the 6 km strict footprint (3x3 all good and clear) at the point, for reference.

Typical use:
  key = nearest_scan(t); path = download(key, tmp)
  crop = Crop(path, box)            # once per satellite / box: geometry of the crop
  acm, dqf = crop.read(path)
  F = fields(acm, dqf)
  r, c, ok = crop.locate(lat, lon)  # ABI pixel of each point
  feats = sample(F, r, c, ok)
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import xarray as xr
from scipy.ndimage import distance_transform_edt, minimum_filter, uniform_filter

from abi_clear_footprints import BUCKET, _get, fixed_grid_latlon, key_time
from oco3_abi_matchups import latlon_to_scan

SAT = "noaa-goes16"  # default; GOES-East changed from GOES-16 to GOES-19 on 2025-04-07 (sat_for / sat_of_key)
GOES19_FROM = datetime(2025, 4, 7, 15, tzinfo=timezone.utc)
MARGIN = 12  # ABI pixels around the box, so 21-pixel boxes at the edge are complete


def sat_for(t):
    """Operational GOES-East bucket at time t (GOES-16 until 2025-04-07 15 UTC, GOES-19 after)."""
    t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    return "noaa-goes19" if t >= GOES19_FROM else "noaa-goes16"


def sat_of_key(key):
    return "noaa-goes19" if "_G19_" in key else "noaa-goes18" if "_G18_" in key else "noaa-goes16"


def list_hour(t, sat=None):
    sat = sat or sat_for(t)
    prefix = f"ABI-L2-ACMF/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/"
    txt = _get(f"{BUCKET.format(sat=sat)}/?list-type=2&prefix={prefix}").decode()
    return [k for k in re.findall(r"<Key>([^<]+)</Key>", txt) if k.endswith(".nc")]


def scan_mid(key):
    return key_time(key) + timedelta(minutes=5)  # full-disk scans take ~10 min


def nearest_scan(t, keys=None):
    keys = keys if keys is not None else list_hour(t) + list_hour(t - timedelta(hours=1))
    return min(keys, key=lambda k: abs((scan_mid(k) - t).total_seconds()))


def download(key, tmp, sat=None):
    sat = sat or sat_of_key(key)
    path = os.path.join(tmp, f"{os.getpid()}_{os.path.basename(key)}")
    with open(path, "wb") as f:
        f.write(_get(f"{BUCKET.format(sat=sat)}/{key}"))
    return path


class Crop:
    """Rows / columns of the ABI full disk covering a lat/lon box (plus margin), and point location in the crop."""

    def __init__(self, path, box, with_latlon=False):
        with xr.open_dataset(path) as ds:
            self.proj = dict(ds.goes_imager_projection.attrs)
            self.xs, self.ys = ds.x.values, ds.y.values
            lat, lon = fixed_grid_latlon(self.xs, self.ys, self.proj["longitude_of_projection_origin"],
                                         self.proj["perspective_point_height"], self.proj["semi_major_axis"],
                                         self.proj["semi_minor_axis"])
        la0, la1, lo0, lo1 = box
        inside = np.isfinite(lat) & (lat >= la0) & (lat < la1) & (lon >= lo0) & (lon < lo1)
        r, c = np.where(inside.any(1))[0], np.where(inside.any(0))[0]
        self.r0, self.r1 = max(r[0] - MARGIN, 0), min(r[-1] + 1 + MARGIN, lat.shape[0])
        self.c0, self.c1 = max(c[0] - MARGIN, 0), min(c[-1] + 1 + MARGIN, lat.shape[1])
        if with_latlon:
            self.lat = lat[self.r0:self.r1, self.c0:self.c1]
            self.lon = lon[self.r0:self.r1, self.c0:self.c1]

    @property
    def shape(self):
        return self.r1 - self.r0, self.c1 - self.c0

    def read(self, path):
        with xr.open_dataset(path) as ds:
            acm = ds["ACM"].values[self.r0:self.r1, self.c0:self.c1]
            dqf = ds["DQF"].values[self.r0:self.r1, self.c0:self.c1]
        return acm, dqf

    def locate(self, lat, lon):
        x, y = latlon_to_scan(np.asarray(lat, float).ravel(), np.asarray(lon, float).ravel(), self.proj)
        col = np.rint((x - self.xs[0]) / (self.xs[1] - self.xs[0])) - self.c0
        row = np.rint((y - self.ys[0]) / (self.ys[1] - self.ys[0])) - self.r0
        H, W = self.shape
        ok = np.isfinite(col) & np.isfinite(row) & (row >= 0) & (row < H) & (col >= 0) & (col < W)
        return np.where(ok, row, 0).astype(int), np.where(ok, col, 0).astype(int), ok


def cloud_distance(cloudy):
    """Euclidean distance (pixels) to the nearest cloudy pixel within the 21 x 21 box, else 15 -- identical to
    oco3_abi_matchups.scan_features. The global distance transform gives the answer wherever the nearest cloudy pixel
    is inside the box; only pixels whose nearest cloud is outside the box but closer than the box corners
    (10 < d <= 10*sqrt(2)) need the box search, over the corner offsets (d > 10) only."""
    if not cloudy.any():
        return np.full(cloudy.shape, 15.0, np.float32)
    d, (ir, ic) = distance_transform_edt(~cloudy, return_indices=True)
    rr, cc = np.indices(cloudy.shape)
    inbox = (np.abs(ir - rr) <= 10) & (np.abs(ic - cc) <= 10)
    D = np.where(inbox, np.minimum(d, 15.0), 15.0).astype(np.float32)
    redo = ~inbox & (d <= 10 * np.sqrt(2) + 1e-6)
    if redo.any():
        r, c = np.where(redo)
        best = np.full(len(r), 15.0, np.float32)
        H, W = cloudy.shape
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                dd = np.hypot(dy, dx)
                if dd <= 10:
                    continue
                y, x = r + dy, c + dx
                ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
                hit = np.zeros(len(r), bool)
                hit[ok] = cloudy[y[ok], x[ok]]
                best = np.where(hit, np.minimum(best, dd), best)
        D[r, c] = best
    return D


def fields(acm, dqf):
    """All feature fields over the crop (float32 arrays of the crop shape)."""
    good = np.isfinite(acm) & (dqf == 0)
    clear, lclear, cloudy = good & (acm == 0), good & (acm <= 1), good & (acm >= 2)
    F = {}
    g = {b: uniform_filter(good.astype(np.float32), b, mode="constant") for b in (3, 5, 7, 11, 21)}
    with np.errstate(invalid="ignore", divide="ignore"):
        for b in (3, 5, 7, 11, 21):
            F[f"inst_clear_b{b}"] = uniform_filter(clear.astype(np.float32), b, mode="constant") / np.where(g[b] > 0, g[b], np.nan)
        for b in (3, 7, 21):
            F[f"inst_lclear_b{b}"] = uniform_filter(lclear.astype(np.float32), b, mode="constant") / np.where(g[b] > 0, g[b], np.nan)
    for b, k in ((3, "inst_all3"), (5, "inst_all5")):
        F[k] = minimum_filter(clear, b, mode="constant", cval=False).astype(np.float32)
    F["inst_good_b7"] = g[7]
    F["inst_dcloud"] = cloud_distance(cloudy)
    F["inst_acm_c"] = np.where(np.isfinite(acm), acm, np.nan).astype(np.float32)
    valid6 = minimum_filter(good, 3, mode="constant", cval=False)
    F["abi6_clear"] = np.where(valid6, F["inst_all3"], np.nan).astype(np.float32)
    F["_valid6"] = valid6
    return F


def sample(F, r, c, ok):
    """Feature values at crop pixels (r, c); NaN where not ok."""
    out = {}
    for k, v in F.items():
        if k.startswith("_"):
            continue
        x = v[r, c].astype(np.float32)
        x[~ok] = np.nan
        out[k] = x
    return out
