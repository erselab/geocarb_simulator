#!/usr/bin/env python
"""Why is our SCL cloud-free fraction above Frankenberg's Cloud Score+ value? Separate domain from mask.

For a subset of Frankenberg forest sites and one year, recompute the SCL cloud-free fractions over the whole 1 deg
cell (as Frankenberg et al. do) instead of the 20 km centre box of s2_scl_cloudfree.py, mosaicking all tiles of a
date by summing clear and valid window positions inside the cell over the tiles (tile overlaps counted twice).
Also, for each scene, the 2 km fraction with the SCL mask
  - dilated by one 20 m pixel                         (edge effect: Cloud Score+ scores are low around clouds)
  - degraded to 60 m (any cloudy 20 m pixel in 3x3)   (sensitivity of the result to pixel size)
so the comparison CS+ vs SCL-cell vs SCL-box splits the offset into domain (box vs cell) and mask.

Output: results/clouds/s2_scl/domain_test_<year>.csv
"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyproj
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import binary_dilation, uniform_filter

sys.path.insert(0, os.path.dirname(__file__))
from s2_scl_cloudfree import AREA_FRAC, GDAL_ENV, MASKS, REPO, search, s2forest_cells  # noqa: E402


def counts(cloudy, valid, k):
    """clear and valid window positions for a k x k window."""
    cf = uniform_filter(cloudy.astype(np.float32), k, mode="constant")
    vf = uniform_filter(valid.astype(np.float32), k, mode="constant")
    h = k // 2
    sl = (slice(h, cloudy.shape[0] - (k - 1 - h)), slice(h, cloudy.shape[1] - (k - 1 - h)))
    ok = vf[sl] > 0.999
    thr = AREA_FRAC if k * k * AREA_FRAC >= 1 else 0.5 / (k * k)
    return int((ok & (cf[sl] < thr)).sum()), int(ok.sum())


def item_counts(href, lat, lon):
    with rasterio.open(href) as src:
        tr = pyproj.Transformer.from_crs(4326, src.crs, always_xy=True)
        la = np.r_[np.linspace(lat - .5, lat + .5, 11), np.full(11, lat + .5), np.linspace(lat + .5, lat - .5, 11),
                   np.full(11, lat - .5)]
        lo = np.r_[np.full(11, lon - .5), np.linspace(lon - .5, lon + .5, 11), np.full(11, lon + .5),
                   np.linspace(lon + .5, lon - .5, 11)]
        x, y = tr.transform(lo, la)
        w = from_bounds(x.min(), y.min(), x.max(), y.max(), src.transform).round_offsets().round_lengths()
        w = w.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        scl = src.read(1, window=w)
        T = src.window_transform(w)
        # keep only pixels inside the lat/lon cell
        rr, cc = np.meshgrid(np.arange(scl.shape[0]) + .5, np.arange(scl.shape[1]) + .5, indexing="ij")
        xs, ys = T * (cc, rr)
        ilon, ilat = pyproj.Transformer.from_crs(src.crs, 4326, always_xy=True).transform(xs[::10, ::10], ys[::10, ::10])
        inside = (np.abs(ilat - lat) <= .5) & (np.abs(ilon - lon) <= .5)
        inside = np.kron(inside, np.ones((10, 10), bool))[:scl.shape[0], :scl.shape[1]]
    valid = (scl > 0) & (scl != 1) & inside
    out = {"n_valid_px": int(valid.sum())}
    if not valid.any():
        return out
    for m, classes in MASKS.items():
        cloudy = np.isin(scl, classes) & valid
        for size, k in ((200, 10), (2000, 100)):
            out[f"c_{size}_{m}"], out[f"v_{size}"] = counts(cloudy, valid, k)
    cloudy = np.isin(scl, MASKS["all"]) & valid
    out["c_2000_dil"], _ = counts(binary_dilation(cloudy) & valid, valid, 100)
    # 60 m: any cloudy 20 m pixel in a 3x3 block, valid if all 9 valid
    n0, n1 = (scl.shape[0] // 3) * 3, (scl.shape[1] // 3) * 3
    c3 = cloudy[:n0, :n1].reshape(n0 // 3, 3, n1 // 3, 3).any((1, 3))
    v3 = valid[:n0, :n1].reshape(n0 // 3, 3, n1 // 3, 3).all((1, 3))
    out["c_2000_60m"], out["v_2000_60m"] = counts(c3 & v3, v3, 33)
    out["cloud_px"] = float(cloudy.sum() / valid.sum())
    return out


def do_site(lat, lon, year):
    rows = []
    by_date = {}
    for f in search(lon, lat, year):
        by_date.setdefault(f["properties"]["datetime"][:10], []).append(f)
    with rasterio.Env(**GDAL_ENV):
        for date, fl in sorted(by_date.items()):
            latest = {}                               # one processing version per tile (_0, _1, ...): keep latest
            for f in fl:
                tile, ver = f["id"].rsplit("_", 2)[0], int(f["id"].rsplit("_", 2)[1])
                if tile not in latest or ver > latest[tile][0]:
                    latest[tile] = (ver, f)
            fl = [v[1] for v in latest.values()]
            tot = {}
            for f in fl:
                try:
                    c = item_counts(f["assets"]["scl"]["href"], lat, lon)
                except Exception as e:
                    print(f"  read fail {f['id']}: {str(e)[:120]}", flush=True); continue
                for k, v in c.items():
                    if k != "cloud_px":
                        tot[k] = tot.get(k, 0) + v
            if not tot.get("v_2000"):
                continue
            r = dict(lat=lat, lon=lon, date=date, n_items=len(fl), n_valid_px=tot["n_valid_px"])
            for m in MASKS:
                r[f"cell_cf_200_{m}"] = tot[f"c_200_{m}"] / tot["v_200"] if tot.get("v_200") else np.nan
                r[f"cell_cf_2000_{m}"] = tot[f"c_2000_{m}"] / tot["v_2000"]
            r["cell_cf_2000_dil"] = tot["c_2000_dil"] / tot["v_2000"]
            r["cell_cf_2000_60m"] = tot["c_2000_60m"] / tot["v_2000_60m"] if tot.get("v_2000_60m") else np.nan
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--sites", choices=["test", "oco3", "s2forest", "both"], default="test",
                    help="test: --n-sites evenly spaced Frankenberg forest sites (domain test); else as s2_scl_cloudfree")
    ap.add_argument("--n-sites", type=int, default=16)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.sites == "test":
        C = s2forest_cells().sort_values(["lat", "lon"]).reset_index(drop=True)
        C = C.iloc[np.linspace(0, len(C) - 1, a.n_sites).astype(int)]
        out = os.path.join(REPO, f"results/clouds/s2_scl/domain_test_{a.year}.csv")
    else:
        from s2_scl_cloudfree import oco3_cells
        C = {"oco3": lambda: oco3_cells(2022), "s2forest": s2forest_cells,
             "both": lambda: pd.concat([oco3_cells(2022), s2forest_cells()])}[a.sites]()
        C = C.drop_duplicates(["lat", "lon"]).sort_values(["lat", "lon"]).reset_index(drop=True)
        C = C.iloc[a.part::a.nparts]
        out = os.path.join(REPO, f"results/clouds/s2_scl/cell_{a.sites}_{a.year}_p{a.part}of{a.nparts}.csv")
    done = set()
    if os.path.exists(out):
        P = pd.read_csv(out, usecols=["lat", "lon"]); done = set(zip(P.lat, P.lon))
    todo = [(r.lat, r.lon) for r in C.itertuples() if (r.lat, r.lon) not in done]
    print(f"{len(C)} sites, {len(todo)} to do -> {out}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(do_site, lat, lon, a.year): (lat, lon) for lat, lon in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rows = fu.result()
            except Exception as e:
                print("site", futs[fu], "failed:", e, flush=True); continue
            rows = rows or [dict(lat=futs[fu][0], lon=futs[fu][1], date="none")]
            pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(f"{i}/{len(todo)} sites, {time.time() - t0:.0f} s", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
