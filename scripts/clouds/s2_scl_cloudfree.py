#!/usr/bin/env python
"""Sentinel-2 cloud-free footprint fractions at OCO-3 locations, Frankenberg et al. (2024) style, for our own period.

Frankenberg et al. (GRL 51, e2024GL108791) use Cloud Score+ (cs < 0.65 = cloud or shadow) at 10 m in Google Earth
Engine, a square moving window of the footprint size, and call a footprint cloud free when < 0.2 % of it is cloudy;
per image the value is the fraction of window positions in the 1 deg cell that pass. Cloud Score+ is only in Earth
Engine, so here we use the L2A scene classification (SCL, 20 m, sen2cor) from the public AWS COG archive
(earth-search sentinel-2-l2a), on a box of --box-km around each 1 deg cell centre:

  cloudy = SCL in {3 cloud shadow, 8 cloud medium prob., 9 cloud high prob., 10 thin cirrus}   ("all")
           SCL in {3, 8, 9}                                                                     ("nocirrus")
  footprint clear  <=>  cloudy area < 0.2 % of the footprint (200 m: no cloudy 20 m pixel; 2 km: < 20 pixels)
  cf_<size>        = fraction of fully valid window positions in the box that are clear

Run --year 2021 on Frankenberg's own sites to calibrate SCL against their Cloud Score+ values scene by scene, and
--year 2022 (the most complete OCO-3 year) at the OCO-3 cells.

Sites:  --sites oco3     1 deg cells with OCO-3 single soundings at 10-11 LST, no glint, EBF >= 70 % in --oco3-year
        --sites s2forest Frankenberg's site files in forest cells (EBF >= 70 %)
        --sites both     union
Output: results/clouds/s2_scl/s2_scl_<sites>_<year>[_test].csv, one row per site and acquisition date.
"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyproj
import rasterio
import requests
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STAC = "https://earth-search.aws.element84.com/v1/search"
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", AWS_NO_SIGN_REQUEST="YES",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="FALSE")
MASKS = {"all": (3, 8, 9, 10), "nocirrus": (3, 8, 9)}
SIZES_M = (200, 2000)
AREA_FRAC = 0.002
EBF_MIN = 70


def oco3_cells(year):
    fs = sorted(glob.glob(os.path.join(REPO, f"results/clouds/predictor/windows_inst/windows_1x1_{year}-??.parquet")))
    W = pd.concat([pd.read_parquet(f, columns=["lat", "lon", "lst", "glint", "modis_ebf_pct"]) for f in fs])
    W = W[(W.glint == 0) & W.lst.between(10, 11) & (W.modis_ebf_pct >= EBF_MIN)]
    c = W.assign(lat=np.round(W.lat), lon=np.round(W.lon)).groupby(["lat", "lon"]).size().rename("n_oco3")
    return c.reset_index()


def s2forest_cells():
    sys.path.insert(0, os.path.dirname(__file__))
    from s2_period_check import site_table             # forest sites, same test as the period check
    return site_table()[["lat", "lon"]].drop_duplicates()


def search(lon, lat, year, d0=None, d1=None):
    t0 = d0 or f"{year}-01-01"
    t1 = d1 or f"{year}-12-31"
    body = {"collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
            "datetime": f"{t0}T00:00:00Z/{t1}T23:59:59Z", "limit": 100, "fields": {"include": [
                "id", "properties.datetime", "properties.eo:cloud_cover", "properties.mgrs:utm_zone",
                "assets.scl.href", "properties.proj:epsg", "properties.s2:processing_baseline"]}}
    feats = []
    url, method = STAC, "post"
    for _ in range(20):
        err = None
        for k in range(10):
            try:
                r = requests.post(url, json=body, timeout=90) if method == "post" else requests.get(url, timeout=90)
                r.raise_for_status(); break
            except Exception as e:
                err = e; time.sleep(min(5 * 2 ** k, 120) * (0.5 + np.random.rand()))
        else:
            raise RuntimeError(f"STAC search failed at {lat},{lon}: {err}")
        d = r.json(); feats += d["features"]
        nxt = [l for l in d.get("links", []) if l.get("rel") == "next"]
        if not nxt:
            break
        body = nxt[0].get("body", body); url = nxt[0]["href"]; method = nxt[0].get("method", "GET").lower()
    return feats


def footprint_fracs(scl, px_m):
    valid = (scl > 0) & (scl != 1)                        # 0 no data, 1 saturated/defective
    out = {"valid_frac": float(valid.mean())}
    for mname, classes in MASKS.items():
        cloudy = np.isin(scl, classes) & valid
        out[f"cloud_px_{mname}"] = float(cloudy.sum() / max(valid.sum(), 1))
        for size in SIZES_M:
            k = int(round(size / px_m))
            cf = uniform_filter(cloudy.astype(np.float32), k, mode="constant")
            vf = uniform_filter(valid.astype(np.float32), k, mode="constant")
            h = k // 2
            sl = (slice(h, scl.shape[0] - (k - 1 - h)), slice(h, scl.shape[1] - (k - 1 - h)))
            ok = vf[sl] > 0.999                               # window fully valid and fully inside the box
            thr = AREA_FRAC if k * k * AREA_FRAC >= 1 else 0.5 / (k * k)   # 200 m at 20 m: no cloudy pixel
            out[f"cf_{size}_{mname}"] = float((cf[sl][ok] < thr).mean()) if ok.sum() else np.nan
            out[f"npos_{size}"] = int(ok.sum())
    return out


def read_box(href, lon, lat, half_m):
    with rasterio.open(href) as src:
        tr = pyproj.Transformer.from_crs(4326, src.crs, always_xy=True)
        x, y = tr.transform(lon, lat)
        w = from_bounds(x - half_m, y - half_m, x + half_m, y + half_m, src.transform)
        return src.read(1, window=w, boundless=True, fill_value=0), abs(src.res[0])


def do_site(lat, lon, year, half_m, min_valid, d0, d1):
    rows = []
    feats = search(lon, lat, year, d0, d1)
    by_date = {}
    for f in feats:
        by_date.setdefault(f["properties"]["datetime"][:10], []).append(f)
    with rasterio.Env(**GDAL_ENV):
        for date, fl in sorted(by_date.items()):
            best = None
            for f in sorted(fl, key=lambda f: f["properties"].get("eo:cloud_cover", 100)):
                try:
                    scl, px = read_box(f["assets"]["scl"]["href"], lon, lat, half_m)
                except Exception as e:
                    print(f"  read fail {f['id']}: {e}", flush=True); continue
                v = ((scl > 0) & (scl != 1)).mean()
                if best is None or v > best[0]:
                    best = (v, f, scl, px)
                if v > 0.999:
                    break
            if best is None or best[0] < min_valid:
                continue
            v, f, scl, px = best
            r = dict(lat=lat, lon=lon, date=date, time=f["properties"]["datetime"], item=f["id"],
                     scene_cc=f["properties"].get("eo:cloud_cover"), n_items=len(fl))
            r.update(footprint_fracs(scl, px))
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--sites", choices=["oco3", "s2forest", "both"], default="oco3")
    ap.add_argument("--oco3-year", type=int, default=2022)
    ap.add_argument("--box-km", type=float, default=20.0)
    ap.add_argument("--min-valid", type=float, default=0.9)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-sites", type=int, default=0)
    ap.add_argument("--start", help="YYYY-MM-DD (testing)")
    ap.add_argument("--end", help="YYYY-MM-DD (testing)")
    a = ap.parse_args()

    if a.sites == "oco3":
        C = oco3_cells(a.oco3_year)
    elif a.sites == "s2forest":
        C = s2forest_cells()
    else:
        C = pd.concat([oco3_cells(a.oco3_year), s2forest_cells()]).drop_duplicates(["lat", "lon"])
    C = C.sort_values(["lat", "lon"]).reset_index(drop=True)
    if a.max_sites:
        C = C.iloc[np.linspace(0, len(C) - 1, a.max_sites).astype(int)]
    test = bool(a.max_sites or a.start or a.end)
    outdir = os.path.join(REPO, "results/clouds/s2_scl"); os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"s2_scl_{a.sites}_{a.year}{'_test' if test else ''}.csv")
    part = out + ".part"
    done = set()
    if os.path.exists(part):
        P = pd.read_csv(part, usecols=["lat", "lon"]); done = set(zip(P.lat, P.lon))
    todo = [(r.lat, r.lon) for r in C.itertuples() if (r.lat, r.lon) not in done]
    print(f"{len(C)} sites, {len(todo)} to do, year {a.year}, box {a.box_km} km -> {out}", flush=True)

    t0 = time.time(); n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(do_site, lat, lon, a.year, a.box_km * 500, a.min_valid, a.start, a.end): (lat, lon)
                for lat, lon in todo}
        for fu in as_completed(futs):
            lat, lon = futs[fu]
            try:
                rows = fu.result()
            except Exception as e:
                print(f"site {lat},{lon} failed: {e}", flush=True); continue
            if not rows:
                rows = [dict(lat=lat, lon=lon, date="none")]
            pd.DataFrame(rows).to_csv(part, mode="a", header=not os.path.exists(part), index=False)
            n += 1
            if n % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} sites, {time.time() - t0:.0f} s", flush=True)
    P = pd.read_csv(part) if os.path.exists(part) else pd.DataFrame(columns=["lat", "lon"])
    missing = len(set(zip(C.lat, C.lon)) - set(zip(P.lat, P.lon)))
    if missing:
        print(f"{missing} sites failed; rerun the same command to retry them (progress kept in {part})")
    else:
        P[P.date != "none"].to_csv(out, index=False); os.remove(part)
        print("wrote", out)


if __name__ == "__main__":
    main()
