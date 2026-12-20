#!/usr/bin/env python
"""Reproduce Frankenberg et al. (2024) Sentinel-2 cloud-free fractions with Cloud Score+.

Method from the paper (GRL 2024, doi:10.1029/2024GL108791): Cloud Score+ in Earth
Engine, pixels with score < 0.65 are cloud or shadow; a square window the size of
the footprint is slid over the image; a footprint is cloud-free if less than 0.2 %
of it is cloudy; per Sentinel-2 date, the fraction of window positions in the
1 deg x 1 deg cell that are cloud-free.

Checked against the authors' per-date values (Jun-Sep 2021, three cells, 106 dates): cs_cdf < 0.65 on the native
10 m grid of a same-day mosaic, over the cell whose SW corner is (lat, lon), gives r 0.99-1.00 at 200 m and 2 km
and mean differences below 0.015; 'cs' < 0.65 is far too cloudy (r 0.87-0.99, up to 4x fewer clear at 200 m).

Details the paper leaves open are run as variants, so the per-date values can be
compared with the authors' own (results/clouds/frankenberg_s2/S2_<lat>_<lon>.csv):
  nat   'cs' band, 10 m, native UTM grid of the day's first tile, same-day mosaic
  geo   as nat, but evaluated on an EPSG:4326 grid at 10 m (what an unprojected
        mosaic falls back to when only a scale is given)
  cdf   as nat, 'cs_cdf' band  <- matches the authors' values (default)
  csNN / cdfNN   as nat / cdf with threshold 0.NN instead of 0.65 (e.g. cs40)

Whole-cell 2 km windows at 10 m exceed Earth Engine's interactive time limit, so
each cell is a batch table export to Google Drive (folder --folder), run in the
Cloud project given by --project or $EE_PROJECT; fetch downloads the tables.

  submit   start one export per cell
  status   list this script's export tasks
  fetch    download finished tables to results/clouds/csplus/

--land keeps only window centres on land (ESA WorldCover v200, permanent water and open sea
excluded), to match the land-only ABI models in coastal cells, where a clear strip of sea can
otherwise push cf_2000 past the 0.02 pass threshold while the land is cloudy.
"""
import argparse, os, sys
import ee

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "results", "clouds", "csplus")
CS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
WORLDCOVER = "ESA/WorldCover/v200"   # 10 m land cover; class 80 = permanent water (sea and inland)
THR, AREA = 0.65, 0.002
FOOTPRINTS = (200, 2000)
VARIANTS = ("nat", "geo", "cdf")


def parse_variant(v):
    """-> (band, threshold, grid) for a variant name."""
    if v in ("nat", "geo"):
        return "cs", THR, v
    if v == "cdf":
        return "cs_cdf", THR, "nat"
    for pre, band in (("cdf", "cs_cdf"), ("cs", "cs")):
        if v.startswith(pre) and v[len(pre):].isdigit():
            return band, int(v[len(pre):]) / 100, "nat"
    raise argparse.ArgumentTypeError(f"unknown variant {v}")
PREFIX = "csplus_repro"


def cell_geom(lat, lon):
    """Frankenberg's S2_<lat>_<lon> files name the cell's south-west corner (checked against
    their values: r 0.97-0.99 for the corner cell, 0.8-0.9 for a cell centred on lat, lon)."""
    return ee.Geometry.Rectangle([lon, lat, lon + 1, lat + 1], None, False)


def land_mask():
    """1 on land, 0 on WorldCover permanent water (80) or outside its tiles (open sea)."""
    return ee.ImageCollection(WORLDCOVER).first().unmask(80).neq(80)


def day_feature(day, cell, variants, footprints=FOOTPRINTS, land=False):
    d0 = ee.Date(day)
    col = ee.ImageCollection(CS).filterBounds(cell).filterDate(d0, d0.advance(1, "day"))
    nat = col.first().select("cs").projection()
    props = {"date": day, "n_tiles": col.size()}
    for v in variants:
        band, thr, grid = parse_variant(v)
        proj = ee.Projection("EPSG:4326").atScale(10) if grid == "geo" else nat.atScale(10)
        cloudy = col.select(band).mosaic().lt(thr).setDefaultProjection(proj)
        for fp in footprints:
            r = int(round(fp / 20))                  # half width in 10 m pixels: 200 m -> 21 px, 2 km -> 201 px
            k = ee.Kernel.square(r, "pixels", True)
            frac = cloudy.reduceNeighborhood(ee.Reducer.mean(), k, optimization="boxcar")
            clear = frac.lt(AREA)
            if land:                                 # window centres on land only (the ABI models see land only)
                clear = clear.updateMask(land_mask())
            val = clear.reduceRegion(ee.Reducer.mean(), cell, crs=proj, maxPixels=1e11, tileScale=16)
            props[f"cf_{fp}_{v}"] = val.values().get(0)
    valid = col.select("cs").mosaic().mask().setDefaultProjection(nat.atScale(10))
    props["valid_frac"] = valid.reduceRegion(ee.Reducer.mean(), cell, crs=nat.atScale(100),
                                             maxPixels=1e9).values().get(0)
    if land:
        props["land_frac"] = land_mask().reduceRegion(ee.Reducer.mean(), cell, crs=nat.atScale(100),
                                                      maxPixels=1e9).values().get(0)
    return ee.Feature(None, props)


def days_in(cell, start, end):
    col = ee.ImageCollection(CS).filterBounds(cell).filterDate(start, end)
    return col.aggregate_array("system:time_start").map(
        lambda t: ee.Date(t).format("YYYY-MM-dd")).distinct().sort()


def submit(a):
    for c in a.cells:
        lat, lon = map(float, c.split(","))
        cell = cell_geom(lat, lon)
        days = days_in(cell, a.start, a.end)
        if a.max_days:
            days = days.slice(0, a.max_days)
        fc = ee.FeatureCollection(days.map(lambda d: day_feature(d, cell, a.variants, a.footprints, a.land)))
        name = f"{PREFIX}_{lat:.1f}_{lon:.1f}_{a.start[:4]}{a.tag}".replace(".", "p").replace("-", "m")
        cols = ["date", "n_tiles", "valid_frac"] + (["land_frac"] if a.land else []) + [f"cf_{fp}_{v}" for v in a.variants for fp in a.footprints]
        t = ee.batch.Export.table.toDrive(collection=fc, description=name, folder=a.folder,
                                          fileNamePrefix=name, fileFormat="CSV", selectors=cols)
        t.start()
        print(f"submitted {name}: {t.id}")


def my_tasks():
    return [t for t in ee.data.getTaskList() if t.get("description", "").startswith(PREFIX)]


def status(a):
    for t in my_tasks():
        rt = (t.get("update_timestamp_ms", 0) - t.get("start_timestamp_ms", 0)) / 6e4 if t.get("start_timestamp_ms") else 0
        print(f"{t['description']:45s} {t['state']:10s} {rt:6.1f} min {t.get('error_message', '')}")


def fetch(a):
    """Download finished tables from the Drive folder (Drive API billed to --project)."""
    import requests
    import google.auth.transport.requests as tr
    cred = ee.data.get_persistent_credentials()
    cred.refresh(tr.Request())
    H = {"Authorization": "Bearer " + cred.token, "X-Goog-User-Project": a.project}
    os.makedirs(OUT, exist_ok=True)
    q = f"name contains '{PREFIX}' and trashed = false and mimeType != 'application/vnd.google-apps.folder'"
    r = requests.get("https://www.googleapis.com/drive/v3/files", headers=H,
                     params={"q": q, "fields": "files(id,name)", "pageSize": 1000}, timeout=60)
    r.raise_for_status()
    for f in r.json()["files"]:
        dest = os.path.join(OUT, f["name"])
        if os.path.exists(dest) and not a.overwrite:
            continue
        b = requests.get(f"https://www.googleapis.com/drive/v3/files/{f['id']}", headers=H,
                         params={"alt": "media"}, timeout=300)
        b.raise_for_status()
        open(dest, "wb").write(b.content)
        print("fetched", dest)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("submit", "status", "fetch"))
    p.add_argument("--cells", nargs="+", default=[], help="lat,lon south-west corners of 1 deg cells (Frankenberg S2_<lat>_<lon> naming)")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default="2022-01-01")
    p.add_argument("--variants", nargs="+", default=["cdf"])
    p.add_argument("--footprints", nargs="+", type=int, default=list(FOOTPRINTS), help="window sizes (m)")
    p.add_argument("--land", action="store_true",
                   help="count only window centres on land (ESA WorldCover, water class 80 and open sea excluded); "
                        "use a --tag such as _oco3land")
    p.add_argument("--max-days", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--folder", default="geocarb_csplus")
    p.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if not a.project:
        sys.exit("give --project or set EE_PROJECT")
    for v in a.variants:
        parse_variant(v)
    ee.Initialize(project=a.project)
    {"submit": submit, "status": status, "fetch": fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
