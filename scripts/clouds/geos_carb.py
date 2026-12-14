#!/usr/bin/env python
"""Column-average XCO2 (and XCH4 where available) over BOX from the GEOS carbon products, for one day.

--product vPRE (default): https://portal.nccs.nasa.gov/datashare/gmao/geos_carb/carbon/vPRE/netcdf/
  ghg_inst_3hr_glo_L1440x721_v72/<YYYY>/<MM>/geos_carbon_vPRE.ghg_inst_3hr_glo_L1440x721_v72.<YYYYMMDD>_<HH>00z.nc4
  instantaneous every 3 h, 0.25 deg, 72 levels, 2015-2025: CO2 (assimilated), CO2SIM (no assimilation), PS, ZL.
  No CH4 and no humidity: with --qv geosfp (default for vPRE) the dry-air weights use specific humidity from GEOS FP
  inst3_3d_asm_Nv (same 72 GEOS layers, instantaneous at the same 3-hourly times, 0.25 x 0.3125 deg; NCCS OPeNDAP,
  interpolated linearly in longitude to the vPRE grid; same latitudes). The total-air average is also written
  (xco2_totalair) to quantify the water-vapour effect. Files (~340 MB) are downloaded, reduced and deleted.
--product vNRT: .../vNRT/netcdf/ghg_inst_3hr_glo_L2880x1441_v72/ (0.125 deg, Feb 2026 onwards): CO2, CH4, CO
  (assimilated and SIM), PS, QW, ZL; 4.2 GB files with one gzip chunk per global level, read over HTTP range requests.
  Weights are dry-air delp (1 - QW).

  delp_k = dak_k + dbk_k * PS   (GEOS 72-level hybrid layers, scripts/clouds/geos72_dak_dbk.txt, fitted exactly to
                                 GEOS FP delp/ps; level 1 = top, checked with ZL)
  X      = sum_k x_k w_k / sum_k w_k,  w_k = delp_k (1 - q_k) [vNRT] or delp_k [vPRE];  no averaging kernel.
x = assimilated fields, or the free-running *SIM fields with --sim.

Output: results/clouds/geoscarb/geoscarb_<product>_xgas[sim]_<YYYYMMDD>.nc: xco2 (ppm) [and xch4 (ppb)] every 3 h from
--hours (default 09 UTC to 00 UTC of the next day, the span of the ABI scans used), and surface pressure.
"""
from __future__ import annotations

import argparse
import io
import os
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import h5py
import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE = "https://portal.nccs.nasa.gov/datashare/gmao/geos_carb/carbon/"
URLS = {"vNRT": BASE + "vNRT/netcdf/ghg_inst_3hr_glo_L2880x1441_v72/{t:%Y}/{t:%m}/"
                       "GEOS.carbon-vNRT.ghg_inst_3hr_glo_L2880x1441_v72.{t:%Y-%m-%dT%H}00Z.nc4",
        "vPRE": BASE + "vPRE/netcdf/ghg_inst_3hr_glo_L1440x721_v72/{t:%Y}/{t:%m}/"
                       "geos_carbon_vPRE.ghg_inst_3hr_glo_L1440x721_v72.{t:%Y%m%d_%H}00z.nc4"}
BOX = (-35.5, 20.5, -85.5, -29.5)


class HTTPRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests with a small LRU block cache (enough for h5py)."""

    def __init__(self, url, block=4 << 20, nblocks=24):
        self.url, self.block, self.nblocks, self.pos, self.cache = url, block, nblocks, 0, OrderedDict()
        for k in range(6):  # transient 5xx from the server: retry
            try:
                req = urllib.request.Request(url, method="HEAD")
                self.size = int(urllib.request.urlopen(req, timeout=120).headers["Content-Length"])
                break
            except urllib.error.HTTPError as e:
                if e.code < 500 or k == 5:
                    raise
                time.sleep(30 * (k + 1))
        self.nbytes = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _blk(self, i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        a, b = i * self.block, min((i + 1) * self.block, self.size) - 1
        for k in range(6):
            try:
                r = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
                d = urllib.request.urlopen(r, timeout=300).read()
                if len(d) != b - a + 1:  # short read: retry
                    raise IOError(f"short range read {len(d)} of {b - a + 1} bytes")
                break
            except Exception:
                if k == 5:
                    raise
                time.sleep(10 * (k + 1))
        self.nbytes += len(d)
        self.cache[i] = d
        if len(self.cache) > self.nblocks:
            self.cache.popitem(last=False)
        return d

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        mv, p, end, w = memoryview(buf), self.pos, self.pos + n, 0
        while p < end:
            i = p // self.block
            d = self._blk(i)
            o = p - i * self.block
            chunk = d[o:o + (end - p)]
            mv[w:w + len(chunk)] = chunk
            w += len(chunk)
            p += len(chunk)
        self.pos = end
        return n


def _download(url, tmp):
    path = os.path.join(tmp, f"{os.getpid()}_{os.path.basename(url)}")
    for k in range(6):
        try:
            with urllib.request.urlopen(url, timeout=600) as r, open(path, "wb") as f:
                size = int(r.headers.get("Content-Length", -1))
                while True:
                    b = r.read(16 << 20)
                    if not b:
                        break
                    f.write(b)
            if size > 0 and os.path.getsize(path) != size:  # connection closed early without an error
                raise IOError(f"truncated download {os.path.getsize(path)} of {size} bytes")
            return path
        except Exception:
            if k == 5:
                raise
            time.sleep(15 * (k + 1))


GEOSFP_ASM = "https://opendap.nccs.nasa.gov/dods/GEOS-5/fp/0.25_deg/assim/inst3_3d_asm_Nv"


def geosfp_qv(day, cache_dir):
    """GEOS FP specific humidity (72 levels) over BOX, 00 UTC of day to 00 UTC of the next day (cached)."""
    out = os.path.join(cache_dir, f"geosfp_qv_{day:%Y%m%d}.nc")
    if not os.path.exists(out):
        for k in range(5):
            try:
                ds = xr.open_dataset(GEOSFP_ASM)
                q = ds[["qv"]].sel(time=slice(day, day + timedelta(hours=24)), lat=slice(BOX[0] - 0.5, BOX[1] + 0.5),
                                   lon=slice(BOX[2] - 0.5, BOX[3] + 0.5)).load()
                break
            except Exception:
                if k == 4:
                    raise
                time.sleep(30 * (k + 1))
        q.attrs.update(source=GEOSFP_ASM)
        q.to_netcdf(out)
    return xr.open_dataset(out).load()


def column(t, sim=False, product="vPRE", tmp="/tmp", qext=None, co_only=False):
    """XCO2 (ppm), XCH4 (ppb, vNRT only) and PS over BOX at time t; co_only (vNRT): XCO (ppb) and XH2O (ppm) only."""
    url = URLS[product].format(t=t)
    if product == "vNRT":
        fh = HTTPRangeFile(url)
        src, nbytes = fh, lambda: fh.nbytes
    else:
        src = _download(url, tmp)
        nbytes = lambda: os.path.getsize(src)  # noqa: E731
    mb = 0.0
    with h5py.File(src, "r") as f:
        lat, lon = f["lat"][...], f["lon"][...]
        i = np.where((lat >= BOX[0]) & (lat <= BOX[1]))[0]
        j = np.where((lon >= BOX[2]) & (lon <= BOX[3]))[0]
        si, sj = slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1)
        ps = f["PS"][0, si, sj].astype(np.float64)
        if "QW" in f:
            q = f["QW"][0, :, si, sj].astype(np.float64)
        elif qext is not None:
            q = qext.qv.sel(time=np.datetime64(t)).interp(lat=lat[si], lon=lon[sj]).values.astype(np.float64)
        else:
            q = 0.0
        zl = f["ZL"][0, [0, -1], si, sj]
        assert np.nanmean(zl[0]) > np.nanmean(zl[1]), "expected level 1 = top"
        if co_only:
            co = f["COSIM" if sim else "CO"][0, :, si, sj].astype(np.float64)
            co2 = ch4 = None
        else:
            co2 = f["CO2SIM" if sim else "CO2"][0, :, si, sj].astype(np.float64)
            ch4 = f["CH4SIM" if sim else "CH4"][0, :, si, sj].astype(np.float64) if "CH4" in f else None
        mb = nbytes() / 1e6
    if product != "vNRT":
        os.remove(src)
    c = np.loadtxt(os.path.join(HERE, "geos72_dak_dbk.txt"))
    w = (c[:, 0, None, None] + c[:, 1, None, None] * ps[None]) * (1 - q)
    W = w.sum(0)
    if co_only:
        # QW is specific humidity (kg/kg moist air); dry-air mole fraction of H2O = q/(1-q) * M_d/M_w
        w0 = c[:, 0, None, None] + c[:, 1, None, None] * ps[None]
        xh2o = ((q / (1 - q)) * (28.9647 / 18.01528) * w).sum(0) / W * 1e6
        return dict(lat=lat[si], lon=lon[sj], ps=ps, xco=(co * w).sum(0) / W * 1e9, xh2o=xh2o, mbytes=mb,
                    dry_weights=True)
    out = dict(lat=lat[si], lon=lon[sj], ps=ps, xco2=(co2 * w).sum(0) / W * 1e6, mbytes=mb)
    w0 = c[:, 0, None, None] + c[:, 1, None, None] * ps[None]  # total-air weights, for comparison
    out["xco2_totalair"] = (co2 * w0).sum(0) / w0.sum(0) * 1e6
    out["dry_weights"] = bool(np.ndim(q))
    if ch4 is not None:
        out["xch4"] = (ch4 * w).sum(0) / W * 1e9
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--sim", action="store_true", help="use the free-running CO2SIM/CH4SIM instead of assimilated")
    ap.add_argument("--product", default="vPRE", choices=list(URLS))
    ap.add_argument("--hours", default="9,24", help="first,last UTC hour of the 3-hourly fields (default 09-24: the ABI "
                    "scans used are 09-24 UTC, so earlier fields are never needed)")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--qv", default="geosfp", choices=["geosfp", "none"],
                    help="humidity for dry-air weights when the product has none (vPRE)")
    ap.add_argument("--qv-dir", default=os.path.join(REPO, "results/clouds/geosfp"))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--co-only", action="store_true", help="vNRT: read only CO (+PS, QW) -> geoscarb_vNRT_xco_<date>.nc "
                    "with xco (ppb, dry air) and xh2o (ppm)")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results/clouds/geoscarb"))
    a = ap.parse_args()
    T0 = time.time()
    day = datetime.fromisoformat(a.date)
    h0, h1 = map(int, a.hours.split(","))
    times = [day + timedelta(hours=h) for h in range(h0, h1 + 1, 3)]
    os.makedirs(a.out_dir, exist_ok=True)
    if a.co_only and a.product != "vNRT":
        ap.error("--co-only needs --product vNRT (vPRE has no CO)")
    kind = "xco" if a.co_only else "xgas"
    out = os.path.join(a.out_dir, f"geoscarb_{a.product}_{kind}{'sim' if a.sim else ''}_{day:%Y%m%d}.nc")
    qext = None
    if a.product == "vPRE" and a.qv == "geosfp":
        os.makedirs(a.qv_dir, exist_ok=True)
        qext = geosfp_qv(day, a.qv_dir)
    def safe(t):  # a 3-hourly field missing from the archive (HTTP 404): skip it
        try:
            return column(t, a.sim, a.product, a.tmp, qext, a.co_only)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"  missing in archive: {t:%Y-%m-%d %H} UTC", flush=True)
                return None
            raise
    with ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(safe, times))
    times = [t for t, r in zip(times, res) if r is not None]
    res = [r for r in res if r is not None]
    if len(res) < 2:
        raise SystemExit(f"{a.date}: fewer than 2 fields available, nothing written")
    r0 = res[0]
    if a.co_only:
        ds = xr.Dataset(dict(
            xco=(("time", "lat", "lon"), np.stack([r["xco"] for r in res]).astype(np.float32),
                 dict(units="ppb", long_name="dry-air pressure-weighted column-average CO" + (" (COSIM)" if a.sim else ""))),
            xh2o=(("time", "lat", "lon"), np.stack([r["xh2o"] for r in res]).astype(np.float32),
                  dict(units="ppm", long_name="dry-air pressure-weighted column-average H2O mole fraction")),
            ps=(("time", "lat", "lon"), np.stack([r["ps"] for r in res]).astype(np.float32), dict(units="Pa"))),
            coords=dict(time=np.array(times, dtype="datetime64[ns]"), lat=r0["lat"], lon=r0["lon"]))
        ds.attrs.update(source=URLS[a.product].split("{")[0], product=a.product, script=os.path.relpath(__file__, REPO),
                        weights="delp*(1-QW), delp from scripts/clouds/geos72_dak_dbk.txt")
        ds.to_netcdf(out, encoding={k: {"zlib": True} for k in ds.data_vars})
        print(f"wrote {out}: {len(times)} times, XCO {float(ds.xco.min()):.0f}-{float(ds.xco.max()):.0f} ppb, "
              f"{sum(r['mbytes'] for r in res) / 1e3:.1f} GB read ({time.time() - T0:.0f} s)", flush=True)
        return
    wtxt = "dry-air" if res[0]["dry_weights"] else "total-air"
    data = dict(xco2=(("time", "lat", "lon"), np.stack([r["xco2"] for r in res]).astype(np.float32),
                      dict(units="ppm", long_name=f"{wtxt} pressure-weighted column-average CO2"
                           + (" (CO2SIM)" if a.sim else " (CO2, assimilated)"))),
                ps=(("time", "lat", "lon"), np.stack([r["ps"] for r in res]).astype(np.float32), dict(units="Pa")),
                xco2_totalair=(("time", "lat", "lon"), np.stack([r["xco2_totalair"] for r in res]).astype(np.float32),
                               dict(units="ppm", long_name="total-air (wet) pressure-weighted column-average CO2, "
                                                           "for comparison")))
    if "xch4" in r0:
        data["xch4"] = (("time", "lat", "lon"), np.stack([r["xch4"] for r in res]).astype(np.float32),
                        dict(units="ppb", long_name=f"{wtxt} pressure-weighted column-average CH4"
                             + (" (CH4SIM)" if a.sim else " (CH4, assimilated)")))
    ds = xr.Dataset(data, coords=dict(time=np.array(times, dtype="datetime64[ns]"), lat=r0["lat"], lon=r0["lon"]))
    ds.attrs.update(source=URLS[a.product].split("{")[0], product=a.product, script=os.path.relpath(__file__, REPO),
                    weights=("delp*(1-QW)" if a.product == "vNRT" else "delp*(1-qv), qv from GEOS FP inst3_3d_asm_Nv"
                             if qext is not None else "delp") + ", delp from scripts/clouds/geos72_dak_dbk.txt")
    ds.to_netcdf(out, encoding={k: {"zlib": True} for k in ds.data_vars})
    print(f"wrote {out}: {len(times)} times, XCO2 {float(ds.xco2.min()):.1f}-{float(ds.xco2.max()):.1f} ppm"
          + (f", XCH4 {float(ds.xch4.min()):.0f}-{float(ds.xch4.max()):.0f} ppb" if "xch4" in ds else "")
          + f", {sum(r['mbytes'] for r in res) / 1e3:.1f} GB read ({time.time() - T0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
