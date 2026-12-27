#!/usr/bin/env python
"""Persistence of clear-scene probability on the 0.05 deg GeoCarb grid: how fast cloudiness departs from its
climatology, and how much a near-real-time image says about the scene L minutes later.

Inputs: the hourly record (results/clouds/geocarb_hourly_record/<year>/hourly_<date>.nc, first ABI scan of each UTC
hour 09-23, 2022-2025) and the 10-min sample (results/clouds/geocarb_10min/<year>/scans_<date>.nc, every scan).
Variables (VARS): p_qf0_all_c02 (P(QF=0 sounding), ~7 km window model), p_qf0_all_1x1_c02 (~2 km) and abi6_clear
(ABI clear-sky mask, all pixels of the ~6 km footprint confidently clear; model-independent check).

Scales: the 0.05 deg cell, and box means over land cells at 0.25 deg (5x5 cells) and 1 deg (20x20); a box value is the
mean over its valid land cells (expected clear fraction), kept when >= half its land cells are valid and land is
>= 30 % of the box.

Passes (each writes under results/clouds/persistence/):
  prep  --month M [--src record|10min]  box means per scan -> boxes_<src>_<M>.npz; for the record also per-cell
        sums and counts per (UTC slot) -> work/sums_<M>.npz (climatology input)
  clim                                  climatology per calendar month and UTC hour from all record months:
        clim.npz (0.05 deg land cells + both box scales). Used for both sources: the 10-min sample interpolates it
        linearly in time of day; every day interpolates linearly between month centres (~ +-15 d smoothing).
  lags  --month M [--src record|10min]  anomaly a = v - clim. For every lag L (record: 1-12 h and 24 h; 10-min: 10 min
        to 3 h) and every valid pair (t, t+L) on the same day (24 h: same slot next day) accumulates per variable,
        scale, region, local solar hour of t: n, sum a0, a1, a0^2, a1^2, a0*a1, (v1-v0)^2, v0, v1, v0*v1
        -> stats_<src>_<M>.npz. Also abi6_clear clear-spell lengths at 0.05 deg per region (censored or not).
Damped persistence f = clim(t+L) + rho a(t) has Brier score / MSE  rho^2 S00 - 2 rho S01 + S11 against clim's S11, so
any rho (fitted per group, or on other years) is scored from these sums afterwards (cloud_persistence_summary.py).
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np
import xarray as xr

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "results/clouds/persistence")
SRC = {"record": ("results/clouds/geocarb_hourly_record", "hourly", 60),
       "10min": ("results/clouds/geocarb_10min", "scans", 10)}
VARS = ["p_qf0_all_c02", "p_qf0_all_1x1_c02", "abi6_clear"]
SCALES = {"0.05": 1, "0.25": 5, "1": 20}
REGIONS = {  # lat0, lat1, lon0, lon1 (the forest regions of plot_tropical_forests_americas.py, plus wider groups)
    "All land": None, "Forest (EBF>=70%)": "forest", "Non-forest": "nonforest",
    "Mesoamerica": (7, 19, -92, -77), "Choco / Pacific Colombia": (0, 8, -80, -76),
    "Guiana Shield": (1, 8, -62, -51), "Western Amazon": (-15, 3, -75, -62), "Eastern Amazon": (-12, 2, -62, -46),
    "Atlantic Forest": (-30, -8, -48, -34), "Cerrado": (-20, -8, -56, -44), "Southern S. America": (-35, -22, -65, -48),
}
LST_BINS = np.arange(6, 19)  # local solar hour of the first scan of a pair
H0 = 9  # first UTC hour of the record
STATS = ["n", "a0", "a1", "a00", "a11", "a01", "dv2", "v0", "v1", "v01"]


def lags_for(src):
    """Lags in slots; the last record entry (-1) is 'same slot next day'."""
    return list(range(1, 13)) + [-1] if src == "record" else list(range(1, 19))


def files(src, month):
    d, pre, _ = SRC[src]
    return sorted(glob.glob(os.path.join(REPO, d, month[:4], f"{pre}_{month}-*.nc")))


def grid():
    st = xr.open_dataset(os.path.join(REPO, SRC["record"][0], "static_grid.nc"))
    return st.lat.values.astype(np.float64), st.lon.values.astype(np.float64), st.land.values.astype(bool), \
        st.ebf_pct.values.astype(np.float32)


def slots_of(times, step):
    """Slot index of each scan time: minutes since 09:00 UTC of its day // step (rounded)."""
    t = times.astype("datetime64[s]")
    mins = (t - t.astype("datetime64[D]")).astype(np.int64) / 60.0 - H0 * 60
    return np.round((mins - 5) / step).astype(int)  # scans start at HH:00, midpoints ~HH:05


def read_day(f, var, nslot, step):
    """(nslot, nla, nlo) float32 with NaN where no data; slot axis on the source's regular time grid."""
    d = xr.open_dataset(f)
    ok = d.scan_ok.values
    k = slots_of(d.time.values, step)
    if var == "p_qf0_1km_ext":  # 1 km^2 footprint extrapolated from the four window sizes (footprint_size_extrap.py)
        from footprint_size_extrap import VARS as FV, p_1km
        x = p_1km(np.stack([d[v].values.astype(np.float32) for v in FV["qf0"]]))
    else:
        x = d[var].values.astype(np.float32)
    if var == "abi6_clear":
        x[x > 1] = np.nan
    out = np.full((nslot,) + x.shape[1:], np.nan, np.float32)
    for i in range(len(k)):
        if ok[i] and 0 <= k[i] < nslot:
            out[k[i]] = x[i]
    d.close()
    return out


def box_mean(x, f, land):
    """Box means over valid land cells (x: (..., nla, nlo)); NaN unless >= half the box's land cells are valid
    and land covers >= 30 % of the box."""
    if f == 1:
        return x
    sh = x.shape[:-2] + (x.shape[-2] // f, f, x.shape[-1] // f, f)
    xv = x[..., : sh[-4] * f, : sh[-2] * f].reshape(sh)
    good = np.isfinite(xv)
    cnt = good.sum(axis=(-3, -1))
    s = np.where(good, xv, 0).sum(axis=(-3, -1))
    nl = land[: sh[-4] * f, : sh[-2] * f].reshape(sh[-4], f, sh[-2], f).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / cnt
    return np.where((cnt >= 0.5 * nl) & (nl >= 0.3 * f * f) & (cnt > 0), m, np.nan).astype(np.float32)


def region_masks(lat, lon, ebf):
    """Boolean masks on a (lat, lon) grid for every region (ebf on the same grid)."""
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    out = {}
    for r, b in REGIONS.items():
        if b is None:
            out[r] = np.ones(LA.shape, bool)
        elif b == "forest":
            out[r] = ebf >= 70
        elif b == "nonforest":
            out[r] = ebf < 70
        else:
            out[r] = (LA >= b[0]) & (LA < b[1]) & (LO >= b[2]) & (LO < b[3])
    return out


def scale_grids(lat, lon, land, ebf):
    g = {}
    for s, f in SCALES.items():
        if f == 1:
            g[s] = dict(lat=lat, lon=lon, land=land, ebf=ebf)
        else:
            n1, n2 = len(lat) // f, len(lon) // f
            la = lat[: n1 * f].reshape(n1, f).mean(1)
            lo = lon[: n2 * f].reshape(n2, f).mean(1)
            eb = np.where(land, ebf, np.nan)[: n1 * f, : n2 * f].reshape(n1, f, n2, f)
            with np.errstate(invalid="ignore"):
                eb = np.nanmean(eb, axis=(1, 3))
            g[s] = dict(lat=la, lon=lo, land=np.isfinite(eb), ebf=np.nan_to_num(eb, nan=0.0))
    return g


# ----------------------------------------------------------------------------------------------------------- prep
def prep(a):
    _, _, step = SRC[a.src]
    nslot = 15 * 60 // step
    lat, lon, land, ebf = grid()
    fs = files(a.src, a.month)[: a.max_days or None]
    assert fs, f"no {a.src} files for {a.month}"
    days = [os.path.basename(f)[-13:-3] for f in fs]
    box = {(v, s): np.full((len(fs), nslot, len(lat) // f, len(lon) // f), np.nan, np.float16)
           for v in VARS for s, f in SCALES.items() if f > 1}
    il = np.flatnonzero(land.ravel())
    sums = {v: np.zeros((nslot, il.size), np.float32) for v in VARS} if a.src == "record" else None
    cnts = {v: np.zeros((nslot, il.size), np.uint16) for v in VARS} if a.src == "record" else None
    t0 = time.time()
    for i, f in enumerate(fs):
        for v in VARS:
            x = read_day(f, v, nslot, step)
            x[:, ~land] = np.nan
            for s, fac in SCALES.items():
                if fac > 1:
                    box[(v, s)][i] = box_mean(x, fac, land)
            if sums is not None:
                xl = x.reshape(nslot, -1)[:, il]
                g = np.isfinite(xl)
                sums[v] += np.where(g, xl, 0)
                cnts[v] += g
        print(f"  {days[i]} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.join(OUT, "work"), exist_ok=True)
    out = os.path.join(OUT, f"boxes_{a.src}_{a.month}.npz")
    np.savez_compressed(out + ".part.npz", days=np.array(days), step=step,
                        **{f"{v}__{s}": box[(v, s)] for (v, s) in box})
    os.replace(out + ".part.npz", out)
    if sums is not None:
        out = os.path.join(OUT, "work", f"sums_{a.month}.npz")
        np.savez(out + ".part.npz", **{f"sum__{v}": sums[v] for v in VARS}, **{f"cnt__{v}": cnts[v] for v in VARS})
        os.replace(out + ".part.npz", out)
    print(f"prep {a.src} {a.month}: {len(fs)} days ({time.time() - t0:.0f} s)", flush=True)


# ----------------------------------------------------------------------------------------------------------- clim
def clim(a):
    lat, lon, land, ebf = grid()
    il = np.flatnonzero(land.ravel())
    C = {f"{v}__0.05": np.full((12, 15, il.size), np.nan, np.float32) for v in VARS}
    shp = {sc: (15, len(lat) // f, len(lon) // f) for sc, f in SCALES.items() if f > 1}
    C.update({f"{v}__{sc}": np.full((12,) + shp[sc], np.nan, np.float32) for v in VARS for sc in shp})
    nmon = np.zeros(12, int)
    for m in range(1, 13):
        fs = sorted(glob.glob(os.path.join(OUT, "work", f"sums_????-{m:02d}.npz")))
        bs = sorted(glob.glob(os.path.join(OUT, f"boxes_record_????-{m:02d}.npz")))
        nmon[m - 1] = len(fs)
        for v in VARS:
            if not fs:
                continue
            s = sum(np.load(f)[f"sum__{v}"].astype(np.float64) for f in fs)
            c = sum(np.load(f)[f"cnt__{v}"].astype(np.float64) for f in fs)
            with np.errstate(invalid="ignore", divide="ignore"):
                C[f"{v}__0.05"][m - 1] = \
                    np.where(c >= a.min_count, s / c, np.nan)
            for sc, fac in SCALES.items():
                if fac == 1:
                    continue
                x = np.concatenate([np.load(f)[f"{v}__{sc}"].astype(np.float32) for f in bs])  # (days, slot, y, x)
                g = np.isfinite(x)
                n = g.sum(0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    C[f"{v}__{sc}"][m - 1] = \
                        np.where(n >= a.min_count, np.where(g, x, 0).sum(0) / n, np.nan)
        print(f"  month {m:02d}: {len(fs)} record months", flush=True)
    np.savez(os.path.join(OUT, "clim.npz"), months_used=nmon, land_index=il, **C)
    print(f"wrote {os.path.join(OUT, 'clim.npz')}", flush=True)


def clim_for_day(C, key, day, step):
    """Climatology for one day on the source's slot grid: linear in day of year between month centres, and (10-min)
    linear in time of day between the hourly slots (HH:05)."""
    t = np.datetime64(day)
    y = int(day[:4])
    m = int(day[5:7])
    cen = lambda yy, mm: np.datetime64(f"{yy:04d}-{mm:02d}-01") + (
        (np.datetime64(f"{yy + (mm == 12):04d}-{mm % 12 + 1:02d}-01") - np.datetime64(f"{yy:04d}-{mm:02d}-01")) / 2)
    c0 = cen(y, m)
    if t >= c0:
        m2, y2 = (m % 12 + 1, y + (m == 12))
    else:
        m2, y2 = ((m - 2) % 12 + 1, y - (m == 1))
    c2 = cen(y2, m2)
    w = float(abs((t - c0) / (c2 - c0)))
    A, B = C[key][m - 1], C[key][m2 - 1]
    x = np.where(np.isfinite(B), (1 - w) * A + w * B, A)
    if step == 60:
        return x
    k = step / 60.0 * np.arange(15 * 60 // step)  # hours after 09:05
    i0 = np.minimum(np.floor(k).astype(int), 14)
    i1 = np.minimum(i0 + 1, 14)
    f = (k - i0).reshape((-1,) + (1,) * (x.ndim - 1))
    return np.where(np.isfinite(x[i1]), (1 - f) * x[i0] + f * x[i1], x[i0])


# ----------------------------------------------------------------------------------------------------------- lags
def lags(a):
    _, _, step = SRC[a.src]
    nslot = 15 * 60 // step
    L = lags_for(a.src)
    lat, lon, land, ebf = grid()
    G = scale_grids(lat, lon, land, ebf)
    C = np.load(os.path.join(OUT, "clim.npz"))
    il = C["land_index"]
    fs = files(a.src, a.month)[: a.max_days or None]
    B = np.load(os.path.join(OUT, f"boxes_{a.src}_{a.month}.npz"))
    days = list(B["days"])
    assert days == [os.path.basename(f)[-13:-3] for f in fs], "box file and day files differ"
    sub = a.subsample if a.src == "10min" else 1
    res = np.zeros((len(VARS), len(SCALES), len(REGIONS), len(LST_BINS), len(L), len(STATS)), np.float64)
    spells = np.zeros((len(REGIONS), nslot + 1, 2), np.int64)  # region, length (slots), censored
    t0 = time.time()
    for iv, v in enumerate(VARS):
        for isc, (sc, fac) in enumerate(SCALES.items()):
            g = G[sc]
            if fac == 1:
                cells = np.zeros(land.shape, bool)
                cells[::sub, ::sub] = True
                cells &= land
                pick = np.flatnonzero(cells.ravel())
                # clim is stored on land cells; map picked cells to their position in il
                pos = np.searchsorted(il, pick)
                lon_c = np.broadcast_to(lon, land.shape).ravel()[pick]
                rmask = {r: m.ravel()[pick] for r, m in region_masks(lat, lon, ebf).items()}
            else:
                cells = g["land"]
                pick = np.flatnonzero(cells.ravel())
                lon_c = np.broadcast_to(g["lon"], cells.shape).ravel()[pick]
                rmask = {r: m.ravel()[pick] for r, m in region_masks(g["lat"], g["lon"], g["ebf"]).items()}
            # local solar hour bin of each (slot, cell) as the first scan of a pair
            utc = H0 + (5 + step * np.arange(nslot)) / 60.0
            lst = np.floor((utc[:, None] + lon_c[None, :] / 15.0) % 24).astype(int)
            hb = lst - LST_BINS[0]
            hb[(hb < 0) | (hb >= len(LST_BINS))] = -1
            acc = np.zeros((len(L), len(STATS), nslot, pick.size), np.float32)
            prev = None
            for i, f in enumerate(fs):
                if fac == 1:
                    x = read_day(f, v, nslot, step).reshape(nslot, -1)[:, pick]
                    c = clim_for_day(C, f"{v}__0.05", days[i], step)[:, pos]
                else:
                    x = B[f"{v}__{sc}"][i].astype(np.float32).reshape(nslot, -1)[:, pick]
                    c = clim_for_day(C, f"{v}__{sc}", days[i], step).reshape(nslot, -1)[:, pick]
                an = x - c
                for il_, lg in enumerate(L):
                    if lg == -1:
                        if prev is None or np.datetime64(days[i]) - np.datetime64(days[i - 1]) != np.timedelta64(1, "D"):
                            continue
                        (x0, a0), (x1, a1) = prev, (x, an)
                    else:
                        x0, a0, x1, a1 = x[:-lg], an[:-lg], x[lg:], an[lg:]
                    ok = np.isfinite(a0) & np.isfinite(a1)
                    z = lambda q: np.where(ok, q, 0)
                    a0z, a1z, x0z, x1z = z(a0), z(a1), z(x0), z(x1)
                    n0 = x0.shape[0]
                    for k, q in enumerate((ok, a0z, a1z, a0z * a0z, a1z * a1z, a0z * a1z, (x1z - x0z) ** 2,
                                           x0z, x1z, x0z * x1z)):
                        acc[il_, k, :n0] += q
                prev = (x, an)
                if fac == 1 and v == "abi6_clear":
                    spell_hist(x, rmask, spells)
            # reduce per-cell sums to (region, LST bin)
            for ir, r in enumerate(REGIONS):
                rm = rmask[r]
                if not rm.any():
                    continue
                h = hb[:, rm]
                okh = h >= 0
                for il_ in range(len(L)):
                    for k in range(len(STATS)):
                        res[iv, isc, ir, :, il_, k] = np.bincount(h[okh], weights=acc[il_, k][:, rm][okh],
                                                                  minlength=len(LST_BINS))
            print(f"  {v} {sc}: {pick.size} cells ({time.time() - t0:.0f} s)", flush=True)
    out = os.path.join(OUT, f"stats_{a.src}_{a.month}.npz")
    np.savez(out + ".part.npz", stats=res, spells=spells, vars=VARS, scales=list(SCALES), regions=list(REGIONS),
             lst_bins=LST_BINS, lags=np.array(L), stat_names=STATS, step=step, month=a.month, ndays=len(fs),
             subsample=sub)
    os.replace(out + ".part.npz", out)
    print(f"lags {a.src} {a.month}: {len(fs)} days ({time.time() - t0:.0f} s)", flush=True)


def spell_hist(x, rmask, spells):
    """Clear-spell lengths (consecutive clear scans) per cell; censored when bounded by missing data or the day's
    edge rather than an observed cloudy scan. x: (nslot, ncell) with 1 clear, 0 cloudy, NaN missing."""
    s = np.where(np.isnan(x), -1, x).astype(np.int8).T  # (cell, slot)
    s = np.pad(s, ((0, 0), (1, 1)), constant_values=-1)
    one = s == 1
    st = one[:, 1:-1] & ~one[:, :-2]
    en = one[:, 1:-1] & ~one[:, 2:]
    ci, si = np.nonzero(st)
    _, ei = np.nonzero(en)  # same row-major order: k-th start pairs with k-th end
    ln = ei - si + 1
    cens = ((s[ci, si] == -1) | (s[ci, ei + 2] == -1)).astype(int)  # neighbours in the padded array
    for ir, r in enumerate(REGIONS):
        m = rmask[r][ci]
        np.add.at(spells[ir], (ln[m], cens[m]), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prep", "clim", "lags"])
    ap.add_argument("--month", help="YYYY-MM")
    ap.add_argument("--src", default="record", choices=list(SRC))
    ap.add_argument("--subsample", type=int, default=2, help="10-min source: every n-th 0.05 deg cell each way")
    ap.add_argument("--min-count", type=int, default=20, help="clim: fewest valid days per cell, month and hour")
    ap.add_argument("--max-days", type=int, default=0, help="testing: first N days of the month")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--vars", default="", help="comma list overriding VARS, e.g. p_qf0_1km_ext,p_qf0_all_1x1_c02 "
                    "(use with a separate --out)")
    a = ap.parse_args()
    globals()["OUT"] = a.out
    if a.vars:
        globals()["VARS"] = a.vars.split(",")
    {"prep": prep, "clim": clim, "lags": lags}[a.step](a)


if __name__ == "__main__":
    main()
