#!/usr/bin/env python
"""Animate the ~7 km clear-window predictor next to what ABI actually saw, for a few days.

Each frame (every --step minutes of daylight):
  left   model probability that a ~7 km area (OCO-3 3x4 window analogue) is fully cloud-clear (target clear12 of
         scripts/clouds/prototype_window_predictor.py), on a 0.05 deg grid. The model is refit on all fixed-grid
         windows. Its inputs are geometry, MODIS land cover / albedo and the ABI *monthly* clear-probability
         climatology, so it shows the expected clear probability, not the clouds on that day.
  right  the instantaneous GOES-16 ABI clear-sky mask at 6 km (all 3x3 2-km pixels ACM = 0, DQF good), as the
         fraction of such 6 km footprints per 0.05 deg cell, from the full-disk scan nearest the frame time.
  dots   OCO-3 3x4 windows observed within +/- half a step of the frame (green all clear, red not), on both panels.

ABI files are streamed from the public NOAA bucket. Output: plots/clouds/anim_window_pred_<start>_<ndays>d.gif
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import tempfile
import time
import warnings
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from scipy.ndimage import minimum_filter  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from abi_clear_footprints import BUCKET, _get, fixed_grid_latlon, key_time, local_time_and_sza  # noqa: E402
from plot_tropical_forests_americas import REGIONS  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def list_hour(t):
    import re
    prefix = f"ABI-L2-ACMF/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/"
    txt = _get(f"{BUCKET.format(sat='noaa-goes16')}/?list-type=2&prefix={prefix}").decode()
    return [k for k in re.findall(r"<Key>([^<]+)</Key>", txt) if k.endswith(".nc")]


def abi_frame(t, tmp, geo):
    """ABI 6 km strict clear fraction per grid cell for the full-disk scan nearest t (scan midpoint)."""
    keys = list_hour(t) + list_hour(t - timedelta(hours=1))
    k = min(keys, key=lambda k: abs((key_time(k) + timedelta(minutes=5) - t).total_seconds()))
    path = os.path.join(tmp, "acm.nc")
    with open(path, "wb") as f:
        f.write(_get(f"{BUCKET.format(sat='noaa-goes16')}/{k}"))
    with xr.open_dataset(path) as ds:
        if geo.get("lat") is None:
            p = ds.goes_imager_projection.attrs
            lat, lon = fixed_grid_latlon(ds.x.values, ds.y.values, p["longitude_of_projection_origin"],
                                         p["perspective_point_height"], p["semi_major_axis"], p["semi_minor_axis"])
            la0, la1, lo0, lo1 = geo["box"]
            inside = np.isfinite(lat) & (lat >= la0) & (lat < la1) & (lon >= lo0) & (lon < lo1)
            r, c = np.where(inside.any(1))[0], np.where(inside.any(0))[0]
            geo["rows"], geo["cols"] = slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)
            lat, lon, inside = (a[geo["rows"], geo["cols"]] for a in (lat, lon, inside))
            ii = np.floor((np.nan_to_num(lat) - la0) / geo["res"]).astype(np.int64)
            jj = np.floor((np.nan_to_num(lon) - lo0) / geo["res"]).astype(np.int64)
            inside &= (ii >= 0) & (ii < geo["nlat"]) & (jj >= 0) & (jj < geo["nlon"])
            geo["cell"] = np.where(inside, ii * geo["nlon"] + jj, -1)
            geo["lat"] = lat
        acm = ds["ACM"].values[geo["rows"], geo["cols"]]
        dqf = ds["DQF"].values[geo["rows"], geo["cols"]]
    os.remove(path)
    good = np.isfinite(acm) & (dqf == 0)
    valid = minimum_filter(good, size=3, mode="constant", cval=False)
    clear = minimum_filter(good & (acm == 0), size=3, mode="constant", cval=False) & valid
    cell = geo["cell"]
    m = valid & (cell >= 0)
    n = geo["nlat"] * geo["nlon"]
    nv = np.bincount(cell[m], minlength=n)
    nc = np.bincount(cell[m], weights=clear[m], minlength=n)
    with np.errstate(invalid="ignore"):
        frac = (nc / np.where(nv > 0, nv, np.nan)).reshape(geo["nlat"], geo["nlon"])
    return frac, key_time(k)


def static_features(box, res, date):
    """MODIS land cover and albedo on the frame grid (0.05 deg = native MODIS CMG)."""
    la0, la1, lo0, lo1 = box
    lat = np.arange(la0 + res / 2, la1, res)
    lon = np.arange(lo0 + res / 2, lo1, res)
    lc = xr.open_dataset("results/clouds/landcover/mcd12c1_2022_forest.nc").sel(lat=lat, lon=lon, method="nearest")
    fs = sorted(glob.glob("results/clouds/landcover/mcd43c3_albedo_*.nc"))  # file whose period holds the date
    al = xr.open_dataset(next((f for f in fs if f.split("_")[-2] <= date <= f.split("_")[-1][:10]), fs[0]))
    al = al.sel(time=np.datetime64(date), method="nearest").sel(lat=lat, lon=lon, method="nearest")
    F = {f"modis_{v}_pct": lc[v].values.astype(np.float32) for v in ("ebf", "forest", "water")}
    for v in ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b7", "snow_pct", "quality"):
        a = al[v].values.astype(np.float32)
        if v in ("quality", "snow_pct"):
            a[a == 255] = np.nan
        F[f"alb_{v}"] = a
    bad = F["alb_quality"] > 3
    for v in ("alb_bsa_b2", "alb_bsa_b6", "alb_bsa_b7", "alb_wsa_b7"):
        F[v][bad] = np.nan
    return lat, lon, F


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2022-07-02")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--box", default="-20,12,-80,-40", help="lat0,lat1,lon0,lon1")
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--utc", default="10,22", help="first,last frame hour (UTC)")
    ap.add_argument("--step", type=int, default=30, help="minutes between frames")
    ap.add_argument("--fps", type=float, default=3)
    ap.add_argument("--windows", default="results/clouds/predictor/windows_3x4_land90.parquet")
    a = ap.parse_args()
    box = tuple(map(float, a.box.split(",")))
    global T0
    T0 = time.time()

    # ---------------------------------------------------------------- model (clear12, all fixed-grid windows)
    W = pd.read_parquet(a.windows)
    W["cos_sza"] = np.cos(np.radians(W.sza))
    feats = (["sza", "cos_sza", "lst", "month", "glint", "land_min"]
             + [c for c in W if c.startswith(("modis_", "alb_", "sig_", "abi"))])
    model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100,
                                           l2_regularization=1.0, categorical_features=[feats.index("month")],
                                           random_state=0)
    model.fit(W[feats].astype(np.float32), (W.n_clear == 12).astype(int))
    print(f"model fit on {len(W):,} windows", flush=True)
    W["date"] = pd.Timestamp("1993-01-01") + pd.to_timedelta(W.day, unit="D")
    W["utc"] = np.mod(W.lst - W.lon / 15.0, 24.0)  # LST -> UTC; ignores the equation of time (< 17 min)

    # ---------------------------------------------------------------- frames
    t0 = datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc)
    h0, h1 = map(int, a.utc.split(","))
    times = [t0 + timedelta(days=d, hours=h0, minutes=m) for d in range(a.days)
             for m in range(0, (h1 - h0) * 60 + 1, a.step)]
    geo = dict(box=box, res=a.res, nlat=int(round((box[1] - box[0]) / a.res)), nlon=int(round((box[3] - box[2]) / a.res)))
    lat, lon, S = static_features(box, a.res, a.start)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    land = S["modis_water_pct"] < 10
    abi_cache = {}
    frames = []
    tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    for t in times:
        month = t.month
        if month not in abi_cache:
            ds = xr.open_dataset(f"results/clouds/abi_{t.year}/abi_clear_goes16_{t.year}-{month:02d}.nc")
            ds = ds.sel(lat=lat, lon=lon, method="nearest")
            abi_cache[month] = {f"abi{km}_{d}": (ds.sel(size=k)[d] / ds.sel(size=k).valid.where(ds.sel(size=k).valid > 0)).values
                                for k, km in ((1, 2), (3, 6)) for d in ("strict", "lenient")}
        clim = abi_cache[month]
        lst, sza = local_time_and_sza(t, LA, LO)
        hb = np.minimum((lst * 2).astype(int), 47)
        day = (sza < 80) & land
        cosz = np.cos(np.radians(sza))
        F = dict(sza=sza, cos_sza=cosz, lst=lst, month=np.full(sza.shape, month), glint=np.zeros(sza.shape),
                 land_min=np.full(sza.shape, 100.0))
        F.update({k: v for k, v in S.items() if k in feats})
        for b in ("b2", "b6", "b7"):
            F[f"sig_{b}"] = S[f"alb_bsa_{b}"] * cosz
        F["sig_b7_min"], F["sig_b6_min"] = F["sig_b7"], F["sig_b6"]
        F["alb_bsa_b7_min"], F["alb_quality_max"] = S["alb_bsa_b7"], S["alb_quality"]
        for k, v in clim.items():
            F[k] = np.take_along_axis(v, hb[..., None], axis=2)[..., 0]
        X = np.column_stack([np.asarray(F[f], np.float32)[day] for f in feats])
        P = np.full(sza.shape, np.nan, np.float32)
        if day.any():
            P[day] = model.predict_proba(X)[:, 1]
        try:
            A, tk = abi_frame(t, tmp, geo)
            A[~day] = np.nan
        except Exception as e:
            print(f"ABI {t:%Y-%m-%d %H:%M} failed: {e!r}", flush=True)
            A, tk = np.full(sza.shape, np.nan), None
        tod = t.hour + t.minute / 60
        o = W[(W.date == pd.Timestamp(t.date())) & (np.abs(W.utc - tod) <= a.step / 120)
              & W.lat.between(box[0], box[1]) & W.lon.between(box[2], box[3])]
        frames.append(dict(t=t, P=P, A=A, tk=tk, obs=o[["lat", "lon", "n_clear"]].values))
        print(f"[{time.time() - T0:.0f} s] {t:%Y-%m-%d %H:%M}: model mean {np.nanmean(P):.3f}, ABI 6 km clear {np.nanmean(A):.3f}, "
              f"{len(o)} OCO-3 windows", flush=True)

    # ---------------------------------------------------------------- animation
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), constrained_layout=True)
    ext = (box[2], box[3], box[0], box[1])
    ims = []
    for ax, title in zip(axes, ["Model: P(~7 km area fully clear)", "ABI observed: 6 km footprints clear (fraction per 0.05°)"]):
        im = ax.imshow(frames[0]["P"], origin="lower", extent=ext, vmin=0, vmax=1, cmap="cividis", interpolation="nearest")
        ax.set_facecolor("#d9d9d9")
        for name, (la0, la1, lo0, lo1) in REGIONS.items():
            if lo1 > box[2] and lo0 < box[3] and la1 > box[0] and la0 < box[1]:
                ax.plot([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0], color="w", lw=0.6, ls="--")
        ax.set(title=title, xlabel="longitude", ylabel="latitude", xlim=(box[2], box[3]), ylim=(box[0], box[1]))
        ims.append(im)
    fig.colorbar(ims[1], ax=axes, shrink=0.8, label="probability / clear fraction")
    scat = [ax.scatter([], [], s=5, linewidths=0) for ax in axes]
    sup = fig.suptitle("")
    fig.text(0.01, 0.005, "Model inputs: geometry, MODIS land cover + albedo, ABI monthly clear climatology (no same-day "
             "cloud information). Grey: water, night or SZA > 80°. Dashed: forest regions.", fontsize=8)
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="", mfc="#00e676", mec="none", label="OCO-3 window all clear"),
                            Line2D([], [], marker="o", ls="", mfc="#ff1744", mec="none", label="OCO-3 window not clear")],
                   loc="lower left", fontsize=8)

    def draw(i):
        fr = frames[i]
        ims[0].set_data(fr["P"])
        ims[1].set_data(fr["A"])
        o = fr["obs"]
        for s in scat:
            s.set_offsets(o[:, [1, 0]] if len(o) else np.empty((0, 2)))
            s.set_facecolors(np.where((o[:, 2] == 12)[:, None], [[0.0, 0.90, 0.46, 1]], [[1.0, 0.09, 0.27, 1]])
                             if len(o) else np.empty((0, 4)))
        lt = (fr["t"].hour + fr["t"].minute / 60 - 4.0) % 24  # ~LST at 60 W
        sup.set_text(f"{fr['t']:%Y-%m-%d %H:%M} UTC (~{int(lt):02d}:{int(60 * (lt % 1)):02d} LST at 60°W)   "
                     f"ABI scan {fr['tk']:%H:%M} UTC" if fr["tk"] else f"{fr['t']:%Y-%m-%d %H:%M} UTC (no ABI)")
        return ims + scat + [sup]

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    os.makedirs("plots/clouds", exist_ok=True)
    out = f"plots/clouds/anim_window_pred_{a.start}_{a.days}d.gif"
    anim.save(out, writer=PillowWriter(fps=a.fps), dpi=80)
    print("wrote", out)


if __name__ == "__main__":
    main()
