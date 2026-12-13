#!/usr/bin/env python
"""Animate the instantaneous-ABI window predictor (the time-dependent screening model) for a few days.

The model (prototype_window_predictor.py --features inst) is refit on all coincident OCO-3/ABI windows
(results/clouds/predictor/windows_inst, Dec 2021-Dec 2024) for --target (default abp12: all 12 soundings of a ~7 km
OCO-3 window A-band clear, i.e. cloud-only). For every frame the ABI-L2-ACMF full-disk scan nearest the frame time is
read, the same instantaneous features as in oco3_abi_matchups.py are computed around every 0.05 deg grid cell (box
clear fractions from 3 to 21 pixels, all-clear 3x3 / 5x5, distance to the nearest cloudy pixel, DQF-good fraction,
centre ACM), and the model is applied together with MODIS land cover / albedo and geometry.

Panels: left, model probability that a ~7 km area is clear; right, the ABI 6 km strict clear mask (fraction of 6 km
footprints per cell) from the same scan. Dots: OCO-3 windows observed earlier the same day (green clear, red not under
the target), full colour in the frame they were observed and fading afterwards, on both panels.

Output: plots/clouds/anim_inst_<target>_<start>_<ndays>d.gif (one shared colour palette for all frames).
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
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import distance_transform_edt, minimum_filter, uniform_filter  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")
sys.path.insert(0, os.path.dirname(__file__))
from abi_clear_footprints import BUCKET, _get, fixed_grid_latlon, key_time, local_time_and_sza  # noqa: E402
from animate_window_predictions import static_features  # noqa: E402
from oco3_abi_matchups import SAT, list_hour, latlon_to_scan  # noqa: E402
from plot_tropical_forests_americas import REGIONS  # noqa: E402

TAI93 = pd.Timestamp("1993-01-01", tz="UTC")
MARGIN = 12  # ABI pixels around the box, so 21-pixel boxes at the edge are complete


def read_scan(t, tmp, geo):
    """ACM / DQF of the box (plus margin) from the full-disk scan whose midpoint is nearest t."""
    keys = list_hour(t) + list_hour(t - timedelta(hours=1))
    k = min(keys, key=lambda k: abs((key_time(k) + timedelta(minutes=5) - t).total_seconds()))
    path = os.path.join(tmp, f"acm_{os.getpid()}.nc")
    with open(path, "wb") as f:
        f.write(_get(f"{BUCKET.format(sat=SAT)}/{k}"))
    with xr.open_dataset(path) as ds:
        if "rows" not in geo:
            p = ds.goes_imager_projection.attrs
            lat, lon = fixed_grid_latlon(ds.x.values, ds.y.values, p["longitude_of_projection_origin"],
                                         p["perspective_point_height"], p["semi_major_axis"], p["semi_minor_axis"])
            la0, la1, lo0, lo1 = geo["box"]
            inside = np.isfinite(lat) & (lat >= la0) & (lat < la1) & (lon >= lo0) & (lon < lo1)
            r, c = np.where(inside.any(1))[0], np.where(inside.any(0))[0]
            r0, r1 = max(r[0] - MARGIN, 0), min(r[-1] + 1 + MARGIN, lat.shape[0])
            c0, c1 = max(c[0] - MARGIN, 0), min(c[-1] + 1 + MARGIN, lat.shape[1])
            geo["rows"], geo["cols"] = slice(r0, r1), slice(c0, c1)
            lat, lon, inside = lat[r0:r1, c0:c1], lon[r0:r1, c0:c1], inside[r0:r1, c0:c1]
            ii = np.floor((np.nan_to_num(lat) - la0) / geo["res"]).astype(np.int64)
            jj = np.floor((np.nan_to_num(lon) - lo0) / geo["res"]).astype(np.int64)
            inside &= (ii >= 0) & (ii < geo["nlat"]) & (jj >= 0) & (jj < geo["nlon"])
            geo["pix_cell"] = np.where(inside, ii * geo["nlon"] + jj, -1)
            # ABI pixel of every grid-cell centre (for the model features)
            x, y = latlon_to_scan(geo["LA"].ravel().astype(float), geo["LO"].ravel().astype(float), p)
            xs, ys = ds.x.values, ds.y.values
            col = np.rint((x - xs[0]) / (xs[1] - xs[0])) - c0
            row = np.rint((y - ys[0]) / (ys[1] - ys[0])) - r0
            ok = np.isfinite(col) & np.isfinite(row) & (row >= 0) & (row < r1 - r0) & (col >= 0) & (col < c1 - c0)
            geo["cell_rc"] = (np.where(ok, row, 0).astype(int), np.where(ok, col, 0).astype(int), ok)
        acm = ds["ACM"].values[geo["rows"], geo["cols"]]
        dqf = ds["DQF"].values[geo["rows"], geo["cols"]]
    os.remove(path)
    return acm, dqf, key_time(k)


def cloud_distance_slow(cloudy):
    """Reference: Euclidean distance (pixels) to the nearest cloudy pixel within the 21 x 21 box, else 15, exactly as
    oco3_abi_matchups.scan_features (441 shifted copies)."""
    pad = np.pad(cloudy, 10, constant_values=False)
    D = np.full(cloudy.shape, 15.0, np.float32)
    H, Wd = cloudy.shape
    for dy in range(-10, 11):
        for dx in range(-10, 11):
            sh = pad[10 + dy:10 + dy + H, 10 + dx:10 + dx + Wd]
            np.minimum(D, np.where(sh, np.float32(np.hypot(dy, dx)), np.float32(15.0)), out=D)
    return D


def cloud_distance(cloudy):
    """Same result as cloud_distance_slow, fast: the global Euclidean distance transform gives the answer wherever the
    nearest cloudy pixel lies inside the 21 x 21 box; only pixels whose nearest cloud is outside the box but closer than
    the box corners (10 < d <= 10*sqrt(2)) need the box search, and only over the corner offsets (d > 10)."""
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
        H, Wd = cloudy.shape
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                dd = np.hypot(dy, dx)
                if dd <= 10:
                    continue  # no cloud within 10 px of these pixels (d > 10)
                y, x = r + dy, c + dx
                ok = (y >= 0) & (y < H) & (x >= 0) & (x < Wd)
                hit = np.zeros(len(r), bool)
                hit[ok] = cloudy[y[ok], x[ok]]
                best = np.where(hit, np.minimum(best, dd), best)
        D[r, c] = best
    return D


def inst_features(acm, dqf, geo):
    """The oco3_abi_matchups.py features around every grid cell, plus the 6 km strict clear fraction per cell."""
    good = np.isfinite(acm) & (dqf == 0)
    clear, lclear, cloudy = good & (acm == 0), good & (acm <= 1), good & (acm >= 2)
    r, c, ok = geo["cell_rc"]
    F = {}

    def at(a):
        v = a[r, c].astype(np.float32)
        v[~ok] = np.nan
        return v.reshape(geo["nlat"], geo["nlon"])

    g = {b: uniform_filter(good.astype(np.float32), b, mode="constant") for b in (3, 5, 7, 11, 21)}
    for b in (3, 5, 7, 11, 21):
        F[f"inst_clear_b{b}"] = at(uniform_filter(clear.astype(np.float32), b, mode="constant") / np.where(g[b] > 0, g[b], np.nan))
    for b in (3, 7, 21):
        F[f"inst_lclear_b{b}"] = at(uniform_filter(lclear.astype(np.float32), b, mode="constant") / np.where(g[b] > 0, g[b], np.nan))
    for b, k in ((3, "inst_all3"), (5, "inst_all5")):
        F[k] = at(minimum_filter(clear, b, mode="constant", cval=False))
    F["inst_good_b7"] = at(g[7])
    F_d = cloud_distance(cloudy)
    F["inst_dcloud"] = at(F_d)
    F["inst_acm_c"] = at(np.where(np.isfinite(acm), acm, np.nan))
    # right panel: 6 km strict footprints (3x3 pixels all good and clear), fraction per cell
    valid = minimum_filter(good, 3, mode="constant", cval=False)
    c6 = minimum_filter(clear, 3, mode="constant", cval=False) & valid
    pc = geo["pix_cell"]
    m = valid & (pc >= 0)
    n = geo["nlat"] * geo["nlon"]
    nv = np.bincount(pc[m], minlength=n)
    nc = np.bincount(pc[m], weights=c6[m], minlength=n)
    A = (nc / np.where(nv > 0, nv, np.nan)).reshape(geo["nlat"], geo["nlon"])
    return F, A


G = {}  # shared with forked workers


def _init_worker():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)  # one thread per worker process (frames are the parallel unit)


def frame(t):
    """Model probability and ABI 6 km clear fraction on the grid for the scan nearest t."""
    geo, S, land, feats, model = G["geo"], G["S"], G["land"], G["feats"], G["model"]
    lst, sza = local_time_and_sza(t, geo["LA"], geo["LO"])
    day = (sza < 80) & land
    try:
        acm, dqf, tk = read_scan(t, G["tmp"], geo)
        I, A = inst_features(acm, dqf, geo)
    except Exception as e:
        print(f"ABI {t:%Y-%m-%d %H:%M} failed: {e!r}", flush=True)
        return dict(t=t, P=None, A=None, tk=None)
    cosz = np.cos(np.radians(sza))
    F = dict(sza=sza, cos_sza=cosz, lst=lst, month=np.full(sza.shape, t.month), glint=np.zeros(sza.shape),
             land_min=np.full(sza.shape, 100.0), **{k: v for k, v in S.items() if k in feats}, **I)
    for b in ("b2", "b6", "b7"):
        F[f"sig_{b}"] = S[f"alb_bsa_{b}"] * cosz
    F["sig_b7_min"], F["sig_b6_min"] = F["sig_b7"], F["sig_b6"]
    F["alb_bsa_b7_min"], F["alb_quality_max"] = S["alb_bsa_b7"], S["alb_quality"]
    day &= np.isfinite(I["inst_clear_b3"])
    P = np.full(sza.shape, np.nan, np.float32)
    if day.any():
        P[day] = model.predict_proba(np.column_stack([np.asarray(F[f], np.float32)[day] for f in feats]))[:, 1]
    A[~day] = np.nan
    print(f"[{time.time() - G['T0']:.0f} s] {t:%Y-%m-%d %H:%M}: model mean {np.nanmean(P):.3f}, "
          f"ABI 6 km clear {np.nanmean(A):.3f}", flush=True)
    return dict(t=t, P=P, A=A, tk=tk)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2022-07-02")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--box", default="-20,12,-80,-40", help="lat0,lat1,lon0,lon1")
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--utc", default="10,22", help="first,last frame hour (UTC)")
    ap.add_argument("--step", type=int, default=30, help="minutes between frames")
    ap.add_argument("--fade-h", type=float, default=3.0, help="hours over which past OCO-3 windows fade")
    ap.add_argument("--fps", type=float, default=3)
    ap.add_argument("--target", default="abp12", choices=["abp12", "abp10", "clear12", "clear10"])
    ap.add_argument("--inst-dir", default="results/clouds/predictor/windows_inst")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="frames computed in parallel")
    a = ap.parse_args()
    box = tuple(map(float, a.box.split(",")))
    T0 = time.time()

    # ---------------------------------------------------------------- model
    W = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.inst_dir, "windows_3x4_????-??.parquet")))],
                  ignore_index=True)
    W = W[W.inst_all3.notna()].reset_index(drop=True)
    W["cos_sza"] = np.cos(np.radians(W.sza))
    ncol = "n_abp_clear" if a.target.startswith("abp") else "n_clear"
    W["y"] = (W[ncol] >= int(a.target[-2:])).astype(int)
    feats = (["sza", "cos_sza", "lst", "month", "glint", "land_min"]
             + [c for c in W if c.startswith(("modis_", "alb_", "sig_", "inst_")) and c != "inst_dt_min"])
    saved = os.path.join("results/clouds/models", f"window_inst_{a.target}.joblib")
    if os.path.exists(saved):  # the final model of fit_window_model.py
        import joblib
        d = joblib.load(saved)
        model, feats = d["model"], d["features"]
        print(f"loaded {saved} ({d['meta']['n_windows']:,} windows, fitted {d['meta']['fitted']})", flush=True)
    else:
        model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100,
                                               l2_regularization=1.0, categorical_features=[feats.index("month")],
                                               random_state=0)
        model.fit(W[feats].astype(np.float32), W.y)
        print(f"model ({a.target}) fit on {len(W):,} windows ({time.time() - T0:.0f} s)", flush=True)
    W["utc"] = TAI93 + pd.to_timedelta(W.tai93 - 10.0, unit="s")
    t0 = datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc)
    O = W[(W.utc >= pd.Timestamp(t0)) & (W.utc < pd.Timestamp(t0 + timedelta(days=a.days)))
          & W.lat.between(box[0], box[1]) & W.lon.between(box[2], box[3])][["lat", "lon", "utc", "y"]]

    # ---------------------------------------------------------------- frames
    h0, h1 = map(int, a.utc.split(","))
    times = [t0 + timedelta(days=d, hours=h0, minutes=m) for d in range(a.days)
             for m in range(0, (h1 - h0) * 60 + 1, a.step)]
    geo = dict(box=box, res=a.res, nlat=int(round((box[1] - box[0]) / a.res)),
               nlon=int(round((box[3] - box[2]) / a.res)))
    lat, lon, S = static_features(box, a.res, a.start)
    geo["LA"], geo["LO"] = np.meshgrid(lat, lon, indexing="ij")
    land = S["modis_water_pct"] < 10
    tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    read_scan(times[0], tmp, geo)  # sets up the ABI geometry once, before the workers fork
    G.update(geo=geo, tmp=tmp, S=S, land=land, feats=feats, model=model, T0=T0)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers, initializer=_init_worker) as pool:
        frames = list(pool.imap(frame, times))

    # ---------------------------------------------------------------- render frames
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), constrained_layout=True)
    ext = (box[2], box[3], box[0], box[1])
    blank = np.full((geo["nlat"], geo["nlon"]), np.nan)
    desc = ("all 12" if a.target.endswith("12") else "≥10 of 12") + (" soundings A-band clear" if a.target.startswith(
        "abp") else " soundings A-band clear and selected")
    ims = []
    for ax, title in zip(axes, [f"Model (instantaneous ABI): P(~7 km area clear)",
                                "ABI observed: 6 km footprints clear (fraction per 0.05°)"]):
        im = ax.imshow(blank, origin="lower", extent=ext, vmin=0, vmax=1, cmap="cividis", interpolation="nearest")
        ax.set_facecolor("#d9d9d9")
        for name, (la0, la1, lo0, lo1) in REGIONS.items():
            ax.plot([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0], color="w", lw=0.6, ls="--")
        ax.set(title=title, xlabel="longitude", ylabel="latitude", xlim=(box[2], box[3]), ylim=(box[0], box[1]))
        ims.append(im)
    fig.colorbar(ims[1], ax=axes, shrink=0.8, label="probability / clear fraction")
    scat = [ax.scatter([], [], s=5, linewidths=0) for ax in axes]
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="", mfc="#00c853", mec="none", label="OCO-3 window clear"),
                            Line2D([], [], marker="o", ls="", mfc="#ff1744", mec="none", label="OCO-3 window not clear")],
                   loc="lower left", fontsize=8)
    sup = fig.suptitle("")
    fig.text(0.01, 0.005, f"Target: OCO-3 ~7 km window (3x4 soundings) {desc}. Model trained on coincident OCO-3/ABI "
             f"windows Dec 2021-Dec 2024; OCO-3 dots fade over {a.fade_h:g} h. Grey: water, night or SZA > 80°.",
             fontsize=8)
    rgba = {1: np.array([0.0, 0.784, 0.325]), 0: np.array([1.0, 0.09, 0.27])}
    imgs = []
    for fr in frames:
        ims[0].set_data(fr["P"] if fr["P"] is not None else blank)
        ims[1].set_data(fr["A"] if fr["A"] is not None else blank)
        t = pd.Timestamp(fr["t"])
        o = O[(O.utc.dt.date == t.date()) & (O.utc <= t + pd.Timedelta(minutes=a.step / 2))]
        age = (t - o.utc).dt.total_seconds().clip(lower=0).values / 3600
        alpha = np.clip(1 - age / a.fade_h, 0.15, 1.0)
        col = np.array([rgba[v] for v in o.y.values]).reshape(-1, 3)
        # fade towards the background grey instead of using transparency (keeps the GIF palette small)
        col = col * alpha[:, None] + 0.85 * (1 - alpha[:, None])
        for s in scat:
            s.set_offsets(o[["lon", "lat"]].values if len(o) else np.empty((0, 2)))
            s.set_facecolors(np.c_[col, np.ones(len(o))] if len(o) else np.empty((0, 4)))
        lt = (t.hour + t.minute / 60 - 4.0) % 24
        sup.set_text(f"{t:%Y-%m-%d %H:%M} UTC (~{int(lt):02d}:{int(60 * (lt % 1)):02d} LST at 60°W)   "
                     + (f"ABI scan {fr['tk']:%H:%M} UTC" if fr["tk"] else "no ABI scan"))
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    # one palette for all frames, built from a strip of every frame
    strip = Image.new("RGB", (imgs[0].width, imgs[0].height * min(len(imgs), 8)))
    for i, k in enumerate(np.linspace(0, len(imgs) - 1, min(len(imgs), 8)).astype(int)):
        strip.paste(imgs[k], (0, i * imgs[0].height))
    # make sure the OCO-3 marker colours (and their faded shades) are in the palette: a block of swatches
    sw = np.concatenate([np.tile((c * al + 0.85 * (1 - al))[None, None, :], (40, 200, 1))
                         for c in rgba.values() for al in np.linspace(0.15, 1, 6)], axis=0)
    swatch = Image.fromarray((255 * sw).astype(np.uint8))
    big = Image.new("RGB", (strip.width, strip.height + swatch.height * 6))
    big.paste(strip, (0, 0))
    for k in range(6):  # repeat so median-cut gives these colours their own palette entries
        big.paste(swatch, (k * 200 % strip.width, strip.height + k * swatch.height))
    pal = big.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    os.makedirs("plots/clouds", exist_ok=True)
    out = f"plots/clouds/anim_inst_{a.target}_{a.start}_{a.days}d.gif"
    q[0].save(out, save_all=True, append_images=q[1:], duration=int(1000 / a.fps), loop=0, optimize=False)
    print("wrote", out, f"({time.time() - T0:.0f} s)")


if __name__ == "__main__":
    main()
