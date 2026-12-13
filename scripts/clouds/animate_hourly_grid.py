#!/usr/bin/env python
"""Animated GIF, one per week, of the hourly P(clear) maps written by geocarb_hourly_grid.py.

Each frame is one hourly ABI scan. Panels: columns A-band clear / selected for retrieval / QF=0; rows ~7 km (3x4
OCO-3 window) and ~2 km (single sounding) footprints, for one model variant (--variant: c02 = ABI + band-2 texture,
m2_c02 = + MERRA-2, abi = ABI clear-sky mask only). Dark grey: land without a prediction (SZA >= 80 or no data); light grey:
water. Each panel gives the mean P over the predicted land cells of the frame.

Weeks are runs of consecutive dates among results/clouds/geocarb_hourly/hourly_*.nc (gap > 3 days starts a new week).
Output: plots/clouds/anim_hourly_<variant>_<first date>.gif
"""
from __future__ import annotations

import argparse
import glob
import io
import os
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
# sequential single-hue blue ramp (dataviz reference palette, steps 100 -> 700), near-white at P = 0
CMAP = LinearSegmentedColormap.from_list("pclear", ["#f5f9fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                    "#2370cd", "#1757ac", "#0e3d7e"])
CMAP.set_bad("#9e9e9e")
WATER = (0.894, 0.894, 0.894, 1)  # #e4e4e4
TARGETS = [("abp", "A-band clear"), ("clear", "Selected for retrieval"), ("qf0", "QF = 0")]
ROWS = [("~7 km", {"abp": "abp12", "clear": "clear12", "qf0": "qf0_all"}),
        ("~2 km", {"abp": "abp_all_1x1", "clear": "clear_all_1x1", "qf0": "qf0_all_1x1"})]
VLABEL = {"c02": "ABI clear-sky mask + 0.5 km band-2 texture", "m2_c02": "ABI + band-2 texture + MERRA-2",
          "abi": "ABI clear-sky mask only"}


def weeks(files):
    ds = sorted((date.fromisoformat(os.path.basename(f)[7:17]), f) for f in files)
    out, cur = [], []
    for d, f in ds:
        if cur and (d - cur[-1][0]).days > 3:
            out.append(cur)
            cur = []
        cur.append((d, f))
    return out + ([cur] if cur else [])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="c02", choices=list(VLABEL))
    ap.add_argument("--in-dir", default=os.path.join(REPO, "results/clouds/geocarb_hourly"))
    ap.add_argument("--out-dir", default=os.path.join(REPO, "plots/clouds"))
    ap.add_argument("--fps", type=float, default=4)
    ap.add_argument("--dpi", type=int, default=72)
    ap.add_argument("--week", default=None, help="only the week starting on this date")
    a = ap.parse_args()
    suf = "" if a.variant == "abi" else f"_{a.variant}"
    for wk in weeks(glob.glob(os.path.join(a.in_dir, "hourly_????-??-??.nc"))):
        if a.week and str(wk[0][0]) != a.week:
            continue
        frames = []
        for d, f in wk:
            ds = xr.open_dataset(f)
            lat, lon = ds.lat.values, ds.lon.values
            ext = [lon[0] - 0.025, lon[-1] + 0.025, lat[0] - 0.025, lat[-1] + 0.025]
            land = ds.land.values
            need = [f"p_{ROWS[r][1][t]}{suf}" for r in range(2) for t, _ in TARGETS]
            if any(v not in ds for v in need):
                print(f"{d}: missing {[v for v in need if v not in ds]}, skipped")
                continue
            for ti in range(ds.sizes["time"]):
                if not bool(ds.scan_ok.values[ti]):
                    continue
                fig, axs = plt.subplots(2, 3, figsize=(12.6, 9.0), constrained_layout=True)
                for r, (rlab, names) in enumerate(ROWS):
                    for c, (t, tlab) in enumerate(TARGETS):
                        ax = axs[r, c]
                        P = ds[f"p_{names[t]}{suf}"].values[ti]
                        img = np.ma.masked_invalid(np.where(land, P, np.nan))
                        rgba = CMAP(np.clip(img, 0, 1))
                        rgba[~land] = WATER
                        ax.imshow(rgba, origin="lower", extent=ext, interpolation="nearest")
                        ax.contour(lon, lat, land.astype(float), levels=[0.5], colors="#555555", linewidths=0.4)
                        m = np.isfinite(P) & land
                        ax.text(0.02, 0.03, f"mean P {100 * np.nanmean(P[m]):.1f}%" if m.any() else "night",
                                transform=ax.transAxes, fontsize=9, color="#222222",
                                bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))
                        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
                        ax.tick_params(labelsize=8, color="#888888")
                        if r == 0:
                            ax.set_title(tlab, fontsize=12)
                        if c == 0:
                            ax.set_ylabel(f"{rlab} footprint\nlatitude", fontsize=10)
                        if r == 1:
                            ax.set_xlabel("longitude", fontsize=9)
                sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
                cb = fig.colorbar(sm, ax=axs, shrink=0.6, pad=0.01)
                cb.set_label("P(clear)", fontsize=10)
                cb.outline.set_visible(False)
                t = pd.Timestamp(ds.time.values[ti])
                fig.suptitle(f"{t:%Y-%m-%d %H:%M} UTC  ·  {VLABEL[a.variant]}  ·  dark grey: night / no data, light grey: water",
                             fontsize=12)
                buf = io.BytesIO()
                fig.savefig(buf, dpi=a.dpi, facecolor="white")
                plt.close(fig)
                buf.seek(0)
                frames.append(Image.open(buf).convert("RGB"))
            ds.close()
        if not frames:
            continue
        pal = frames[len(frames) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
        out = os.path.join(a.out_dir, f"anim_hourly_{a.variant}_{wk[0][0]}.gif")
        q[0].save(out, save_all=True, append_images=q[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
        print(f"wrote {out}: {len(frames)} frames, {os.path.getsize(out) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
