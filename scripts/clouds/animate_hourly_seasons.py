#!/usr/bin/env python
"""Animated GIF, one per OCO-3 target, of the hourly P(clear) maps of four seasonal weeks side by side.

Companion to animate_hourly_grid.py (one GIF per week, panels = targets x footprint sizes). Here each GIF is one target
(A-band clear / selected for retrieval / QF = 0) and one model variant; panels: columns = the four seasonal weeks
(DJF, MAM, JJA, SON), rows = ~2 km (single sounding) and ~7 km (3x4 OCO-3 window) footprints. The four weeks play in
step: frame k shows day d of each week at the same UTC scan hour, so the columns differ by season, not by time of day.
A missing scan (scan_ok false) or a week shorter than the longest leaves that column blank for the frame.

Week sets (--set): 2022 = GOES-16 weeks starting 2022-01-10, 04-11, 07-11, 10-10; 2026 = GOES-19 weeks starting
2026-02-09, 04-11, 07-11, 09-12 (Feb and Sep stand in for DJF and SON, the only 2026 months of those seasons with
hourly maps). Each week is its first 7 dates in results/clouds/geocarb_hourly/hourly_YYYY-MM-DD.nc from the start date.
Colours, masks and variants as in animate_hourly_grid.py.

Output: plots/clouds/anim_seasons_<target>_<variant>_<set>.gif
"""
from __future__ import annotations

import argparse
import io
import os
from datetime import date, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from PIL import Image  # noqa: E402

from animate_hourly_grid import CMAP, REPO, VLABEL, WATER  # noqa: E402

TARGETS = {"abp": "A-band clear", "clear": "Selected for retrieval", "qf0": "QF = 0"}
ROWS = [("~2 km", {"abp": "abp_all_1x1", "clear": "clear_all_1x1", "qf0": "qf0_all_1x1"}),
        ("~7 km", {"abp": "abp12", "clear": "clear12", "qf0": "qf0_all"})]
SETS = {"2022": [("DJF", "2022-01-10"), ("MAM", "2022-04-11"), ("JJA", "2022-07-11"), ("SON", "2022-10-10")],
        "2026": [("DJF", "2026-02-09"), ("MAM", "2026-04-11"), ("JJA", "2026-07-11"), ("SON", "2026-09-12")]}
SAT = {"2022": "GOES-16", "2026": "GOES-19"}


def week_files(in_dir, start, ndays=7):
    d0 = date.fromisoformat(start)
    out = []
    for k in range(ndays):
        f = os.path.join(in_dir, f"hourly_{d0 + timedelta(days=k)}.nc")
        out.append(f if os.path.exists(f) else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="abp", choices=list(TARGETS))
    ap.add_argument("--variant", default="c02", choices=list(VLABEL))
    ap.add_argument("--set", default="2022", choices=list(SETS))
    ap.add_argument("--in-dir", default=os.path.join(REPO, "results/clouds/geocarb_hourly"))
    ap.add_argument("--out-dir", default=os.path.join(REPO, "plots/clouds"))
    ap.add_argument("--fps", type=float, default=4)
    ap.add_argument("--dpi", type=int, default=72)
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (testing)")
    a = ap.parse_args()
    suf = "" if a.variant == "abi" else f"_{a.variant}"
    seasons = SETS[a.set]
    weeks = [week_files(a.in_dir, s) for _, s in seasons]
    for (sn, s), w in zip(seasons, weeks):
        print(f"{sn} {s}: {sum(f is not None for f in w)} of {len(w)} days", flush=True)
    names = [f"p_{ROWS[r][1][a.target]}{suf}" for r in range(2)]

    # grid and land mask from the first available file (all files share the 0.05 deg GeoCarb-box grid)
    with xr.open_dataset(next(f for w in weeks for f in w if f)) as g:
        lat, lon, land = g.lat.values, g.lon.values, g.land.values.astype(bool)
    ext = [lon[0] - 0.025, lon[-1] + 0.025, lat[0] - 0.025, lat[-1] + 0.025]

    frames = []
    for day in range(7):
        dss = [xr.open_dataset(w[day]) if w[day] else None for w in weeks]
        hours = sorted({pd.Timestamp(t).hour for ds in dss if ds is not None for t in ds.time.values})
        for hr in hours:
            fig, axs = plt.subplots(2, 4, figsize=(16.0, 8.6), constrained_layout=True)
            for c, ((sn, _), ds) in enumerate(zip(seasons, dss)):
                ti = None
                if ds is not None:
                    hh = pd.DatetimeIndex(ds.time.values).hour
                    hit = np.where((hh == hr) & ds.scan_ok.values.astype(bool))[0]
                    ti = int(hit[0]) if len(hit) else None
                for r, (rlab, _) in enumerate(ROWS):
                    ax = axs[r, c]
                    if ti is not None:
                        P = ds[names[r]].isel(time=ti).values
                        rgba = CMAP(np.clip(np.ma.masked_invalid(np.where(land, P, np.nan)), 0, 1))
                        m = np.isfinite(P) & land
                        txt = f"mean P {100 * np.nanmean(P[m]):.1f}%" if m.any() else "night"
                    else:
                        rgba = np.ones(land.shape + (4,))
                        txt = "no scan"
                    rgba[~land] = WATER
                    ax.imshow(rgba, origin="lower", extent=ext, interpolation="nearest")
                    ax.contour(lon, lat, land.astype(float), levels=[0.5], colors="#555555", linewidths=0.4)
                    ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=9, color="#222222",
                            bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))
                    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
                    ax.tick_params(labelsize=8, color="#888888")
                    if r == 0:
                        dstr = f"{pd.Timestamp(ds.time.values[0]):%Y-%m-%d}" if ds is not None else "no data"
                        ax.set_title(f"{sn}  ({dstr})", fontsize=12)
                    if c == 0:
                        ax.set_ylabel(f"{rlab} footprint\nlatitude", fontsize=10)
                    else:
                        ax.tick_params(labelleft=False)
                    if r == 1:
                        ax.set_xlabel("longitude", fontsize=9)
                    else:
                        ax.tick_params(labelbottom=False)
            sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
            cb = fig.colorbar(sm, ax=axs, shrink=0.6, pad=0.01)
            cb.set_label("P(clear)", fontsize=10)
            cb.outline.set_visible(False)
            fig.suptitle(f"{TARGETS[a.target]}  ·  day {day + 1} of week, {hr:02d}:05 UTC  ·  {SAT[a.set]}, "
                         f"{VLABEL[a.variant]}\ndark grey: night / no data, light grey: water", fontsize=12)
            buf = io.BytesIO()
            fig.savefig(buf, dpi=a.dpi, facecolor="white")
            plt.close(fig)
            buf.seek(0)
            frames.append(Image.open(buf).convert("RGB"))
            if a.max_frames and len(frames) >= a.max_frames:
                break
        for ds in dss:
            if ds is not None:
                ds.close()
        if a.max_frames and len(frames) >= a.max_frames:
            break
    pal = frames[len(frames) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    tag = "_test" if a.max_frames else ""
    out = os.path.join(a.out_dir, f"anim_seasons_{a.target}_{a.variant}_{a.set}{tag}.gif")
    q[0].save(out, save_all=True, append_images=q[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    if a.max_frames:
        frames[-1].save(out.replace(".gif", "_frame.png"))
    print(f"wrote {out}: {len(frames)} frames, {os.path.getsize(out) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
