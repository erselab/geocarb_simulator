#!/usr/bin/env python
"""Summarise the random-error precision files (geocarb_precision.py) by footprint size, integration time, region,
season and local hour.

Per look = one GeoCarb observation of a place at that hour (scan-agnostic; the hourly maps assume every land cell can
be observed every hour, so daily numbers are an upper bound for any real scan schedule).
  single-sounding sigma      usable-weighted median, forest (EBF >= 70) vs other land
  usable soundings           expected QF=0 soundings per look (P x footprints per cell)
  1 deg sigma per look       (sum of usable / sigma^2 over a 1 x 1 deg box)^-1/2 for one hourly look; boxes with
                             < 1 usable sounding are counted as no data
  1 deg sigma per day        same, summing the information of all hourly looks of the day
Errors are random only and assumed independent between soundings (no systematic or correlated part).

Outputs results/clouds/geocarb_precision/summary_{single,regional}.csv and
plots/clouds/geocarb_precision_{single,diurnal,maps}.png
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from plot_tropical_forests_americas import REGIONS  # noqa: E402

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON",
          10: "SON", 11: "SON"}
SIZE_LABEL = {"3x4": "~7 km (47 km$^2$)", "2x2": "~4 km (16 km$^2$)", "1x2": "~3 km (8 km$^2$)",
              "1x1": "~2 km (4 km$^2$)"}
UNIT = {"xco2": "ppm", "xch4": "ppb"}
COL = {"3x4": "#08306b", "2x2": "#2171b5", "1x2": "#6baed6", "1x1": "#c6dbef"}


def wmedian(h, b):
    c = np.cumsum(h, -1)
    tot = c[..., -1:]
    idx = np.argmax(c >= 0.5 * np.where(tot > 0, tot, np.inf), -1)
    return np.where(tot[..., 0] > 0, b[idx], np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default=os.path.join(REPO, "results/clouds/geocarb_precision"))
    ap.add_argument("--plot-dir", default=os.path.join(REPO, "plots/clouds"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    fs = sorted(glob.glob(os.path.join(a.in_dir, "precision_20??-??-??.nc")))
    print(f"{len(fs)} days")
    d0 = xr.open_dataset(fs[0])
    sizes, tints = list(d0["size"].values), list(d0.tint.values)
    lat, lon = d0.lat.values, d0.lon.values
    # 1 deg boxes: 4 x 4 cells of 0.25 deg
    ny, nx = len(lat) // 4, len(lon) // 4
    blat = lat[:ny * 4].reshape(ny, 4).mean(1)
    blon = lon[:nx * 4].reshape(nx, 4).mean(1)
    BLA, BLO = np.meshgrid(blat, blon, indexing="ij")

    def to1(x):
        return x[..., :ny * 4, :nx * 4].reshape(*x.shape[:-2], ny, 4, nx, 4).sum((-3, -1))

    regions = {"All land": (-35, 20, -85, -30)}
    regions.update(REGIONS)
    rmask = {r: (BLA >= la0) & (BLA <= la1) & (BLO >= lo0) & (BLO <= lo1) for r, (la0, la1, lo0, lo1) in regions.items()}
    hist = {g: 0 for g in UNIT}
    hist_s = {}
    rows = []
    daymaps = []
    for f in fs:
        ds = xr.open_dataset(f).load()
        season = SEASON[pd.Timestamp(ds.attrs["date"]).month]
        for g in UNIT:
            h = ds[f"hist_{g}"].values  # size, tint, zone, hour, bin
            hist[g] = hist[g] + h
            hist_s[(season, g)] = hist_s.get((season, g), 0) + h
        n1 = to1(ds.n_use.values)  # size, time, y, x
        info1 = {g: to1(ds[f"info_{g}"].values) for g in UNIT}  # size, tint, time, y, x
        times = pd.to_datetime(ds.time.values)
        ok = ds.scan_ok.values
        # per-look 1 deg sigma over all 08-16 LST looks; a look with no usable sounding counts as infinite, so sizes
        # are compared on the same looks (NaN where more than half the looks have no data)
        lst_k = np.stack([(t.hour + t.minute / 60 + BLO / 15) % 24 for t in times])  # time, y, x
        day_k = ok[:, None, None] & (lst_k >= 8) & (lst_k <= 16)
        look = {}
        for g in UNIT:
            v = np.where(n1[:, None] >= 1, info1[g], 0.0)  # size, tint, time, y, x
            with np.errstate(divide="ignore"):
                sg = np.where(v > 0, v, 0.0) ** -0.5
            sg = np.where(day_k[None, None], sg, np.nan)
            with __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(sg, 2)
            look[g] = np.where(np.isfinite(med), med, np.nan)
        daymaps.append(dict(season=season, **look))
        for k, t in enumerate(times):
            if not ok[k]:
                continue
            lst = (t.hour + t.minute / 60 + BLO / 15) % 24
            for r, m in rmask.items():
                lh = np.round(np.median(lst[m])).astype(int) % 24
                for si, s in enumerate(sizes):
                    nn = n1[si, k][m]
                    for ti, tt in enumerate(tints):
                        rec = dict(date=ds.attrs["date"], season=season, region=r, utc=t.hour, lst=lh, size=s,
                                   tint=tt, n_use=float(nn.sum()), frac_boxes=float((nn >= 1).mean()))
                        for g in UNIT:
                            ii = info1[g][si, ti, k][m]
                            sig = np.where(nn >= 1, ii, np.nan) ** -0.5
                            rec[f"sig1_{g}"] = float(np.nanmedian(sig)) if np.isfinite(sig).any() else np.nan
                        rows.append(rec)
        print(f"  {ds.attrs['date']}", flush=True)
    R = pd.DataFrame(rows)
    os.makedirs(a.in_dir, exist_ok=True)
    R.to_csv(os.path.join(a.in_dir, f"summary_regional{a.tag}.csv"), index=False)

    # single-sounding sigma table
    srows = []
    for g in UNIT:
        b = d0[f"bin_{g}"].values
        med = wmedian(hist[g].sum(3), b)  # size, tint, zone
        for key in [("all",)] + [(s,) for s in ("DJF", "MAM", "JJA", "SON") if (s, g) in hist_s]:
            H = hist[g] if key[0] == "all" else hist_s[(key[0], g)]
            med = wmedian(H.sum(3), b)
            for si, s in enumerate(sizes):
                for ti, tt in enumerate(tints):
                    srows.append(dict(gas=g, season=key[0], size=s, tint=tt, forest=med[si, ti, 0], other=med[si, ti, 1]))
    S = pd.DataFrame(srows)
    S.to_csv(os.path.join(a.in_dir, f"summary_single{a.tag}.csv"), index=False)
    print(S[S.season == "all"].to_string(index=False))

    # fig 1: single-sounding sigma vs integration time
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, g in zip(axs, UNIT):
        s_ = S[(S.gas == g) & (S.season == "all")]
        for s in sizes:
            q = s_[s_["size"] == s]
            ax.plot(q.tint, q.forest, "-o", color=COL[s], lw=2, ms=8, label=f"{SIZE_LABEL[s]} forest")
            ax.plot(q.tint, q.other, "--s", color=COL[s], lw=2, ms=8, label=f"{SIZE_LABEL[s]} other land")
        ax.set_xscale("log", base=2)
        ax.set_xticks(tints, [f"{t:g}" for t in tints])
        ax.set_xlabel("integration time (s)")
        ax.set_ylabel(f"median single-sounding random error ({UNIT[g]})")
        ax.set_title(g.upper().replace("X", "X"))
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, ncol=1)
    fig.suptitle("Random error of usable (QF=0) soundings, 87 days, SNR ∝ √(area · time)")
    fig.savefig(os.path.join(a.plot_dir, f"geocarb_precision_single{a.tag}.png"), dpi=150)

    # fig 2: diurnal, 1 deg per-look sigma and usable soundings, 10 s
    t10 = 10.0 if 10.0 in tints else tints[0]
    regs = ["All land", "Western Amazon", "Eastern Amazon", "Atlantic Forest"]
    fig, axs = plt.subplots(3, len(regs), figsize=(4 * len(regs), 9), constrained_layout=True, sharex=True)
    for j, r in enumerate(regs):
        q = R[(R.region == r) & (R.tint == t10)]
        for s in sizes:
            z = q[q["size"] == s].groupby("lst")[["n_use", "sig1_xco2", "sig1_xch4", "frac_boxes"]].median()
            axs[0, j].plot(z.index, z.frac_boxes * 100, "-o", color=COL[s], lw=2, ms=5, label=SIZE_LABEL[s])
            axs[1, j].plot(z.index, z.sig1_xco2, "-o", color=COL[s], lw=2, ms=5)
            axs[2, j].plot(z.index, z.sig1_xch4, "-o", color=COL[s], lw=2, ms=5)
        axs[0, j].set_title(r)
        axs[2, j].set_xlabel("local solar hour")
    axs[0, 0].set_ylabel("1° boxes with ≥ 1 usable sounding (%)")
    axs[1, 0].set_ylabel("XCO2 random error, 1° per look (ppm)")
    axs[2, 0].set_ylabel("XCH4 random error, 1° per look (ppb)")
    axs[0, 0].legend(fontsize=8)
    for ax in axs.flat:
        ax.grid(alpha=0.3)
    fig.suptitle(f"Median over days, {t10:g} s integration")
    fig.savefig(os.path.join(a.plot_dir, f"geocarb_precision_diurnal{a.tag}.png"), dpi=150)

    # fig 3: maps of the per-look 1 deg XCO2 random error, 10 s, median over looks and days per season
    ti = tints.index(t10)
    seasons = [s for s in ("DJF", "MAM", "JJA", "SON") if any(d["season"] == s for d in daymaps)]
    fig, axs = plt.subplots(len(seasons), len(sizes), figsize=(3.2 * len(sizes), 3.2 * len(seasons)),
                            constrained_layout=True)
    axs = np.atleast_2d(axs)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e4e4e4")
    for i, se in enumerate(seasons):
        D = [d for d in daymaps if d["season"] == se]
        for si, s in enumerate(sizes):
            sig = np.stack([d["xco2"][si, ti] for d in D])
            with __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(sig, 0)
            im = axs[i, si].pcolormesh(blon, blat, med, cmap=cmap, shading="nearest",
                                       norm=matplotlib.colors.LogNorm(0.03, 3))
            axs[i, si].set_aspect("equal")
            axs[i, si].set_title(f"{se} {SIZE_LABEL[s]}", fontsize=9)
            axs[i, si].tick_params(labelsize=7)
    fig.colorbar(im, ax=axs, shrink=0.6, label="XCO2, 1° mean, one look (ppm)")
    fig.suptitle(f"Median 1° XCO2 random error of one look, 08-16 LST, {t10:g} s (looks without usable soundings "
                 "count as missing; grey: water or > half the looks empty)")
    fig.savefig(os.path.join(a.plot_dir, f"geocarb_precision_maps{a.tag}.png"), dpi=130)
    print("done")


if __name__ == "__main__":
    main()
