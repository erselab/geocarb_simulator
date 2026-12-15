#!/usr/bin/env python
"""How the clear area grows as the P(clear) threshold is lowered: outward from clear areas, or as new scattered patches?

Input: the hourly maps of geocarb_hourly_grid.py (results/clouds/geocarb_hourly/hourly_<date>.nc). For every scan and
model, the clear set S(t) = {land cells with P >= t} is computed for t = 0.9, 0.8, ..., 0.1. Lowering the threshold from
t_hi to the next t_lo adds the cells N = S(t_lo) minus S(t_hi). For those cells:
  adj      share of N touching S(t_hi) (8-neighbour, i.e. within one 0.05 deg cell, ~5.5 km)
  adj_null the same share if |N| cells were placed at random among the land cells not yet in S(t_hi)
           (exact expectation: |dilate(S(t_hi)) & candidates| / |candidates|)
  nucleate share of N in connected components of S(t_lo) that contain no cell of S(t_hi) (new patches)
  dist     mean distance (cells) of N to the nearest cell of S(t_hi)
and for each S(t): number of components, share of the clear area in components of <= 4 cells (isolated specks, below
~10 km), and the area-weighted mean component size (cells). Everything is split into humid tropics (Western / Eastern
Amazon, Guiana Shield, Chocó boxes of plot_tropical_forests_americas.REGIONS) and other land, using the zone of each cell
(components are found on the whole map).

Caveat: P is built from box statistics up to 21 ABI pixels (~40 km) and texture up to ~15 km, so P maps are spatially
smooth by construction; part of the outward growth is a property of the model inputs, not only of the cloud field.

Output: results/clouds/threshold_sweep_patterns.csv, plots/clouds/threshold_sweep_patterns.png and an example map
plots/clouds/threshold_sweep_example.png.
"""
from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from plot_tropical_forests_americas import REGIONS  # noqa: E402

HUMID = ["Western Amazon", "Eastern Amazon", "Guiana Shield", "Chocó / Pacific Colombia"]
THR = np.round(np.arange(0.9, 0.05, -0.1), 2)
BASE = {"qf0_all": ("QF = 0", "~7 km"), "clear12": ("selected", "~7 km"), "abp12": ("A-band clear", "~7 km"),
        "qf0_all_1x1": ("QF = 0", "~2 km"), "clear_all_1x1": ("selected", "~2 km"), "abp_all_1x1": ("A-band clear", "~2 km")}
MODELS = {f"{k}_c02": v for k, v in BASE.items()}  # replaced by --suffix
EIGHT = np.ones((3, 3), bool)
SPECK = 4


def zone_mask(lat, lon):
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    z = np.zeros(LA.shape, bool)
    for n in HUMID:
        la0, la1, lo0, lo1 = REGIONS[n]
        z |= (LA >= la0) & (LA < la1) & (LO >= lo0) & (LO < lo1)
    return z


def day_stats(f):
    rows = []
    with xr.open_dataset(f) as ds:
        land = ds.land.values
        humid = zone_mask(ds.lat.values, ds.lon.values)
        zones = {"humid tropics": humid & land, "other land": ~humid & land}
        for ti in range(ds.sizes["time"]):
            if not bool(ds.scan_ok.values[ti]):
                continue
            for mname in MODELS:
                v = f"p_{mname}"
                if v not in ds:
                    continue
                P = ds[v].values[ti]
                valid = land & np.isfinite(P)
                if valid.sum() < 1000:
                    continue
                Pz = np.where(valid, P, -1.0)
                prev = None
                for t in THR:
                    S = Pz >= t
                    lab, nlab = ndi.label(S, structure=EIGHT)
                    size = np.bincount(lab.ravel())
                    size[0] = 0
                    csize = size[lab]  # component size of every clear cell
                    out = {}
                    if prev is not None:
                        N = S & ~prev
                        cand = valid & ~prev
                        near = ndi.binary_dilation(prev, structure=EIGHT)
                        has_old = np.bincount(lab.ravel(), weights=prev.ravel(), minlength=nlab + 1) > 0
                        newcomp = ~has_old[lab] & S
                        dist = ndi.distance_transform_edt(~prev) if prev.any() else np.full(P.shape, np.nan)
                    for zn, zm in zones.items():
                        r = dict(date=os.path.basename(f)[7:17], time=str(ds.time.values[ti])[:16], model=mname,
                                 zone=zn, thr=t, n_valid=int((valid & zm).sum()), n_clear=int((S & zm).sum()),
                                 n_speck=int((S & zm & (csize <= SPECK)).sum()),
                                 csize_w=float(csize[S & zm].sum()),
                                 n_comp=int(len(np.unique(lab[S & zm]))))
                        if prev is not None:
                            Nz, Cz = N & zm, cand & zm
                            r.update(n_new=int(Nz.sum()), n_new_adj=int((Nz & near).sum()),
                                     n_cand=int(Cz.sum()), n_cand_adj=int((Cz & near).sum()),
                                     n_new_nucl=int((Nz & newcomp).sum()),
                                     dist_sum=float(np.nansum(dist[Nz])) if Nz.any() else 0.0)
                        rows.append(r)
                    prev = S
    return rows


def example(f, ti, model, box, out):
    with xr.open_dataset(f) as ds:
        P = ds[f"p_{model}"].values[ti]
        land = ds.land.values
        lat, lon = ds.lat.values, ds.lon.values
        t = str(ds.time.values[ti])[:16].replace("T", " ")
    la0, la1, lo0, lo1 = box
    i = (lat >= la0) & (lat <= la1)
    j = (lon >= lo0) & (lon <= lo1)
    P, land = P[np.ix_(i, j)], land[np.ix_(i, j)]
    band = np.full(P.shape, np.nan)
    for k, tt in enumerate(THR):  # the highest threshold each cell passes
        band[np.isnan(band) & (P >= tt)] = tt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    # viridis, reversed (yellow at t = 0.1 -> dark purple at t = 0.9): perceptually even steps with a hue change at
    # every step, so all nine classes stay distinguishable (a single-hue blue ramp did not)
    cmap = ListedColormap(plt.get_cmap("viridis")(np.linspace(1.0, 0.0, len(THR))))
    norm = BoundaryNorm(np.r_[THR[::-1], 1.0001], cmap.N)
    rgba = cmap(norm(np.nan_to_num(band, nan=0.0)))
    rgba[land & np.isnan(band) & np.isfinite(P)] = (0.97, 0.97, 0.97, 1)  # land, P < 0.1
    rgba[land & ~np.isfinite(P)] = (0.62, 0.62, 0.62, 1)
    rgba[~land] = (0.894, 0.894, 0.894, 1)
    fig, ax = plt.subplots(figsize=(8.4, 7.2), constrained_layout=True)
    ax.imshow(rgba, origin="lower", extent=[lon[j][0], lon[j][-1], lat[i][0], lat[i][-1]], interpolation="nearest")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, shrink=0.8, ticks=THR[::-1])
    cb.set_label("highest threshold the cell passes (clear at P >= t)")
    cb.outline.set_visible(False)
    ax.set_title(f"{MODELS[model][1]} {MODELS[model][0]} (model {model}), {t} UTC\n"
                 "dark: clear already at strict thresholds; light: added as the threshold is lowered; "
                 "near-white: P < 0.1", fontsize=10)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default=os.path.join(REPO, "results/clouds/geocarb_hourly"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--suffix", default="_c02", help="model-name suffix: _c02, _m2_c02, '' (ABI only), _c02_local")
    ap.add_argument("--dates", default=None, help="comma-separated dates (default: all files)")
    ap.add_argument("--tag", default="", help="appended to output file names")
    ap.add_argument("--no-example", action="store_true")
    a = ap.parse_args()
    MODELS.clear()
    MODELS.update({f"{k}{a.suffix}": v for k, v in BASE.items()})
    files = sorted(glob.glob(os.path.join(a.in_dir, "hourly_????-??-??.nc")))
    if a.dates:
        files = [f for f in files if os.path.basename(f)[7:17] in a.dates.split(",")]
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = [r for rs in pool.imap_unordered(day_stats, files) for r in rs]
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(REPO, f"results/clouds/threshold_sweep_patterns{a.tag}_frames.csv.gz"), index=False)
    g = D.groupby(["model", "zone", "thr"]).sum(numeric_only=True)
    S = pd.DataFrame(dict(clear_frac=g.n_clear / g.n_valid, speck_share=g.n_speck / g.n_clear,
                          mean_comp_cells=g.csize_w / g.n_clear,
                          adj=g.n_new_adj / g.n_new, adj_null=g.n_cand_adj / g.n_cand,
                          nucleate=g.n_new_nucl / g.n_new, dist_cells=g.dist_sum / g.n_new,
                          n_new=g.n_new)).reset_index()
    S.to_csv(os.path.join(REPO, f"results/clouds/threshold_sweep_patterns{a.tag}.csv"), index=False)
    print(S.round(3).to_string(index=False))

    fig, axs = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    colors = {"QF = 0": "#2370cd", "selected": "#e8743b", "A-band clear": "#2a9d8f"}
    for r, zn in enumerate(("humid tropics", "other land")):
        for mname, (tlab, size) in MODELS.items():
            s = S[(S.model == mname) & (S.zone == zn)].sort_values("thr", ascending=False)
            ls = "-" if size == "~7 km" else "--"
            kw = dict(color=colors[tlab], ls=ls, lw=2, marker="o", ms=4, label=f"{tlab} {size}")
            sn = s[s.n_new > 0]
            axs[r, 0].plot(sn.thr, 100 * sn.adj, **kw)
            axs[r, 0].plot(sn.thr, 100 * sn.adj_null, color=colors[tlab], ls=ls, lw=1, alpha=0.45)
            axs[r, 1].plot(sn.thr, 100 * sn.nucleate, **kw)
            axs[r, 2].plot(s.thr, 100 * s.speck_share, **kw)
            axs[r, 3].plot(s.thr, s.mean_comp_cells, **kw)
        axs[r, 0].set_ylabel(f"{zn}\n% of newly added cells", fontsize=11)
        axs[r, 3].set_yscale("log")
    titles = ["touching existing clear area\n(thin: random placement)", "forming new separate patches",
              f"clear area in isolated specks (<= {SPECK} cells)", "area-weighted clear patch size (cells)"]
    for c in range(4):
        axs[0, c].set_title(titles[c], fontsize=11)
        for r in range(2):
            axs[r, c].set_xlim(0.92, 0.08)
            axs[r, c].grid(alpha=0.3)
            axs[1, c].set_xlabel("P(clear) threshold (lowered left to right)")
    axs[1, 2].set_ylabel("% of clear area")
    axs[0, 0].legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle(f"How the clear area grows as the threshold is lowered (models *{a.suffix}, hourly maps, "
                 f"{len(files)} days)",
                 fontsize=13)
    fig.savefig(os.path.join(REPO, f"plots/clouds/threshold_sweep_patterns{a.tag}.png"), dpi=110)
    if not a.no_example:
        example(os.path.join(a.in_dir, "hourly_2026-08-12.nc"), 7, f"qf0_all{a.suffix}", (-20, 6, -78, -44),
                os.path.join(REPO, f"plots/clouds/threshold_sweep_example{a.tag}.png"))
    print(f"wrote results/clouds/threshold_sweep_patterns{a.tag}.csv, plots/clouds/threshold_sweep_patterns{a.tag}.png")


if __name__ == "__main__":
    main()
