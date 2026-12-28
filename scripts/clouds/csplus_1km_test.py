#!/usr/bin/env python
"""Sentinel-2 test of the 1 km^2 footprint extrapolation (footprint_size_extrap.py), from the ~50 m Cloud Score+ files.

For every cell and Sentinel-2 date in results/clouds/csplus/cf50/<lat>_<lon>/ (csplus_cf50_fetch.py; cs_cdf < 0.65),
the share of window positions in the 1 deg cell (centres on land) that are clear, for

  s500, s1000   single 0.5 km and 1 km squares, clear when < 0.2 % cloudy (the OCO-3 "clear sounding" rule)
  t1            one ~2 km tile (1.99 km square, area of an OCO-3 footprint window 1x1)
  t2, t4, t12   1x2, 2x2, 3x4 adjacent tiles, every tile clear (the rule of the ABI window-model targets)
  s1000_t1cld   share of positions where the 1 km square is clear but the 2 km tile centred on it is not

Then (summary) the extrapolation used for the models, P(N) = P1 ** (N ** beta) fitted on t12, t4, t2, t1
(N = 12, 4, 2, 1 tiles), predicts s1000 (N = 1 km^2 / tile area) per date; prediction vs Sentinel-2 by cell and by
how cloudy the date is. This is Sentinel-2 against itself: it tests the size scaling below 2 km, not the ABI models.

  python scripts/clouds/csplus_1km_test.py run --cell 2,-55          # -> results/clouds/csplus/s2_1km/<cell>.csv
  python scripts/clouds/csplus_1km_test.py summary
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csplus_scale_boxes_local import SRC, AREA, TILE, M_PER_DEG, box_sum, shift  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "results", "clouds", "csplus", "s2_1km")
TILES = {"t2": (1, 2), "t4": (2, 2), "t12": (3, 4)}  # (east-west, north-south)


def flag(cl, ok, ny, nx):
    n = box_sum(ok, ny, nx)
    c = box_sum(cl, ny, nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (c / n < AREA) & (ok > 0)


def one_date(f, la, lo, land):
    z = np.load(f)
    a = z["cloudy"]
    res = float(z["dlon"])
    m = int(round((lo - float(z["lon0"])) / res))
    ok = (a != 255).astype(float)
    cl = np.where(a != 255, a / 200.0, 0.0)
    dy = M_PER_DEG * res
    dx = M_PER_DEG * res * np.cos(np.radians(la + 0.5))
    px = lambda s: (max(1, round(s / dy)), max(1, round(s / dx)))
    F = {}
    for name, s in [("s500", 500), ("s1000", 1000)]:
        F[name] = flag(cl, ok, *px(s))
    ty, tx = px(TILE)
    F["t1"] = flag(cl, ok, ty, tx)
    for name, (nx, ny) in TILES.items():
        g = np.ones_like(F["t1"])
        for kx in range(nx):
            for ky in range(ny):
                g &= shift(F["t1"], ky * ty - ((ny - 1) * ty) // 2, kx * tx - ((nx - 1) * tx) // 2)
        F[name] = g
    F["s1000_t1cld"] = F["s1000"] & ~F["t1"]
    nb = int(round(1.0 / res))
    c = slice(m, m + nb)
    cen = (ok[c, c] > 0) & land[c, c]
    r = {"valid": float((ok[c, c] > 0).mean()), "used": float(cen.mean()),
         "tile_km2": TILE * TILE / 1e6, "s1000_km2": (px(1000)[0] * dy) * (px(1000)[1] * dx) / 1e6}
    for k, v in F.items():
        r[k] = float(v[c, c][cen].mean()) if cen.any() else np.nan
    return r


def run(a):
    import pandas as pd
    la, lo = (int(float(x)) for x in a.cell.split(","))
    d = os.path.join(SRC, f"{la}_{lo}")
    land = np.load(os.path.join(d, "land.npz"))["land"] >= 100
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "20??-??-??.npz"))):
        r = one_date(f, la, lo, land)
        r.update(cell=f"{la}_{lo}", lat=la, lon=lo, date=os.path.basename(f)[:10])
        rows.append(r)
        print(f"  {r['date']} t1 {r['t1']:.3f} s1000 {r['s1000']:.3f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{la}_{lo}.csv"), index=False)


def summary(a):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from footprint_size_extrap import fit, predict

    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, "*.csv")))
                    if not os.path.basename(f).startswith("summary")])
    df = df[(df.used > 0.5)].dropna(subset=["t1", "t2", "t4", "t12", "s1000"]).copy()
    P = np.stack([df.t12.values, df.t4.values, df.t2.values, df.t1.values])
    c, b = fit(P)
    n1k = (df.s1000_km2 / df.tile_km2).values
    # a date with no clear 2 km tile anywhere has P1 = 0 and so predicts 0 at every smaller size
    df["pred_s1000"] = np.where(df.t1 > 0, predict(c, b, n1k), 0.0)
    df["beta"] = np.where((df.t1 > 0) & (df.t12 > 0), b, np.nan)
    df["region"] = np.select([df.lat >= 0, df.lon >= -50], ["north (0-8N)", "Atlantic / east"], "Amazon (south)")
    df["cloud_bin"] = pd.cut(df.t1, [-1e-9, 0, 0.01, 0.05, 0.2, 1], labels=["t1=0", "0-1%", "1-5%", "5-20%", ">20%"])
    agg = lambda g: pd.Series(dict(n_dates=len(g), t12=g.t12.mean(), t4=g.t4.mean(), t2=g.t2.mean(), t1=g.t1.mean(),
                                   s1000=g.s1000.mean(), pred=g.pred_s1000.mean(), s500=g.s500.mean(),
                                   share_1km_clear_in_cloudy_2km=g.s1000_t1cld.mean() / g.s1000.mean()
                                   if g.s1000.mean() > 0 else np.nan, beta_median=g.beta.median()))
    by_cell = df.groupby(["cell", "lat", "lon", "region"]).apply(agg).reset_index()
    by_cell["ratio_s2"] = by_cell.s1000 / by_cell.t1
    by_cell["ratio_pred"] = by_cell.pred / by_cell.t1
    by_cell["pred_over_s2"] = by_cell.pred / by_cell.s1000
    by_reg = df.groupby("region").apply(agg).reset_index()
    by_bin = df.groupby("cloud_bin", observed=True).apply(agg).reset_index()
    for t, x in [("cell", by_cell), ("region", by_reg), ("cloudbin", by_bin)]:
        x.to_csv(os.path.join(OUT, f"summary_{t}.csv"), index=False)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    ax = axs[0]
    for rg, mk in zip(["north (0-8N)", "Amazon (south)", "Atlantic / east"], ["o", "s", "^"]):
        q = by_cell[by_cell.region == rg]
        ax.scatter(q.s1000, q.pred, marker=mk, label=rg)
    mx = max(by_cell.s1000.max(), by_cell.pred.max()) * 1.05
    ax.plot([0, mx], [0, mx], "k:", lw=0.8)
    ax.set_xlabel("Sentinel-2 1 km clear fraction (cell mean over dates)")
    ax.set_ylabel("predicted from the 2-8 km sizes (P = P1^(N^beta))")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title("1 km: size-trend extrapolation vs Sentinel-2", fontsize=10)
    ax = axs[1]
    x = np.arange(len(by_bin))
    ax.bar(x - 0.2, by_bin.s1000, 0.4, label="Sentinel-2 1 km")
    ax.bar(x + 0.2, by_bin.pred, 0.4, label="extrapolated")
    ax.plot(x, by_bin.t1, "k_", ms=18, label="Sentinel-2 2 km")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(by_bin.cloud_bin, by_bin.n_dates)], fontsize=8)
    ax.set_xlabel("2 km clear fraction of the date (cell)")
    ax.set_ylabel("mean clear fraction")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title("by how cloudy the date is", fontsize=10)
    fig.suptitle(f"Sentinel-2 (Cloud Score+, ~50 m) at {df.cell.nunique()} cells, 2022-23, {len(df)} cell-dates")
    fig.tight_layout()
    out = os.path.join(REPO, "plots/clouds/s2_1km_extrapolation_test.png")
    fig.savefig(out, dpi=130)
    print(out)
    pd.set_option("display.width", 250)
    print(by_reg.round(4).to_string())
    print(by_bin.round(4).to_string())
    print(by_cell.sort_values("lat").round(4).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "summary"])
    ap.add_argument("--cell")
    a = ap.parse_args()
    run(a) if a.step == "run" else summary(a)


if __name__ == "__main__":
    main()
