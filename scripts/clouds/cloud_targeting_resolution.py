#!/usr/bin/env python
"""Proof of concept: a climatology-tuned scan schedule vs re-targeting from the latest ABI image, by footprint size.

Footprint sizes: the window models for N = 12, 4, 2, 1 OCO-3 footprints (~3.5 km^2 each; equivalent square side
~6.5, 3.7, 2.6, 1.9 km, labelled 7, 4, 3, 2 km) and the 1 km^2 extrapolation (footprint_size_extrap.p_1km).
Target: P(all soundings QF=0), _c02 models.

Every 10-min slot of a month in the 10-min sample, the instrument observes K boxes (1 deg or 0.25 deg; K a fraction of
the boxes with data, optionally forest boxes only). The yield of a box is its expected number of clear soundings,
box-mean P x land area / footprint area. Policies (all choose the top K by a score):
  clim_ext   climatology from the same calendar month of the OTHER record years (2022, 2024, 2025), per box and UTC
             hour, interpolated to the slot: a schedule that can be fixed in advance
  clim_in    leave-one-day-out mean diurnal cycle of the same month (knows this month's regime; best case for a
             fixed schedule)
  latest     the box value in the image L earlier, as is
  nowcast    clim_ext(t) + rho_L (v(t-L) - clim_ext(t-L)); rho_L fitted on the other days of the month
  oracle     the value at t (upper bound)
Gains are relative to clim_ext and summed over all slots and days.

  python scripts/clouds/cloud_targeting_resolution.py prep --month 2023-01     # -> results/clouds/targeting_res/
  python scripts/clouds/cloud_targeting_resolution.py sim                       # -> csv + plots/clouds/ figure
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloud_persistence as cp  # noqa: E402
from footprint_size_extrap import A_OCO3, VARS as FV, p_1km  # noqa: E402

OUT = os.path.join(cp.REPO, "results/clouds/targeting_res")
SIZES = ["7km", "4km", "3km", "2km", "1km"]
NFP = {"7km": 12, "4km": 4, "3km": 2, "2km": 1}
AREA = {s: NFP[s] * A_OCO3 for s in NFP} | {"1km": 1.0}  # km^2 per sounding
SC = {"1": 20, "0.25": 5}
CLIM_YEARS = ["2022", "2024", "2025"]
CELL_KM2 = lambda lat: (0.05 * 111.2) ** 2 * np.cos(np.deg2rad(lat))  # noqa: E731


def sizes_from(x4):
    """x4: (4, ...) at N = 12, 4, 2, 1 -> dict size -> array, 1 km added."""
    d = {s: x4[i] for i, s in enumerate(["7km", "4km", "3km", "2km"])}
    d["1km"] = p_1km(x4)
    return d


def read(f, nslot, step):
    import xarray as xr
    d = xr.open_dataset(f)
    ok = d.scan_ok.values
    k = cp.slots_of(d.time.values, step)
    x4 = np.stack([d[v].values.astype(np.float32) for v in FV["qf0"]])  # (4, nt, y, x)
    d.close()
    out = np.full((4, nslot) + x4.shape[2:], np.nan, np.float32)
    for i in range(len(k)):
        if ok[i] and 0 <= k[i] < nslot:
            out[:, k[i]] = x4[:, i]
    return out


def boxes(f, nslot, step, land):
    x4 = read(f, nslot, step)
    x4[:, :, ~land] = np.nan
    P = sizes_from(x4)
    return {(s, sc): cp.box_mean(P[s], fac, land).astype(np.float16) for s in SIZES for sc, fac in SC.items()}


def prep(a):
    lat, lon, land, ebf = cp.grid()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    # 10-min month
    fs = cp.files("10min", a.month)[: a.max_days or None]
    assert fs, a.month
    days = [os.path.basename(f)[-13:-3] for f in fs]
    acc = {}
    for i, f in enumerate(fs):
        for key, v in boxes(f, 90, 10, land).items():
            acc.setdefault(key, []).append(v)
        print(f"  10min {days[i]} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(os.path.join(OUT, f"boxes10_{a.month}.npz"), days=np.array(days),
                        **{f"{s}__{sc}": np.stack(v) for (s, sc), v in acc.items()})
    # record climatology, same calendar month of the other years (hourly slots 09..23 UTC)
    mm = a.month[5:7]
    sm, n = {}, {}
    for y in CLIM_YEARS:
        for f in cp.files("record", f"{y}-{mm}")[: a.max_days or None]:
            for key, v in boxes(f, 15, 60, land).items():
                v = v.astype(np.float32)
                g = np.isfinite(v)
                sm[key] = sm.get(key, 0) + np.where(g, v, 0)
                n[key] = n.get(key, 0) + g
            print(f"  record {os.path.basename(f)} ({time.time() - t0:.0f} s)", flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = {f"{s}__{sc}": np.where(n[(s, sc)] >= a.min_count, sm[(s, sc)] / n[(s, sc)], np.nan).astype(np.float32)
             for (s, sc) in sm}
    np.savez_compressed(os.path.join(OUT, f"climext_{mm}.npz"), years=np.array(CLIM_YEARS), **C)
    print(f"prep {a.month} done ({time.time() - t0:.0f} s)", flush=True)


def to10(c):
    """Hourly climatology (15, ...) at HH:05 -> 10-min slots (90, ...), linear in time."""
    k = np.arange(90) / 6.0
    i0 = np.minimum(np.floor(k).astype(int), 14)
    i1 = np.minimum(i0 + 1, 14)
    f = (k - i0).reshape((-1,) + (1,) * (c.ndim - 1))
    return np.where(np.isfinite(c[i1]), (1 - f) * c[i0] + f * c[i1], c[i0])


def topk(score, K, avail):
    idx = np.flatnonzero(avail)
    return idx[np.argsort(-np.where(np.isfinite(score[idx]), score[idx], -1), kind="stable")[:K]]


def sim(a):
    import pandas as pd
    lat, lon, land, ebf = cp.grid()
    G = cp.scale_grids(lat, lon, land, ebf)
    leads = [int(x) for x in a.leads.split(",")]
    kfr = [float(x) for x in a.kfrac.split(",")]
    rows = []
    for month in a.months.split(","):
        B = np.load(os.path.join(OUT, f"boxes10_{month}.npz"))
        Ce = np.load(os.path.join(OUT, f"climext_{month[5:7]}.npz"))
        for sc, fac in SC.items():
            g = G[sc]
            # land area per box (km^2) at full res
            la = np.broadcast_to(CELL_KM2(lat)[:, None], land.shape) * land
            n1, n2 = len(lat) // fac, len(lon) // fac
            barea = la[: n1 * fac, : n2 * fac].reshape(n1, fac, n2, fac).sum((1, 3)).ravel()
            for reg in a.regions.split(","):
                rm = (g["land"] & ((g["ebf"] >= 70) if reg == "forest" else True)).ravel()
                for s in SIZES:
                    X = B[f"{s}__{sc}"].astype(np.float32).reshape(len(B["days"]), 90, -1)[:, :, rm]
                    ce = to10(Ce[f"{s}__{sc}"]).reshape(90, -1)[:, rm]
                    nsound = barea[rm] / AREA[s]  # soundings per box if fully scanned
                    nd = X.shape[0]
                    g_ = np.isfinite(X)
                    tot, cnt = np.where(g_, X, 0).sum(0), g_.sum(0)
                    for L in leads:
                        lag = L // 10
                        an = X - ce[None]
                        a0, a1 = an[:, :-lag], an[:, lag:]
                        ok = np.isfinite(a0) & np.isfinite(a1)
                        s01 = np.where(ok, a0 * a1, 0).sum((1, 2))
                        s00 = np.where(ok, a0 * a0, 0).sum((1, 2))
                        acc = {}
                        for d in range(nd):
                            rho = (s01.sum() - s01[d]) / (s00.sum() - s00[d])
                            with np.errstate(invalid="ignore", divide="ignore"):
                                ci = (tot - np.where(g_[d], X[d], 0)) / (cnt - g_[d])  # leave-one-day-out
                            for t in range(lag, 90):
                                v = X[d, t]
                                avail = np.isfinite(v) & np.isfinite(ce[t])
                                if avail.sum() < 10:
                                    continue
                                prev = X[d, t - lag]
                                fc = np.where(np.isfinite(prev), ce[t] + rho * (prev - ce[t - lag]), ce[t])
                                lt = np.where(np.isfinite(prev), prev, ce[t])
                                y = v * nsound
                                for kf in kfr:
                                    K = max(1, int(round(kf * avail.sum())))
                                    for pol, scr in (("clim_ext", ce[t]), ("clim_in", ci[t]), ("latest", lt),
                                                     ("nowcast", fc), ("oracle", v)):
                                        ii = topk(scr, K, avail)
                                        r = acc.setdefault((kf, pol), [0.0, 0.0, 0])
                                        r[0] += y[ii].sum()
                                        r[1] += v[ii].sum()
                                        r[2] += K
                        for (kf, pol), (ys, ps, nk) in acc.items():
                            rows.append(dict(month=month, scale=f"{sc}deg", region=reg, size=s, lead_min=L, kfrac=kf,
                                             policy=pol, clear_soundings=ys, mean_p=ps / nk, box_scans=nk,
                                             ndays=nd, rho=float(s01.sum() / s00.sum())))
                    print(f"  {month} {sc} {reg} {s} done", flush=True)
    df = pd.DataFrame(rows)
    key = ["month", "scale", "region", "size", "lead_min", "kfrac"]
    base = df[df.policy == "clim_ext"].set_index(key).clear_soundings
    df["gain"] = df.clear_soundings / base.reindex(pd.MultiIndex.from_frame(df[key])).values - 1
    df["clear_per_day"] = df.clear_soundings / df.ndays
    out = os.path.join(OUT, "targeting_resolution.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out}")
    plot(df, a)


def plot(df, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    months = a.months.split(",")
    lab = {"2023-01": "January 2023 (wet)", "2023-07": "July 2023 (dry)"}
    xs = np.arange(len(SIZES))
    for sc in SC:
        for reg in a.regions.split(","):
            for kf in [float(x) for x in a.kfrac.split(",")]:
                d0 = df[(df.scale == f"{sc}deg") & (df.region == reg) & (df.kfrac == kf)]
                fig, axs = plt.subplots(2, len(months), figsize=(5.2 * len(months), 7.5), sharex=True, squeeze=False)
                for j, m in enumerate(months):
                    d = d0[d0.month == m]
                    ax = axs[0, j]
                    for L, col in zip(sorted(d.lead_min.unique()), plt.cm.viridis(np.linspace(0, 0.85, 5))):
                        e = d[(d.policy == "nowcast") & (d.lead_min == L)].set_index("size").reindex(SIZES)
                        ax.plot(xs, 100 * e.gain, "-o", color=col, ms=4, label=f"re-target, image {L} min old")
                    L0 = d.lead_min.min()
                    for pol, st, nm in (("oracle", "k--", "perfect knowledge"),
                                        ("clim_in", "k:", "climatology of the month itself")):
                        e = d[(d.policy == pol) & (d.lead_min == L0)].set_index("size").reindex(SIZES)
                        ax.plot(xs, 100 * e.gain, st, label=nm)
                    ax.axhline(0, color="0.5", lw=0.6)
                    ax.set_title(lab.get(m, m))
                    ax.set_ylabel("clear soundings vs climatology schedule (%)" if j == 0 else "")
                    ax = axs[1, j]
                    for pol, st, nm in (("clim_ext", "s-", "climatology schedule"),
                                        ("nowcast", "o-", f"re-target, image {L0} min old"),
                                        ("oracle", "k--", "perfect knowledge")):
                        e = d[(d.policy == pol) & (d.lead_min == L0)].set_index("size").reindex(SIZES)
                        ax.semilogy(xs, e.clear_per_day, st, label=nm, ms=4)
                    ax.set_ylabel("expected clear soundings per day" if j == 0 else "")
                    ax.set_xticks(xs, [s.replace("km", " km") for s in SIZES])
                    ax.set_xlabel("footprint size")
                axs[0, 0].legend(fontsize=7)
                axs[1, 0].legend(fontsize=7)
                rn = "forest boxes" if reg == "forest" else "all land boxes"
                fig.suptitle(f"Scheduling {int(100 * kf)}% of {sc}° {rn} every 10 min: climatology vs latest image")
                fig.tight_layout()
                pf = os.path.join(cp.REPO, "plots/clouds",
                                  f"targeting_resolution_{reg}_{sc}deg_k{int(100 * kf)}.png")
                fig.savefig(pf, dpi=130)
                plt.close(fig)
                print(f"wrote {pf}")


def maps(a):
    """Where the extra soundings come from: per-box clear soundings per day under the climatology schedule and the
    change from re-targeting (nowcast) at the given leads. 1 deg boxes; K = kfrac of the available boxes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    lat, lon, land, ebf = cp.grid()
    sc, fac = "1", SC["1"]
    g = cp.scale_grids(lat, lon, land, ebf)[sc]
    la = np.broadcast_to(CELL_KM2(lat)[:, None], land.shape) * land
    n1, n2 = len(lat) // fac, len(lon) // fac
    barea = la[: n1 * fac, : n2 * fac].reshape(n1, fac, n2, fac).sum((1, 3)).ravel()
    leads = [int(x) for x in a.leads.split(",")]
    months = a.months.split(",")
    lab = {"2023-01": "January 2023 (wet)", "2023-07": "July 2023 (dry)"}
    ext = [g["lon"][0] - 0.5, g["lon"][-1] + 0.5, g["lat"][0] - 0.5, g["lat"][-1] + 0.5]
    if g["lat"][0] > g["lat"][-1]:
        ext[2], ext[3] = ext[3], ext[2]
    rows = []
    for reg in a.regions.split(","):
        rm = (g["land"] & ((g["ebf"] >= 70) if reg == "forest" else True)).ravel()
        for s in a.sizes.split(","):
            res = {}
            for month in months:
                B = np.load(os.path.join(OUT, f"boxes10_{month}.npz"))
                Ce = np.load(os.path.join(OUT, f"climext_{month[5:7]}.npz"))
                X = B[f"{s}__{sc}"].astype(np.float32).reshape(len(B["days"]), 90, -1)[:, :, rm]
                ce = to10(Ce[f"{s}__{sc}"]).reshape(90, -1)[:, rm]
                nsound = barea[rm] / AREA[s]
                nd = X.shape[0]
                acc = {"clim": np.zeros(rm.sum())} | {L: np.zeros(rm.sum()) for L in leads}
                for L in leads:
                    lag = L // 10
                    an = X - ce[None]
                    a0, a1 = an[:, :-lag], an[:, lag:]
                    ok = np.isfinite(a0) & np.isfinite(a1)
                    s01 = np.where(ok, a0 * a1, 0).sum((1, 2))
                    s00 = np.where(ok, a0 * a0, 0).sum((1, 2))
                    for d in range(nd):
                        rho = (s01.sum() - s01[d]) / (s00.sum() - s00[d])
                        for t in range(lag, 90):
                            v = X[d, t]
                            avail = np.isfinite(v) & np.isfinite(ce[t])
                            if avail.sum() < 10:
                                continue
                            prev = X[d, t - lag]
                            fc = np.where(np.isfinite(prev), ce[t] + rho * (prev - ce[t - lag]), ce[t])
                            K = max(1, int(round(a.kfrac * avail.sum())))
                            y = v * nsound
                            ii = topk(fc, K, avail)
                            np.add.at(acc[L], ii, y[ii])
                            if L == leads[0]:
                                ii = topk(ce[t], K, avail)
                                np.add.at(acc["clim"], ii, y[ii])
                res[month] = {k: v / nd for k, v in acc.items()}
                for L in leads:
                    rows.append(dict(month=month, region=reg, size=s, lead_min=L, clim=res[month]["clim"].sum(),
                                     retarget=res[month][L].sum()))
                print(f"  map {reg} {s} {month} done", flush=True)
            fig, axs = plt.subplots(len(months), 1 + len(leads), figsize=(3.9 * (1 + len(leads)), (3.05 if reg == "forest" else 3.7) * len(months)),
                                    subplot_kw=dict(projection=ccrs.PlateCarree()), squeeze=False,
                                    layout="constrained")
            full = lambda v: np.where(rm, np.nan, np.nan).astype(float)  # noqa: E731
            for i, m in enumerate(months):
                r = res[m]
                c = full(0); c[rm] = r["clim"]
                vmax = np.nanpercentile(np.r_[[res[mm]["clim"] for mm in months]], 99.5)
                pos = [x for mm in months for x in res[mm]["clim"] if x > 0]
                vmin = max(np.percentile(pos, 5), vmax * 1e-3) if pos else vmax * 1e-3
                dmax = np.nanpercentile(np.abs(np.r_[[r[L] - r["clim"] for L in leads]]), 99.5)  # per row
                for j in range(1 + len(leads)):
                    ax = axs[i, j]
                    ax.set_extent([-83, -33, -26, 13] if reg == "forest" else [-85, -30, -35, 20], ccrs.PlateCarree())
                    ax.coastlines("50m", lw=0.5, color="0.3")
                    ax.add_feature(cfeature.BORDERS, lw=0.3, edgecolor="0.5")
                    if j == 0:
                        cc = np.where(c > 0, c, np.nan).reshape(len(g["lat"]), len(g["lon"]))
                        im = ax.imshow(cc, extent=ext, origin="upper" if g["lat"][0] > g["lat"][-1] else "lower",
                                       cmap="viridis", norm=LogNorm(vmin, vmax), transform=ccrs.PlateCarree())
                        ttl = f"climatology schedule\n{r['clim'].sum():.3g} clear soundings/day"
                        cb = "per day"
                    else:
                        L = leads[j - 1]
                        dd = full(0); dd[rm] = r[L] - r["clim"]
                        dd = np.where(np.isfinite(dd) & (dd != 0), dd, np.nan).reshape(len(g["lat"]), len(g["lon"]))
                        im = ax.imshow(dd, extent=ext, origin="upper" if g["lat"][0] > g["lat"][-1] else "lower",
                                       cmap="RdBu", norm=TwoSlopeNorm(0, -dmax, dmax), transform=ccrs.PlateCarree())
                        ttl = (f"re-target, image {L} min old: change\n"
                               f"{100 * (r[L].sum() / r['clim'].sum() - 1):+.0f}% ({r[L].sum():.3g}/day)")
                        cb = "change per day"
                    ax.set_title(ttl, fontsize=9)
                    plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02, label=cb)
                axs[i, 0].text(-0.04, 0.5, lab.get(m, m), transform=axs[i, 0].transAxes, rotation=90,
                               va="center", ha="right", fontsize=11)
            rn = "forest boxes only" if reg == "forest" else "all land boxes"
            fig.suptitle(f"{s.replace('km', ' km')} footprints: observing {int(100 * a.kfrac)}% of 1° {rn} every 10 min")
            pf = os.path.join(cp.REPO, "plots/clouds", f"targeting_resolution_map_{reg}_{s}_k{int(100 * a.kfrac)}.png")
            fig.savefig(pf, dpi=150)
            plt.close(fig)
            print(f"wrote {pf}", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"targeting_resolution_map_totals_k{int(100 * a.kfrac)}.csv"),
                              index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--month", required=True)
    p.add_argument("--max-days", type=int, default=0)
    p.add_argument("--min-count", type=int, default=10)
    p.add_argument("--out", default=None)
    p = sp.add_parser("sim")
    p.add_argument("--months", default="2023-01,2023-07")
    p.add_argument("--leads", default="10,20,30,60,120")
    p.add_argument("--kfrac", default="0.05,0.2")
    p.add_argument("--regions", default="all,forest")
    p.add_argument("--out", default=None)
    p = sp.add_parser("map")
    p.add_argument("--months", default="2023-01,2023-07")
    p.add_argument("--leads", default="10,60")
    p.add_argument("--kfrac", type=float, default=0.05)
    p.add_argument("--sizes", default="7km,1km")
    p.add_argument("--regions", default="forest,all")
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        globals()["OUT"] = a.out
    {"prep": prep, "sim": sim, "map": maps}[a.cmd](a)


if __name__ == "__main__":
    main()
