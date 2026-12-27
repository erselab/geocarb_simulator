#!/usr/bin/env python
"""Extrapolate the cloud-free probability of the ABI window models to a 1 km x 1 km footprint.

The record carries P(all soundings QF=0) for windows of N = 12 (3x4), 4 (2x2), 2 (1x2) and 1 (1x1) OCO-3 footprints
(~3.5 km^2 each, <= 1.6 x 2.2 km).  For every cell and scan the four values are fitted with

    P(N) = P1 ** (N ** beta),  i.e.  log(-log P) = log(-log P1) + beta log N   (least squares in log N)

(beta = 1: independent footprints; beta = 0: one cloud field covering the whole window), and evaluated at the area of
a 1 km^2 footprint, N = 1 / A_oco3.  Validation, accumulated alongside: the same fit on N = 12, 4, 2 predicting N = 1
(step x2 in area) and on N = 12, 4 only predicting N = 1 (step x4, longer than the x3.5 step to 1 km^2).

  python scripts/clouds/footprint_size_extrap.py run --month 2023-07   # -> results/clouds/footprint_size/fsize_<M>.npz
  python scripts/clouds/footprint_size_extrap.py summary               # -> fsize_summary.csv, figures in plots/clouds/
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "results/clouds/footprint_size")
NS = np.array([12.0, 4.0, 2.0, 1.0])
VARS = {"qf0": ["p_qf0_all_c02", "p_qf0_all_2x2_c02", "p_qf0_all_1x2_c02", "p_qf0_all_1x1_c02"]}
A_OCO3 = 3.5  # km^2, nominal OCO-3 footprint
A_RANGE = (3.0, 4.0)  # sensitivity to the footprint area
EPS = 1e-4
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
          9: "SON", 10: "SON", 11: "SON"}


def fit(P, idx=slice(None)):
    """P: (4, ...) at NS. Returns (intercept, beta) of log(-log P) on log N using the sizes idx."""
    x = np.log(NS[idx]).reshape((-1,) + (1,) * (P.ndim - 1))
    y = np.log(-np.log(np.clip(P[idx], EPS, 1 - EPS)))
    xm, ym = x.mean(0), y.mean(0)
    b = ((x - xm) * (y - ym)).sum(0) / ((x - xm) ** 2).sum(0)
    return ym - b * xm, b


def predict(c, b, n):
    return np.exp(-np.exp(c + b * np.log(n)))


def p_1km(P, a_oco3=A_OCO3):
    """1 km^2 cloud-free probability from the four window sizes (P: (4, ...)); NaN where any size is missing."""
    c, b = fit(P)
    out = predict(c, b, 1.0 / a_oco3)
    return np.where(np.all(np.isfinite(P), 0), out, np.nan).astype(np.float32)


def run(a):
    import cloud_persistence as cp
    lat, lon, land, ebf = cp.grid()
    il = np.flatnonzero(land.ravel())
    rm = cp.region_masks(lat, lon, ebf)
    regs = list(rm)
    rid = np.stack([rm[r].ravel()[il] for r in regs])  # (nreg, nland)
    lonl = np.broadcast_to(lon[None, :], land.shape).ravel()[il]
    fs = cp.files("record", a.month)[: a.max_days or None]
    assert fs, f"no record files for {a.month}"
    nslot = 15
    # quantities accumulated by region x local hour (6..18): sum and count
    Q = ["P12", "P4", "P2", "P1", "P1km", "P1km_lo", "P1km_hi", "beta",
         "ho3_pred", "ho3_err2", "ho2_pred", "ho2_err2", "n"]
    acc = {t: {q: np.zeros((len(regs), 13)) for q in Q} for t in VARS}
    cell = {t: dict(s1km=np.zeros((nslot, il.size), np.float32), s1=np.zeros((nslot, il.size), np.float32),
                    n=np.zeros((nslot, il.size), np.uint16)) for t in VARS}
    bhist = {t: np.zeros(61, np.int64) for t in VARS}  # beta in [-0.5, 1.5) by 0.05 (ends clipped)
    t0 = time.time()
    for f in fs:
        import xarray as xr
        d = xr.open_dataset(f)
        ok = d.scan_ok.values
        k = cp.slots_of(d.time.values, 60)
        utc = (d.time.values.astype("datetime64[m]") - d.time.values.astype("datetime64[D]")).astype(int) / 60.0
        for t, vs in VARS.items():
            for i in range(len(k)):
                if not ok[i] or not 0 <= k[i] < nslot:
                    continue
                P = np.stack([d[v].values[i].astype(np.float32).ravel()[il] for v in vs])  # (4, nland)
                g = np.all(np.isfinite(P), 0)
                if not g.any():
                    continue
                c, b = fit(P)
                p1k = predict(c, b, 1.0 / A_OCO3)
                lo, hi = predict(c, b, 1.0 / A_RANGE[0]), predict(c, b, 1.0 / A_RANGE[1])
                c3, b3 = fit(P, slice(0, 3))
                c2, b2 = fit(P, slice(0, 2))
                h3, h2 = predict(c3, b3, 1.0), predict(c2, b2, 1.0)
                lst = np.floor(utc[i] + lonl / 15.0).astype(int)
                hb = np.clip(lst - 6, 0, 12)
                vals = dict(P12=P[0], P4=P[1], P2=P[2], P1=P[3], P1km=p1k, P1km_lo=lo, P1km_hi=hi, beta=b,
                            ho3_pred=h3, ho3_err2=(h3 - P[3]) ** 2, ho2_pred=h2, ho2_err2=(h2 - P[3]) ** 2,
                            n=np.ones_like(b))
                inb = g & (lst >= 6) & (lst <= 18)
                for q, v in vals.items():
                    for ir in range(len(regs)):
                        m = inb & rid[ir]
                        acc[t][q][ir] += np.bincount(hb[m], weights=v[m], minlength=13)
                cell[t]["s1km"][k[i]] += np.where(g, p1k, 0)
                cell[t]["s1"][k[i]] += np.where(g, P[3], 0)
                cell[t]["n"][k[i]] += g
                bhist[t] += np.bincount(np.clip(((b[g] + 0.5) / 0.05).astype(int), 0, 60), minlength=61)
        d.close()
        print(f"  {os.path.basename(f)} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"fsize_{a.month}.npz")
    save = dict(regions=np.array(regs), month=a.month, a_oco3=A_OCO3, a_range=np.array(A_RANGE))
    for t in VARS:
        save.update({f"{t}__{q}": acc[t][q] for q in Q})
        save.update({f"{t}__cell_{q}": v for q, v in cell[t].items()})
        save[f"{t}__beta_hist"] = bhist[t]
    np.savez_compressed(out + ".part.npz", **save)
    os.replace(out + ".part.npz", out)
    print(f"wrote {out} ({time.time() - t0:.0f} s)", flush=True)


def summary(a):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cloud_persistence as cp

    fs = sorted(glob.glob(os.path.join(OUT, "fsize_????-??.npz")))
    assert fs, "no fsize_<month>.npz"
    rows = []
    t = "qf0"
    Q = ["P12", "P4", "P2", "P1", "P1km", "P1km_lo", "P1km_hi", "beta", "ho3_pred", "ho3_err2", "ho2_pred",
         "ho2_err2", "n"]
    cellsum = None
    for f in fs:
        Z = np.load(f)
        mon = str(Z["month"])
        regs = [str(r) for r in Z["regions"]]
        for ir, rg in enumerate(regs):
            for h in range(13):
                rows.append(dict(month=mon, season=SEASON[int(mon[5:7])], region=rg, lst=6 + h,
                                 **{q: float(Z[f"{t}__{q}"][ir, h]) for q in Q}))
        cs = (Z[f"{t}__cell_s1km"].astype(np.float64), Z[f"{t}__cell_s1"].astype(np.float64),
              Z[f"{t}__cell_n"].astype(np.float64))
        cellsum = cs if cellsum is None else tuple(x + y for x, y in zip(cellsum, cs))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "fsize_sums.csv"), index=False)

    def agg(g):
        n = g.n.sum()
        r = {q: g[q].sum() / n for q in ["P12", "P4", "P2", "P1", "P1km", "P1km_lo", "P1km_hi", "beta",
                                          "ho3_pred", "ho2_pred"]}
        r["ho3_rmse"] = np.sqrt(g.ho3_err2.sum() / n)
        r["ho2_rmse"] = np.sqrt(g.ho2_err2.sum() / n)
        r["n"] = n
        return pd.Series(r)

    tab = pd.concat([df.groupby(["region", "season"]).apply(agg).reset_index(),
                     df.assign(season="all").groupby(["region", "season"]).apply(agg).reset_index()])
    tab["ratio_1km_2km"] = tab.P1km / tab.P1
    tab.to_csv(os.path.join(OUT, "fsize_summary.csv"), index=False)
    hr = df.assign(season="all").groupby(["region", "lst"]).apply(agg).reset_index()
    hr.to_csv(os.path.join(OUT, "fsize_by_lst.csv"), index=False)

    regs = ["All land", "Forest (EBF>=70%)", "Western Amazon", "Eastern Amazon", "Atlantic Forest", "Cerrado",
            "Mesoamerica", "Southern S. America"]
    area = NS * A_OCO3
    fig, axs = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
    for ax, rg in zip(axs.ravel(), regs):
        for se, col in zip(["DJF", "MAM", "JJA", "SON"], ["C0", "C2", "C3", "C1"]):
            sel = tab[(tab.region == rg) & (tab.season == se)]
            if sel.empty:
                continue
            r = sel.iloc[0]
            ax.plot(area, [r.P12, r.P4, r.P2, r.P1], "o-", color=col, label=se)
            ax.errorbar([1.0], [r.P1km], yerr=[[r.P1km - r.P1km_lo], [r.P1km_hi - r.P1km]], fmt="*", ms=11,
                        color=col, mfc="white", capsize=3)
            ax.plot([1.0, area[-1]], [r.P1km, r.P1], ":", color=col)
            ax.plot([area[-1]], [r.ho2_pred], "x", color=col, ms=7)
        ax.set_xscale("log")
        ax.set_xticks([1, 3.5, 7, 14, 42])
        ax.set_xticklabels(["1", "3.5", "7", "14", "42"])
        ax.set_title(rg, fontsize=10)
        ax.set_ylim(bottom=0)
    for ax in axs[1]:
        ax.set_xlabel("footprint area (km$^2$)")
    for ax in axs[:, 0]:
        ax.set_ylabel("mean P(cloud-free)")
    axs[0, 0].legend(fontsize=8, title="o model  * 1 km$^2$ extrapolated\nx 3.5 km$^2$ predicted from 42+14 only",
                     title_fontsize=7)
    fig.suptitle("Cloud-free probability vs footprint area, 4-yr record 2022-25 (daytime, P(QF=0) models + band-2 "
                 "texture); bars: OCO-3 footprint 3.0-4.0 km$^2$")
    fig.tight_layout()
    out1 = os.path.join(REPO, "plots/clouds/footprint_size_extrap_qf0.png")
    fig.savefig(out1, dpi=130)
    plt.close(fig)

    lat, lon, land, ebf = cp.grid()
    il = np.flatnonzero(land.ravel())
    s1k, s1, n = (x.sum(0) for x in cellsum)
    m1k = np.full(land.size, np.nan)
    m1 = np.full(land.size, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        m1k[il] = np.where(n > 100, s1k / n, np.nan)
        m1[il] = np.where(n > 100, s1 / n, np.nan)
    m1k, m1 = m1k.reshape(land.shape), m1.reshape(land.shape)
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.6))
    ext = [lon[0], lon[-1], lat[0], lat[-1]] if lat[0] < lat[-1] else [lon[0], lon[-1], lat[-1], lat[0]]
    org = "lower" if lat[0] < lat[-1] else "upper"
    for ax, x, ttl, cm, vr in [(axs[0], m1, "2 km (1 OCO-3 footprint) model", "viridis", (0, 0.6)),
                               (axs[1], m1k, "1 km$^2$ extrapolated", "viridis", (0, 0.6)),
                               (axs[2], m1k / m1, "ratio 1 km$^2$ / 2 km", "magma", (1, 1.8))]:
        im = ax.imshow(x, extent=ext, origin=org, cmap=cm, vmin=vr[0], vmax=vr[1])
        ax.set_title(ttl)
        plt.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Mean daytime cloud-free probability, 2022-2025 (all hours 09-23 UTC with data)")
    fig.tight_layout()
    out2 = os.path.join(REPO, "plots/clouds/footprint_1km_map_qf0.png")
    fig.savefig(out2, dpi=110)
    plt.close(fig)
    print(out1)
    print(out2)
    print(tab[tab.season == "all"].round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "summary"])
    ap.add_argument("--month")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-days", type=int, default=0)
    a = ap.parse_args()
    global OUT
    OUT = a.out or OUT
    run(a) if a.step == "run" else summary(a)


if __name__ == "__main__":
    main()
