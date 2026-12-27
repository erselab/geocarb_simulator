#!/usr/bin/env python
"""How many more clear soundings would near-real-time cloud imagery buy? A schedule-choice experiment on box means.

Each scan slot t of each day, an instrument can observe K of the boxes (1 deg by default) that have data at t (SZA < 80;
optionally only those in one region). The expected yield of a box is its clear-scene probability at t (box mean of
--var, the expected clear fraction). Choices:
  clim     top K by the climatology for that day and slot (a schedule that can be fixed in advance)
  nowcast  a fraction phi of the K is re-chosen from the image L earlier: forecast clim(t) + rho_L (v(t-L) - clim(t-L)),
           rho_L fitted on the other years (record) or the other months (10-min); the other (1-phi) K stay as clim
  oracle   top K by the value at t (perfect knowledge; upper bound)
Yield gain = yield / yield(clim) - 1, summed over all slots and days of a season. K is a fraction of the available
boxes (--kfrac), phi the flexible share (--phi), L the lead (--leads, in slots of the source's step).
Writes results/clouds/persistence/targeting_<src>_<var>_<scale>.csv and plots/clouds/targeting_gain_<...>.png.
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import cloud_persistence as cp  # noqa: E402

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
          9: "SON", 10: "SON", 11: "SON"}


def load(src, var, scale):
    C = np.load(os.path.join(cp.OUT, "clim.npz"))
    step = cp.SRC[src][2]
    X, A, meta = [], [], []
    for f in sorted(glob.glob(os.path.join(cp.OUT, f"boxes_{src}_????-??.npz"))):
        B = np.load(f)
        for i, d in enumerate(B["days"]):
            x = B[f"{var}__{scale}"][i].astype(np.float32)
            c = cp.clim_for_day(C, f"{var}__{scale}", str(d), step)
            X.append(x)
            A.append(c)
            meta.append((str(d), int(str(d)[:4]), SEASON[int(str(d)[5:7])], str(d)[:7]))
    return np.stack(X), np.stack(A), pd.DataFrame(meta, columns=["day", "year", "season", "month"]), step


def fit_rho(X, Cl, idx, L):
    a = X[idx] - Cl[idx]
    a0, a1 = a[:, :-L], a[:, L:]
    ok = np.isfinite(a0) & np.isfinite(a1)
    return float((a0[ok] * a1[ok]).sum() / (a0[ok] ** 2).sum())


def choose(score_fixed, score_flex, K, nflex, avail):
    """Indices of K boxes: K - nflex by score_fixed, then nflex more (not yet chosen) by score_flex."""
    idx = np.flatnonzero(avail)
    if idx.size == 0 or K == 0:
        return idx[:0]
    nfix = K - nflex
    o = idx[np.argsort(-score_fixed[idx], kind="stable")]
    fixed = o[:nfix]
    rest = np.setdiff1d(idx, fixed, assume_unique=True)
    flex = rest[np.argsort(-score_flex[rest], kind="stable")[:nflex]] if nflex else rest[:0]
    return np.r_[fixed, flex]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="record", choices=list(cp.SRC))
    ap.add_argument("--var", default="p_qf0_all_c02")
    ap.add_argument("--scale", default="1", choices=["0.25", "1"])
    ap.add_argument("--kfrac", default="0.05,0.2,0.5")
    ap.add_argument("--phi", default="0.1,0.3,1")
    ap.add_argument("--leads", default="", help="slots; default record 1,2,3,4,6 / 10-min 1,2,3,6,9,12,18")
    ap.add_argument("--region", default="All land", choices=list(cp.REGIONS))
    ap.add_argument("--out", default=cp.OUT)
    a = ap.parse_args()
    cp.OUT = a.out
    X, Cl, meta, step = load(a.src, a.var, a.scale)
    nd, ns = X.shape[:2]
    lat, lon, land, ebf = cp.grid()
    g = cp.scale_grids(lat, lon, land, ebf)[a.scale]
    rm = cp.region_masks(g["lat"], g["lon"], g["ebf"])[a.region] & g["land"]
    X = X.reshape(nd, ns, -1)[:, :, rm.ravel()]
    Cl = Cl.reshape(nd, ns, -1)[:, :, rm.ravel()]
    leads = [int(x) for x in a.leads.split(",")] if a.leads else ([1, 2, 3, 4, 6] if a.src == "record"
                                                                   else [1, 2, 3, 6, 9, 12, 18])
    group = meta.year.values if a.src == "record" else meta.month.values
    kfr = [float(x) for x in a.kfrac.split(",")]
    phis = [float(x) for x in a.phi.split(",")]
    rows = []
    for L in leads:
        ug = np.unique(group)  # fit on the other years/months; with one group only, in-sample
        rho = {gv: fit_rho(X, Cl, np.flatnonzero((group != gv) | (ug.size == 1)), L) for gv in ug}
        for se in ["DJF", "MAM", "JJA", "SON"]:
            ds = np.flatnonzero(meta.season.values == se)
            acc = {}
            for d in ds:
                r = rho[group[d]]
                for t in range(L, ns):
                    v, c = X[d, t], Cl[d, t]
                    avail = np.isfinite(v) & np.isfinite(c)
                    if avail.sum() < 10:
                        continue
                    an = X[d, t - L] - Cl[d, t - L]
                    fc = np.where(np.isfinite(an), c + r * an, c)  # no image -> fall back to climatology
                    for kf in kfr:
                        K = max(1, int(round(kf * avail.sum())))
                        base = v[choose(c, c, K, 0, avail)].sum()
                        orc = v[choose(v, v, K, 0, avail)].sum()
                        acc.setdefault((kf, "clim", 0.0), []).append(base)
                        acc.setdefault((kf, "oracle", 1.0), []).append(orc)
                        for ph in phis:
                            nf = min(K, max(1, int(round(ph * K)))) if ph > 0 else 0
                            acc.setdefault((kf, "nowcast", ph), []).append(v[choose(c, fc, K, nf, avail)].sum())
                            acc.setdefault((kf, "oracle_flex", ph), []).append(v[choose(c, v, K, nf, avail)].sum())
            for (kf, pol, ph), ys in acc.items():
                rows.append(dict(src=a.src, var=a.var, scale=a.scale, region=a.region, season=se, lead_min=L * step,
                                 kfrac=kf, policy=pol, phi=ph, yield_sum=float(np.sum(ys)), nslots=len(ys),
                                 rho=float(np.mean(list(rho.values())))))
        print(f"  lead {L * step} min done", flush=True)
    df = pd.DataFrame(rows)
    base = df[df.policy == "clim"].set_index(["season", "lead_min", "kfrac"]).yield_sum
    df["gain"] = df.yield_sum / base.reindex(pd.MultiIndex.from_frame(df[["season", "lead_min", "kfrac"]])).values - 1
    tag = f"{a.src}_{a.var}_{a.scale}_{a.region.split(' ')[0].lower()}"
    out = os.path.join(cp.OUT, f"targeting_{tag}.csv")
    df.to_csv(out, index=False)
    fig, axs = plt.subplots(1, len(kfr), figsize=(5 * len(kfr), 4), sharey=True)
    for ax, kf in zip(np.atleast_1d(axs), kfr):
        for ph, ls in zip(phis, ["-", "--", ":"]):
            for se, col in zip(["DJF", "MAM", "JJA", "SON"], ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]):
                d = df[(df.policy == "nowcast") & (df.phi == ph) & (df.kfrac == kf) & (df.season == se)]
                ax.plot(d.lead_min, 100 * d.gain, ls, color=col, marker="o", ms=3,
                        label=f"{se}, {int(100 * ph)}% flexible" if ls == "-" or se == "DJF" else None)
        ax.set_title(f"K = {int(100 * kf)}% of available boxes")
        ax.set_xlabel("lead time of the image (min)")
        ax.axhline(0, color="k", lw=0.5)
    np.atleast_1d(axs)[0].set_ylabel("gain in expected clear soundings\nvs climatological schedule (%)")
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.suptitle(f"Near-real-time targeting, {a.region}, {a.scale}° boxes, {a.var} ({a.src})")
    fig.tight_layout()
    os.makedirs(os.path.join(cp.REPO, "plots/clouds"), exist_ok=True)
    pf = os.path.join(cp.REPO, "plots/clouds", f"targeting_gain_{tag}.png")
    fig.savefig(pf, dpi=130)
    print(f"wrote {out}\nwrote {pf}", flush=True)


if __name__ == "__main__":
    main()
