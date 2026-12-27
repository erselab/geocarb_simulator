#!/usr/bin/env python
"""Summaries and figures from cloud_persistence.py lag sums (results/clouds/persistence/stats_<src>_<month>.npz).

For each variable, scale, region, season, local solar hour of the first scan and lag L:
  r          anomaly correlation between t and t+L (diurnal/seasonal climatology removed)
  rho_cv     damped-persistence coefficient fitted on the other years (record) and applied to this one
  skill_cv   1 - MSE(clim(t+L) + rho_cv a(t)) / MSE(clim(t+L)): value of the image at t over climatology alone
  skill_naive 1 - MSE(v(t)) / MSE(clim(t+L)): using the old value as is
  p_cc, p_c  (abi6_clear) P(clear at t+L | clear at t) and P(clear at t+L)
Writes results/clouds/persistence/summary_<src>.csv, efold_<src>.csv, spells_<src>.csv and figures in plots/clouds/.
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

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "results/clouds/persistence")
PLOTS = os.path.join(REPO, "plots/clouds")
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
          9: "SON", 10: "SON", 11: "SON"}
VLABEL = {"p_qf0_all_c02": "P(QF=0), 7 km model", "p_qf0_all_1x1_c02": "P(QF=0), 2 km model",
          "abi6_clear": "ABI 6 km clear", "p_qf0_1km_ext": "P(QF=0), 1 km$^2$ extrapolated"}
TAG = ""


def load(src):
    fs = sorted(glob.glob(os.path.join(OUT, f"stats_{src}_????-??.npz")))
    assert fs, f"no stats for {src}"
    z0 = np.load(fs[0])
    meta = {k: list(z0[k]) for k in ("vars", "scales", "regions", "lst_bins", "lags", "stat_names")}
    meta["step"] = int(z0["step"])
    S, SP = {}, {}
    for f in fs:
        z = np.load(f)
        m = str(z["month"])
        key = (int(m[:4]), SEASON[int(m[5:7])])
        S[key] = S.get(key, 0) + z["stats"]
        SP[key[1]] = SP.get(key[1], 0) + z["spells"]
    return meta, S, SP, len(fs)


def scores(s, s_fit=None):
    """s: (..., nstat) summed lag sums. s_fit: sums used to fit rho (default: s itself)."""
    g = lambda q, k: q[..., k]
    n, a0, a1, a00, a11, a01, dv2, v0, v1, v01 = (g(s, k) for k in range(10))
    sf = s if s_fit is None else s_fit
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = sf[..., 5] / sf[..., 3]
        cov = a01 / n - (a0 / n) * (a1 / n)
        r = cov / np.sqrt((a00 / n - (a0 / n) ** 2) * (a11 / n - (a1 / n) ** 2))
        mse_c = a11 / n
        mse_p = (rho ** 2 * a00 - 2 * rho * a01 + a11) / n
        out = dict(n=n, r=r, rho=rho, skill=1 - mse_p / mse_c, skill_naive=1 - (dv2 / n) / mse_c,
                   p_cc=v01 / v0, p_c=v1 / n, mean=v0 / n)
    return out


def table(meta, S, step):
    years = sorted({y for y, _ in S})
    seasons = ["DJF", "MAM", "JJA", "SON"]
    rows = []
    for se in seasons + ["all"]:
        keys = [(y, s) for (y, s) in S if se in ("all", s)]
        if not keys:
            continue
        tot = sum(S[k] for k in keys)
        # cross-validated rho: fit on the other years, score each year, then pool the MSEs
        cv_num = cv_den = 0
        for y in years:
            ky = [k for k in keys if k[0] == y]
            ko = [k for k in keys if k[0] != y]
            if not ky:
                continue
            sy = sum(S[k] for k in ky)
            so = sum(S[k] for k in ko) if ko else sy
            # pooled over local hours for the CV numbers, per hour separately below
            sy_h, so_h = sy.sum(axis=3), so.sum(axis=3)
            with np.errstate(invalid="ignore", divide="ignore"):
                rho = so_h[..., 5] / so_h[..., 3]
            cv_num = cv_num + (rho ** 2 * sy_h[..., 3] - 2 * rho * sy_h[..., 5] + sy_h[..., 4])
            cv_den = cv_den + sy_h[..., 4]
        sc_all = scores(tot.sum(axis=3))
        with np.errstate(invalid="ignore", divide="ignore"):
            skill_cv = 1 - cv_num / cv_den
        for iv, v in enumerate(meta["vars"]):
            for isc, sc in enumerate(meta["scales"]):
                for ir, rg in enumerate(meta["regions"]):
                    for il, lg in enumerate(meta["lags"]):
                        rows.append(dict(var=v, scale=sc, region=rg, season=se, lst="all",
                                         lag_min=24 * 60 if lg == -1 else lg * step,
                                         **{k: float(q[iv, isc, ir, il]) for k, q in sc_all.items()},
                                         skill_cv=float(skill_cv[iv, isc, ir, il])))
        sc_h = scores(tot)
        for iv, v in enumerate(meta["vars"]):
            for isc, sc in enumerate(meta["scales"]):
                for ir, rg in enumerate(meta["regions"]):
                    for ih, h in enumerate(meta["lst_bins"]):
                        for il, lg in enumerate(meta["lags"]):
                            rows.append(dict(var=v, scale=sc, region=rg, season=se, lst=int(h),
                                             lag_min=24 * 60 if lg == -1 else lg * step,
                                             **{k: float(q[iv, isc, ir, ih, il]) for k, q in sc_h.items()},
                                             skill_cv=np.nan))
    return pd.DataFrame(rows)


def efold(df):
    """Lag (min) at which the anomaly correlation falls to 1/e, by linear interpolation in lag (same-day lags)."""
    rows = []
    d = df[(df.lag_min < 24 * 60)]
    for key, g in d.groupby(["var", "scale", "region", "season", "lst"]):
        g = g.sort_values("lag_min")
        lag, r = np.r_[0, g.lag_min.values], np.r_[1, g.r.values]
        # use the leading run of finite lags: late local hours have no partner scan at long lags
        bad = np.flatnonzero(~np.isfinite(r))
        m = bad[0] if bad.size else r.size
        lag, r = lag[:m], r[:m]
        below = np.flatnonzero(r < 1 / np.e)
        if m < 2:
            e = np.nan
        elif below.size == 0:
            e = np.inf  # still above 1/e at max_lag_min (lower bound)
        else:
            k = below[0]
            e = lag[k - 1] + (lag[k] - lag[k - 1]) * (r[k - 1] - 1 / np.e) / (r[k - 1] - r[k])
        n1 = g.n.values[0] if len(g) else 0
        rows.append(dict(zip(["var", "scale", "region", "season", "lst"], key), efold_min=e,
                         max_lag_min=lag[-1] if m else np.nan,
                         n=int(n1) if np.isfinite(n1) else 0))
    return pd.DataFrame(rows)


def spells_table(meta, SP, step):
    rows = []
    for se, a in SP.items():
        for ir, rg in enumerate(meta["regions"]):
            for ln in range(1, a.shape[1]):
                rows.append(dict(region=rg, season=se, length_min=ln * step, n_closed=int(a[ir, ln, 0]),
                                 n_censored=int(a[ir, ln, 1])))
    return pd.DataFrame(rows)


def fig_skill(df, src, regions, var="p_qf0_all_c02"):
    d = df[(df["var"] == var) & (df.season == "all") & (df.lst == "all") & (df.lag_min < 24 * 60)]
    fig, axs = plt.subplots(2, (len(regions) + 1) // 2, figsize=(4 * ((len(regions) + 1) // 2), 7), sharey=True)
    for ax, rg in zip(axs.ravel(), regions):
        for sc, col in zip(["0.05", "0.25", "1"], ["#1f77b4", "#2ca02c", "#d62728"]):
            g = d[(d.region == rg) & (d.scale == sc)].sort_values("lag_min")
            ax.plot(g.lag_min / 60, g.skill_cv if g.skill_cv.notna().any() else g.skill, "-o", ms=3, color=col,
                    label=f"{sc}° damped persistence")
            ax.plot(g.lag_min / 60, g.skill_naive, ":", color=col)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(rg, fontsize=10)
        ax.set_xlabel("lead time (h)")
        ax.set_ylim(-0.5, 1)
    axs.ravel()[0].set_ylabel("skill over climatology")
    axs.ravel()[0].legend(fontsize=7)
    fig.suptitle(f"{VLABEL[var]}: skill of the latest image at lead L ({src}; dotted: naive persistence)")
    fig.tight_layout()
    out = os.path.join(PLOTS, f"persistence_skill_{src}{TAG}_{var}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def fig_efold_hour(ef, src, regions, var="p_qf0_all_c02", scale="0.25"):
    d = ef[(ef["var"] == var) & (ef.scale == scale) & (ef.lst != "all")]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    for ax, se in zip(axs, ["DJF", "MAM", "JJA", "SON"]):
        for rg in regions:
            g = d[(d.region == rg) & (d.season == se)].copy()
            g["h"] = g.lst.astype(int)
            g = g.sort_values("h")
            fin = np.isfinite(g.efold_min)
            ln, = ax.plot(g.h, g.efold_min.where(fin) / 60, "-o", ms=3, label=rg)
            lb = g[np.isinf(g.efold_min)]  # still above 1/e at the last lag available that day
            ax.plot(lb.h, lb.max_lag_min / 60, "^", mfc="none", color=ln.get_color(), ms=6)
        ax.set_title(se)
        ax.set_xlabel("local solar hour of the image")
    axs[0].set_ylabel("anomaly e-folding time (h)")
    axs[0].plot([], [], "^", mfc="none", color="k", label="lower bound (r > 1/e to end of day)")
    axs[0].legend(fontsize=7)
    fig.suptitle(f"{VLABEL[var]}, {scale}° boxes: how long a departure from climatology lasts ({src})")
    fig.tight_layout()
    out = os.path.join(PLOTS, f"persistence_efold_{src}{TAG}_{var}_{scale}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="record", choices=["record", "10min"])
    ap.add_argument("--out", default=None, help="stats directory (default results/clouds/persistence)")
    ap.add_argument("--tag", default="", help="suffix for figure names, e.g. _1km")
    a = ap.parse_args()
    global OUT, TAG
    OUT = a.out or OUT
    TAG = a.tag
    meta, S, SP, nf = load(a.src)
    df = table(meta, S, meta["step"])
    df.to_csv(os.path.join(OUT, f"summary_{a.src}.csv"), index=False)
    ef = efold(df)
    ef.to_csv(os.path.join(OUT, f"efold_{a.src}.csv"), index=False)
    spells_table(meta, SP, meta["step"]).to_csv(os.path.join(OUT, f"spells_{a.src}.csv"), index=False)
    os.makedirs(PLOTS, exist_ok=True)
    regs = ["All land", "Forest (EBF>=70%)", "Western Amazon", "Eastern Amazon", "Guiana Shield", "Atlantic Forest",
            "Cerrado", "Mesoamerica"]
    for v in meta["vars"]:
        print(fig_skill(df, a.src, regs, v))
    print(fig_efold_hour(ef, a.src, regs[:6], var=meta["vars"][0]))
    print(f"{nf} months; wrote summary_{a.src}.csv, efold_{a.src}.csv, spells_{a.src}.csv")


if __name__ == "__main__":
    main()
