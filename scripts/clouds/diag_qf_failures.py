#!/usr/bin/env python
"""Why do soundings selected for retrieval fail QF=0?  OCO-3 v11r Lite, GeoCarb domain, land only.

Every sounding with a full-physics retrieval in the Lite file was selected by the operational cloud screening, so
the step from "selected" to "QF=0" is the xco2_quality_flag alone. This script asks which of the retrieved or
preprocessor quantities kept in results/clouds/oco3/oco3_lite_<YYYY-MM>.npz separate passes from failures, and how
the failure rate and its apparent causes change with local solar time, region and season.

  1. Pass ranges: for each diagnostic, the 0.5-99.5 percentile range among QF=0 soundings. A failing sounding
     outside a range is "outside" for that diagnostic (a data-driven stand-in for the v11 filter thresholds, most of
     which use variables not kept here: aod_ice, aod_water, ice_height, dpfrac, co2_grad_del, dws, ...).
  2. A gradient-boosted classifier of QF from these diagnostics + geometry (GroupKFold by day), with permutation
     importance: an upper bound on how much of QF the kept diagnostics explain.
  3. Failure rate and outside-shares by local solar hour, for forest regions vs other land, and by season.

Outputs: results/clouds/qf_failure_diag.csv (by hour / region / season), results/clouds/qf_failure_diag.json,
         plots/clouds/qf_failure_diag.png
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from plot_tropical_forests_americas import REGIONS  # noqa: E402

DIAG = ["aod_total", "dp", "dp_abp", "co2_ratio", "h2o_ratio", "albedo_o2a", "albedo_wco2", "albedo_sco2",
        "snr_o2a", "snr_wco2", "snr_sco2"]
GEOM = ["sza", "lst", "month", "lat", "lon", "mode"]
SEASON_OF = {12: 1, 1: 1, 2: 1, 3: 4, 4: 4, 5: 4, 6: 7, 7: 7, 8: 7, 9: 10, 10: 10, 11: 10}
SEASON_NAME = {1: "DJF", 4: "MAM", 7: "JJA", 10: "SON"}


def load():
    cols = ["sounding_id", "lat", "lon", "qf", "mode", "land", "sza"] + DIAG
    parts = []
    for f in sorted(glob.glob(f"{ROOT}/results/clouds/oco3/oco3_lite_*.npz")):
        z = np.load(f)
        d = pd.DataFrame({c: z[c] for c in cols})
        parts.append(d[d.land == 100])
    d = pd.concat(parts, ignore_index=True)
    sid = d.sounding_id.to_numpy()
    ymd = sid // 10**8
    hhmmss = (sid // 100) % 10**6
    utc = hhmmss // 10000 + (hhmmss // 100 % 100) / 60 + (hhmmss % 100) / 3600
    d["day"] = ymd.astype(np.int64)
    d["month"] = (ymd // 100 % 100).astype(int)
    d["season"] = d.month.map(SEASON_OF)
    d["lst"] = (utc + d.lon / 15.0) % 24
    d["fail"] = (d.qf != 0).astype(np.int8)
    d["dp_abs"] = d.dp.abs()
    d["region"] = "other land"
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        d.loc[(d.lat >= la0) & (d.lat < la1) & (d.lon >= lo0) & (d.lon < lo1), "region"] = name
    d["forest_region"] = d.region.isin(["Western Amazon", "Eastern Amazon", "Guiana Shield",
                                        "Chocó / Pacific Colombia"])
    return d


def main():
    d = load()
    print(f"{len(d):,} land soundings with a retrieval, {d.day.nunique()} days, fail rate {d.fail.mean():.3f}",
          flush=True)
    ok = d[d.fail == 0]
    ranges = {v: (float(np.nanpercentile(ok[v], 0.5)), float(np.nanpercentile(ok[v], 99.5))) for v in DIAG}
    for v, (lo, hi) in ranges.items():
        d[f"out_{v}"] = ~d[v].between(lo, hi)
    outc = [f"out_{v}" for v in DIAG]
    d["out_any"] = d[outc].any(axis=1)
    f = d[d.fail == 1]
    out_share = {v: float(f[f"out_{v}"].mean()) for v in DIAG}
    out_share["any"] = float(f.out_any.mean())
    print("share of failures outside the QF=0 range:",
          json.dumps({k: round(x, 3) for k, x in out_share.items()}), flush=True)

    # univariate separation (AUC folded to >= 0.5)
    uni = {}
    for v in DIAG + ["dp_abs", "sza", "lst"]:
        m = d[v].notna()
        a = roc_auc_score(d.fail[m], d[v][m])
        uni[v] = round(max(a, 1 - a), 3)
    print("univariate AUC:", json.dumps(uni), flush=True)

    # multivariate upper bound: diagnostics + geometry vs geometry only, 3M-sounding sample, CV by day
    rng = np.random.default_rng(0)
    s = d.iloc[rng.choice(len(d), size=min(3_000_000, len(d)), replace=False)].reset_index(drop=True)
    res = {}
    for tag, X in [("geometry", GEOM), ("diag+geometry", DIAG + GEOM)]:
        p = np.zeros(len(s))
        for tr, te in GroupKFold(5).split(s, groups=s.day):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                               min_samples_leaf=100, random_state=0)
            m.fit(s.loc[tr, X], s.fail[tr])
            p[te] = m.predict_proba(s.loc[te, X])[:, 1]
        res[tag] = dict(auc=round(roc_auc_score(s.fail, p), 3),
                        brier_skill=round(1 - np.mean((p - s.fail) ** 2) / (s.fail.mean() * (1 - s.fail.mean())), 3))
        print(tag, res[tag], flush=True)
    tr = s.day % 5 != 0
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100,
                                       random_state=0).fit(s.loc[tr, DIAG + GEOM], s.fail[tr])
    te = s[~tr].sample(min(300_000, int((~tr).sum())), random_state=0)
    pi = permutation_importance(m, te[DIAG + GEOM], te.fail, scoring="roc_auc", n_repeats=3, random_state=0,
                                n_jobs=4)
    imp = dict(sorted(((c, round(float(x), 4)) for c, x in zip(DIAG + GEOM, pi.importances_mean)),
                      key=lambda t: -t[1]))
    print("importance (AUC drop):", json.dumps(imp), flush=True)

    # by local hour x forest region, and by season
    d["hour"] = np.floor(d.lst).astype(int)
    agg = {"n": ("fail", "size"), "fail_rate": ("fail", "mean"), "aod_med": ("aod_total", "median")}
    rows = []
    for keys, name in [(["forest_region", "hour"], "hour"), (["forest_region", "season"], "season"),
                       (["region", "season"], "region_season")]:
        g = d.groupby(keys).agg(**agg).reset_index()
        fo = d[d.fail == 1].groupby(keys)[outc + ["out_any"]].mean().reset_index()
        g = g.merge(fo, on=keys, how="left")
        g["table"] = name
        rows.append(g)
    tab = pd.concat(rows, ignore_index=True)
    tab = tab[tab.n >= 500]
    tab.to_csv(f"{ROOT}/results/clouds/qf_failure_diag.csv", index=False)
    json.dump(dict(n=len(d), days=int(d.day.nunique()), fail_rate=float(d.fail.mean()), pass_ranges=ranges,
                   failures_outside=out_share, univariate_auc=uni, cv=res, importance=imp),
              open(f"{ROOT}/results/clouds/qf_failure_diag.json", "w"), indent=1)

    # figure
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    h = tab[tab.table == "hour"]
    for fr, c, lab in [(True, "#1b7837", "Amazon/Guiana/Chocó"), (False, "#762a83", "other land")]:
        q = h[(h.forest_region == fr) & h.hour.between(6, 18)]
        ax[0, 0].plot(q.hour + 0.5, q.fail_rate * 100, "o-", color=c, label=lab)
        ax[0, 1].plot(q.hour + 0.5, q.aod_med, "o-", color=c, label=lab)
    ax[0, 0].set(xlabel="local solar time (h)", ylabel="QF≠0 among selected (%)",
                 title="Failure rate after selection, by local time")
    ax[0, 1].set(xlabel="local solar time (h)", ylabel="median retrieved AOD (all selected)",
                 title="Retrieved total AOD, by local time")
    for a_ in ax[0]:
        a_.legend(frameon=False); a_.grid(alpha=0.3)
    q = h[(h.forest_region == True) & h.hour.between(6, 18)]  # noqa: E712
    for v, c in zip(["aod_total", "dp", "dp_abp", "co2_ratio", "h2o_ratio", "albedo_sco2", "out_any"],
                    plt.cm.tab10.colors):
        ax[1, 0].plot(q.hour + 0.5, q[f"out_{v}" if v != "out_any" else v] * 100, "o-", ms=3, color=c,
                      label="any" if v == "out_any" else v)
    ax[1, 0].set(xlabel="local solar time (h)", ylabel="% of failures outside QF=0 range",
                 title="Amazon/Guiana/Chocó: which diagnostics flag the failures")
    ax[1, 0].legend(fontsize=8, frameon=False, ncol=2); ax[1, 0].grid(alpha=0.3)
    names = list(imp)[:12]
    ax[1, 1].barh(names[::-1], [imp[k] for k in names[::-1]], color="#4292c6")
    ax[1, 1].set(xlabel="AUC drop when shuffled",
                 title=f"QF≠0 from Lite diagnostics: AUC {res['diag+geometry']['auc']} "
                       f"(geometry only {res['geometry']['auc']})")
    fig.suptitle(f"OCO-3 v11r, land soundings selected for retrieval, GeoCarb domain ({len(d)/1e6:.1f}M, "
                 f"{d.day.nunique()} days): overall QF≠0 {d.fail.mean()*100:.1f}%")
    fig.tight_layout()
    fig.savefig(f"{ROOT}/plots/clouds/qf_failure_diag.png", dpi=140)
    print("wrote plots/clouds/qf_failure_diag.png")


if __name__ == "__main__":
    main()
