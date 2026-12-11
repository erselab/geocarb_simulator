#!/usr/bin/env python
"""Prototype: predict whether an OCO-3 land sounding survives cloud prescreening, from MODIS, ABI and geometry.

Target: --target qf0 (default) = a good-L1b land sounding got a Lite retrieval with xco2_quality_flag 0;
--target selected = chosen for full physics (Lite L1b selection flag 0). Older prototype target: prescreen pass = usable (sounding_qual_flag == 0, ABP flag 0/1, IDP converged) and ABP clear
(cloud_flag_abp == 0) and IDP clear (cloud_flag_idp >= 2). This is the cloud part of the Lite xco2_quality_flag
(QF=0); the post-retrieval filters need the Lite files, which are not downloaded yet. --target abp / idp fit the
two tests separately.

Features (all available everywhere GeoCarb looks, so the model can be applied to a GeoCarb scan schedule):
  geometry   solar zenith, local solar time, mode (glint vs nadir), land fraction
  MODIS      MCD12C1 2022 evergreen-broadleaf / all-forest / water percent (0.05 deg);
             MCD43C3 band 2/6/7 black- and white-sky albedo (nearest 8-day sample, 0.05 deg) and their product with
             cos(SZA) as a signal proxy; albedo quality, snow percent
  ABI        GOES-16 clear probability for 2 km and 6 km footprints (strict / lenient) at the sounding's 0.25 deg
             cell, half-hour local time and month. NB: this is a monthly climatology, not the scene at overpass time
             (that needs instantaneous ABI matchups, not yet extracted); the month includes the overpass day, a mild
             leak of 1 day in ~30.
Optional --with-latlon adds latitude/longitude (lets the model learn geography; reported separately).

Validation: grouped 5-fold cross-validation by overpass day (soundings on one overpass share the weather), so no
day is in both training and test. Metrics: ROC AUC, Brier score and log loss against a constant base rate and against
ABI 2 km strict probability used directly; reliability; permutation importance; predicted vs observed pass rate by
forest region, month and local hour.

Outputs: results/clouds/predictor/<tag>_{metrics.json,cv_predictions.parquet,importance.csv,by_group.csv},
plots/clouds/predictor_<tag>.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from plot_tropical_forests_americas import REGIONS  # noqa: E402

SEASON_OF = {12: 1, 1: 1, 2: 1, 3: 4, 4: 4, 5: 4, 6: 7, 7: 7, 8: 7, 9: 10, 10: 10, 11: 10}
SEASON_NAME = {1: "DJF", 4: "MAM", 7: "JJA", 10: "SON"}
ALL_MONTHS = "2021-12,2022-01,2022-02,2022-03,2022-04,2022-05,2022-06,2022-07,2022-08,2022-09,2022-10,2022-11"
LITE_TARGETS = ("selected", "qf0", "qf0_given_selected")


def load_soundings(d, months, land_min, lite=False):
    """Land ND/GL soundings with good L1b. Without lite: also usable ABP/IDP (prescreen targets).
    With lite: joined to the Lite selection flag (sel) and xco2_quality_flag (qf, -1 = no retrieval)."""
    out = []
    for m in months:
        mo = int(m[5:])
        a = np.load(os.path.join(d, "oco3", f"oco3_abp_{m}.npz"))
        df = pd.DataFrame({k: a[k] for k in ("sounding_id", "lat", "lon", "tai93", "sza", "land", "mode", "qual")})
        df["abp"] = a["cloud"]
        ip = os.path.join(d, "oco3", f"oco3_idp_{m}.npz")
        if os.path.exists(ip):
            i = np.load(ip)
            idp = pd.Series(i["cloud"], index=i["sounding_id"])
            df["idp"] = idp[~idp.index.duplicated()].reindex(df.sounding_id.values).fillna(-3).astype(int).values
        elif lite:
            df["idp"] = -3  # IDP not downloaded: not needed for the Lite targets (selection includes IDP screens)
        else:
            raise FileNotFoundError(ip)
        df = df[df["mode"].isin(["ND", "GL"]) & (df.land >= land_min) & (df.sza < 80)]
        if lite:
            L = np.load(os.path.join(d, "oco3", f"oco3_lite_{m}.npz"))
            sel = pd.Series(L["sel_flag"], index=L["sel_sounding_id"])
            sel = sel[~sel.index.duplicated()]
            df["sel"] = sel.reindex(df.sounding_id.values).fillna(-127).astype(int).values
            qf = pd.Series(L["qf"], index=L["sounding_id"])
            df["qf"] = qf[~qf.index.duplicated()].reindex(df.sounding_id.values).fillna(-1).astype(int).values
            df = df[df.sel != -127]  # day not in the Lite files
        df["month"] = mo
        df["ym"] = m
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    utc = pd.Timestamp("1993-01-01", tz="UTC") + pd.to_timedelta(df.tai93 - 10.0, unit="s")
    df["lst"] = np.mod(utc.dt.hour + utc.dt.minute / 60 + utc.dt.second / 3600 + df.lon / 15.0, 24.0)
    df["day"] = (df.tai93 // 86400).astype(int)
    df["date"] = utc.dt.tz_localize(None).dt.normalize()
    df["usable"] = (df.qual == 0) if lite else (df.qual == 0) & (df.abp <= 1) & (df.idp >= 0)
    return df[df.usable].reset_index(drop=True)


def add_modis(df, lc_path, alb_path):
    """MODIS land cover and the nearest-date MCD43C3 albedo; alb_path may be one file or a list covering
    different periods (the nearest sample over all of them is used)."""
    lc = xr.open_dataset(lc_path)
    i = np.clip(((df.lat.values + 90) / 0.05).astype(int), 0, lc.sizes["lat"] - 1)
    j = np.clip(((df.lon.values + 180) / 0.05).astype(int), 0, lc.sizes["lon"] - 1)
    for v in ("ebf", "forest", "water"):
        df[f"modis_{v}_pct"] = lc[v].values[i, j].astype(np.float32)
    als = [xr.open_dataset(f) for f in ([alb_path] if isinstance(alb_path, str) else sorted(alb_path))]
    la, lo = als[0].lat.values, als[0].lon.values
    ai = np.clip(np.round((df.lat.values - la[0]) / 0.05).astype(int), 0, len(la) - 1)
    aj = np.clip(np.round((df.lon.values - lo[0]) / 0.05).astype(int), 0, len(lo) - 1)
    times = np.concatenate([al.time.values for al in als])
    src = [(n, t) for n, al in enumerate(als) for t in range(al.sizes["time"])]
    ud, inv = np.unique(df.date.values, return_inverse=True)
    ti = np.abs(ud[:, None] - times[None, :]).argmin(1)[inv]
    cosz = np.cos(np.radians(df.sza.values))
    for v in ("bsa_b2", "bsa_b6", "bsa_b7", "wsa_b2", "wsa_b6", "wsa_b7", "quality", "snow_pct"):
        vals = np.empty(len(df), np.float32)
        for t in np.unique(ti):
            k = ti == t
            n, tt = src[t]
            vals[k] = als[n][v].isel(time=tt).values[ai[k], aj[k]]
        if v in ("quality", "snow_pct"):
            vals[vals == 255] = np.nan
        df[f"alb_{v}"] = vals
        if v.startswith("bsa"):
            df[f"sig_{v[-2:]}"] = vals * cosz  # albedo x cos(SZA): reflected-signal proxy
    bad = df.alb_quality > 3
    for c in [c for c in df if c.startswith(("alb_bsa", "alb_wsa", "sig_"))]:
        df.loc[bad, c] = np.nan
    return df


def add_abi(df, abi_dir):
    for ym in df.ym.unique():
        f = os.path.join(abi_dir.replace("2022", ym[:4]), f"abi_clear_goes16_{ym}.nc")
        if not os.path.exists(f):  # no monthly ABI climatology for this month (only the coincident features)
            for km in (2, 6):
                for d in ("strict", "lenient"):
                    df.loc[df.ym.values == ym, f"abi{km}_{d}"] = np.nan
            continue
        ds = xr.open_dataset(f)
        la, lo = ds.lat.values, ds.lon.values
        sel = df.ym.values == ym
        ii = np.floor((df.lat.values[sel] - (la[0] - 0.125)) / 0.25).astype(int)
        jj = np.floor((df.lon.values[sel] - (lo[0] - 0.125)) / 0.25).astype(int)
        hb = np.minimum((df.lst.values[sel] * 2).astype(int), 47)
        ok = (ii >= 0) & (ii < len(la)) & (jj >= 0) & (jj < len(lo))
        for k, km in ((1, 2), (3, 6)):
            s = ds.sel(size=k)
            for d in ("strict", "lenient"):
                p = (s[d] / s.valid.where(s.valid > 0)).values
                v = np.full(sel.sum(), np.nan, np.float32)
                v[ok] = p[ii[ok], jj[ok], hb[ok]]
                df.loc[sel, f"abi{km}_{d}"] = v
    return df


def region_of(lat, lon):
    out = np.full(len(lat), "other", dtype=object)
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        out[(lat >= la0) & (lat < la1) & (lon >= lo0) & (lon < lo1)] = name
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="results/clouds")
    ap.add_argument("--months", default=ALL_MONTHS, help="comma list of YYYY-MM")
    ap.add_argument("--land-min", type=float, default=90.0, help="min sounding land fraction (%%)")
    ap.add_argument("--target", default="qf0", choices=["prescreen", "abp", "idp", *LITE_TARGETS],
                    help="qf0: good-L1b sounding has a Lite retrieval with xco2_quality_flag 0; selected: chosen "
                         "for full physics (Lite L1b selection flag 0); qf0_given_selected: QF=0 among selected")
    ap.add_argument("--with-latlon", action="store_true")
    ap.add_argument("--max-train", type=int, default=2_000_000, help="subsample for speed (0 = all)")
    ap.add_argument("--ebf-min", type=float, default=70.0)
    ap.add_argument("--plot-dir", default="plots/clouds")
    a = ap.parse_args()
    t0 = time.time()
    months = a.months.split(",")
    lite = a.target in LITE_TARGETS
    df = load_soundings(a.in_dir, months, a.land_min, lite)
    df = add_modis(df, os.path.join(a.in_dir, "landcover", "mcd12c1_2022_forest.nc"),
                   glob.glob(os.path.join(a.in_dir, "landcover", "mcd43c3_albedo_*.nc")))
    df = add_abi(df, os.path.join(a.in_dir, "abi_2022"))
    if a.target == "qf0_given_selected":
        df = df[df.sel == 0].reset_index(drop=True)
    df["y"] = {"prescreen": lambda: (df.abp == 0) & (df.idp >= 2), "abp": lambda: df.abp == 0,
               "idp": lambda: df.idp >= 2, "selected": lambda: df.sel == 0, "qf0": lambda: df.qf == 0,
               "qf0_given_selected": lambda: df.qf == 0}[a.target]()
    df["y"] = df.y.astype(int)
    df["glint"] = (df["mode"] == "GL").astype(int)
    df["cos_sza"] = np.cos(np.radians(df.sza))
    df["region"] = region_of(df.lat.values, df.lon.values)
    df["season"] = df.month.map(SEASON_OF)
    print(f"{len(df):,} usable land soundings, {df.day.nunique()} days, pass rate {df.y.mean():.3f} "
          f"({time.time() - t0:.0f} s)", flush=True)

    feats = (["sza", "cos_sza", "lst", "month", "glint", "land"]
             + [c for c in df if c.startswith(("modis_", "alb_", "sig_", "abi"))])
    if a.with_latlon:
        feats += ["lat", "lon"]
    tag = f"{a.target}{'_latlon' if a.with_latlon else ''}"
    rng = np.random.default_rng(0)
    if a.max_train and len(df) > a.max_train:
        df = df.iloc[np.sort(rng.choice(len(df), a.max_train, replace=False))].reset_index(drop=True)
    X, y, g = df[feats].astype(np.float32), df.y.values, df.day.values
    pred = np.zeros(len(df))
    imps = []
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, g)):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                           min_samples_leaf=200, l2_regularization=1.0,
                                           categorical_features=[feats.index("month")], early_stopping=True,
                                           validation_fraction=0.1, random_state=k)
        m.fit(X.iloc[tr], y[tr])
        pred[te] = m.predict_proba(X.iloc[te])[:, 1]
        if k == 0:
            sub = rng.choice(te, min(150_000, len(te)), replace=False)
            pi = permutation_importance(m, X.iloc[sub], y[sub], scoring="roc_auc", n_repeats=3,
                                        random_state=0, n_jobs=8)
            imps = pd.DataFrame(dict(feature=feats, auc_drop=pi.importances_mean, sd=pi.importances_std))
        print(f"  fold {k}: {m.n_iter_} trees, test AUC {roc_auc_score(y[te], pred[te]):.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    df["pred"] = pred

    base = np.full(len(df), y.mean())
    abi = df.abi2_strict.fillna(np.nanmean(df.abi2_strict)).clip(1e-4, 1 - 1e-4).values
    met = dict(target=a.target, n=int(len(df)), days=int(df.day.nunique()), pass_rate=float(y.mean()),
               model=dict(auc=roc_auc_score(y, pred), brier=brier_score_loss(y, pred), logloss=log_loss(y, pred)),
               base_rate=dict(auc=0.5, brier=brier_score_loss(y, base), logloss=log_loss(y, base)),
               abi2_strict_direct=dict(auc=roc_auc_score(y, abi), brier=brier_score_loss(y, abi),
                                       logloss=log_loss(y, abi)))
    met["brier_skill_vs_base"] = 1 - met["model"]["brier"] / met["base_rate"]["brier"]
    met["brier_skill_abi_vs_base"] = 1 - met["abi2_strict_direct"]["brier"] / met["base_rate"]["brier"]
    out_dir = os.path.join(a.in_dir, "predictor")
    os.makedirs(out_dir, exist_ok=True)
    json.dump(met, open(os.path.join(out_dir, f"{tag}_metrics.json"), "w"), indent=1, default=float)
    imps = imps.sort_values("auc_drop", ascending=False)
    imps.to_csv(os.path.join(out_dir, f"{tag}_importance.csv"), index=False)
    keep = ["sounding_id", "month", "region", "lst", "modis_ebf_pct", "y", "pred", "abi2_strict"]
    keep += [c for c in ("abp", "idp", "sel", "qf", "sig_b7") if c in df]
    df[keep].to_parquet(os.path.join(out_dir, f"{tag}_cv_predictions.parquet"))
    print(json.dumps(met, indent=1, default=lambda v: round(float(v), 4)))
    print(imps.head(15).round(4).to_string(index=False))

    # aggregate check: does the model get the yield right where it matters?
    forest = df.modis_ebf_pct >= a.ebf_min
    grp = (df[forest].groupby(["region", "season"])
           .agg(n=("y", "size"), days=("day", "nunique"), obs=("y", "mean"), pred=("pred", "mean"),
                abi2=("abi2_strict", "mean")).reset_index())
    grp.to_csv(os.path.join(out_dir, f"{tag}_by_group.csv"), index=False)

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    b = np.digitize(pred, bins) - 1
    cal = pd.DataFrame(dict(b=b, y=y, p=pred)).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.plot(cal.p, cal.y, "o-", color="tab:blue", label="model (out-of-fold)")
    ab = np.digitize(abi, bins) - 1
    cal2 = pd.DataFrame(dict(b=ab, y=y, p=abi)).groupby("b").agg(p=("p", "mean"), y=("y", "mean"))
    ax.plot(cal2.p, cal2.y, "s--", color="0.5", label="ABI 2 km strict, used directly")
    ax.set(xlabel="predicted pass probability", ylabel="observed pass fraction", title="Reliability",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    top = imps.head(15)[::-1]
    ax.barh(top.feature, top.auc_drop, xerr=top.sd, color="tab:blue")
    ax.set(xlabel="drop in AUC when permuted", title="Permutation importance (fold 0)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(alpha=0.3, axis="x")
    ax = axes[2]
    g2 = grp[grp.region != "other"]
    for se, mk in zip(SEASON_NAME, "osD^"):
        q = g2[g2.season == se]
        ax.scatter(100 * q.obs, 100 * q.pred, marker=mk, s=25 + q.days, label=SEASON_NAME[se], alpha=0.8)
    ax.plot([0, 70], [0, 70], "k:", lw=1)
    ax.set(xlabel="observed pass rate (%)", ylabel="predicted (%)", title="Forest region x season (size ~ days)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[3]
    f = df[forest]
    h = f.groupby([f.season, np.floor(f.lst)]).agg(obs=("y", "mean"), pred=("pred", "mean"), n=("y", "size"),
                                                  days=("day", "nunique")).reset_index()
    for se, c in zip(SEASON_NAME, ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]):
        q = h[(h.season == se) & (h.days >= 8)]
        ax.plot(q.lst + 0.5, 100 * q.obs, "o", color=c, mfc="none")
        ax.plot(q.lst + 0.5, 100 * q.pred, "-", color=c, label=SEASON_NAME[se])
    ax.set(xlabel="local solar time (h)", ylabel="pass rate (%)", xlim=(6, 18),
           title="Forest: observed (o) vs predicted (line), ≥8 days")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    mm = met["model"]
    fig.suptitle(f"Prototype predictor of OCO-3 {a.target} pass, land soundings, {months[0]}..{months[-1]} — "
                 f"day-grouped CV: AUC {mm['auc']:.3f}, Brier skill {met['brier_skill_vs_base']:.2f} "
                 f"(ABI 2 km climatology alone: AUC {met['abi2_strict_direct']['auc']:.3f}, "
                 f"skill {met['brier_skill_abi_vs_base']:.2f})", fontsize=10.5)
    fig.tight_layout()
    out = os.path.join(a.plot_dir, f"predictor_{tag}.png")
    fig.savefig(out, dpi=140)
    print("wrote", out, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
