#!/usr/bin/env python
"""Prototype: predict whether a ~7 km OCO-3 area (3 frames x 4 footprints) is cloud-free, as a GeoCarb-footprint
analogue, from MODIS, ABI and geometry.

Why windows and not single soundings: clouds are spatially correlated, so the probability that a 6-7 km area is clear
cannot be built from per-sounding probabilities (averaging overestimates it, assuming independence grossly
underestimates it). Here each sample is one window, so the model predicts the area-level quantity directly.

Windows: the swath of each ND/GL segment is rebuilt from sounding_id and time (scripts/clouds/oco3_clear_contiguity.py)
and tiled into non-overlapping blocks of 3 consecutive frames x 4 adjacent footprints (footprints 1-4 and 5-8), ~6.9 x
6.8 km. A window is kept only if all 12 soundings are present with good L1b (sounding_qual_flag 0), land fraction
>= --land-min, SZA < 80, ABP classified (0/1) and covered by the Lite files.

A sounding is cloud-clear if the A-band preprocessor says clear (cloud_flag_abp 0) and it was selected for
full-physics retrieval (Lite L1b selection_flag_sel 0, i.e. it also passed the IMAP-DOAS ratio screens): the
operational cloud screening, independent of how the retrieval then fares. Targets:
  clear12   all 12 soundings cloud-clear
  clear10   at least 10 of 12 cloud-clear (some tolerance for a small cloudy part of the footprint)
The number of QF=0 retrievals per window is also stored (n_qf0), but not used as the target: retrieval quality depends
on OCO-3's own signal-to-noise and filters and is better handled for GeoCarb with its own retrieval error model.

Features (window means, or min / max where noted): geometry (SZA, local solar time, glint/nadir, month, min land
fraction), MODIS land cover (evergreen broadleaf / forest / water %) and MCD43C3 band 2/6/7 albedo and albedo x cos(SZA)
(mean and min over the window; worst albedo quality), and ABI GOES-16 monthly clear probability for 2 km and 6 km
footprints (strict / lenient) at the window's 0.25 deg cell, half-hour local time and month (a climatology, not the
scene at overpass time).

Validation: grouped 5-fold CV by overpass day. Compared with ABI 6 km strict (for clear12) / lenient (for clear10)
used directly as the probability. Outputs: results/clouds/predictor/window_<target>_*, plots/clouds/predictor_window_<target>.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from oco3_clear_contiguity import swaths  # noqa: E402
from prototype_qf_predictor import (ALL_MONTHS, SEASON_NAME, SEASON_OF, add_abi, add_modis,  # noqa: E402
                                    load_soundings, region_of)

MEAN_COLS = ["lat", "lon", "sza", "lst", "modis_ebf_pct", "modis_forest_pct", "modis_water_pct",
             "alb_bsa_b2", "alb_bsa_b6", "alb_bsa_b7", "alb_wsa_b7", "sig_b2", "sig_b6", "sig_b7", "alb_snow_pct",
             "abi2_strict", "abi2_lenient", "abi6_strict", "abi6_lenient"]
MIN_COLS = ["land", "sig_b7", "sig_b6", "alb_bsa_b7"]
MAX_COLS = ["alb_quality"]


def pack_flexible(clear_win, ok_win):
    """Greedy count of non-overlapping all-clear 3x4 windows when placement is free.

    clear_win, ok_win: (nf - 2, 5) booleans for the window starting at frame f, footprint c. Frames are scanned in
    order and, within a frame, footprint offsets left to right; a window is taken if it is all-clear and does not
    overlap one already taken. Near-optimal for a strip only 8 footprints wide."""
    nf = clear_win.shape[0] + 2
    occ = np.zeros((nf + 3, 8), bool)
    taken = []
    for f in np.where(clear_win.any(1))[0]:
        for c in np.where(clear_win[f])[0]:
            if not occ[f:f + 3, c:c + 4].any():
                occ[f:f + 3, c:c + 4] = True
                taken.append((f, c))
    return taken


def windows_of(df, sliding=False, packing=None, shape=(3, 4)):
    """shape = (frames, footprints) windows (default 3 x 4) with all soundings present; one row per window.
    Footprints per window must divide 8 (1, 2, 4, 8). n_sound = frames x footprints.

    sliding=False: non-overlapping fixed grid (frames 3k..3k+2, footprints 1-4 / 5-8), an unbiased sample of
    'is a footprint at a given place clear'. sliding=True: every frame and footprint offset (overlapping, ~7x more,
    strongly correlated samples). If packing is a list, per segment it gets the clear windows of the fixed grid and of
    free (greedy) placement, for the gain from flexible footprint placement."""
    from numpy.lib.stride_tricks import sliding_window_view
    out = []
    for seg, fi in swaths(df):
        fa, fc = shape
        nf = (fi.max() + 1) if sliding else (fi.max() + 1) // fa * fa
        if nf < fa:
            continue
        k = fi < nf
        seg, fi = seg[k], fi[k]
        fp = (seg.sounding_id.values % 10) - 1
        nb = nf // fa

        def full(v, fill=np.nan, dtype=float):
            g = np.full((nf, 8), fill, dtype)
            g[fi, fp] = v
            return g

        def grid(v, fill=np.nan, dtype=float):
            g = full(v, fill, dtype)
            if sliding:
                return sliding_window_view(g, (fa, fc)).reshape(-1, fa * fc)  # (window, n), start (f, c) row-major
            return (g[:nb * fa].reshape(nb, fa, 8 // fc, fc).transpose(0, 2, 1, 3)
                    .reshape(nb * (8 // fc), fa * fc))

        if packing is not None and shape == (3, 4):
            P = full(np.ones(len(seg), bool), False, bool)
            C = full(seg.cclear.values, False, bool)
            okw = sliding_window_view(P, (3, 4)).all((2, 3))
            clw = sliding_window_view(C, (3, 4)).all((2, 3)) & okw
            LA, LO = full(seg.lat.values), full(seg.lon.values)
            day, mon = int(seg.day.iloc[0]), int(seg.month.iloc[0])
            fixed = [(f, c) for f in range(0, nf - 2, 3) for c in (0, 4) if clw[f, c]]
            fixed_ok = [(f, c) for f in range(0, nf - 2, 3) for c in (0, 4) if okw[f, c]]
            for kind, lst in (("fixed_clear", fixed), ("fixed_ok", fixed_ok), ("flex_clear", pack_flexible(clw, okw))):
                for f, c in lst:
                    packing.append((kind, np.nanmean(LA[f:f + 3, c:c + 4]), np.nanmean(LO[f:f + 3, c:c + 4]), day, mon))

        present = grid(np.ones(len(seg), bool), False, bool).all(1)
        if not present.any():
            continue
        rec = {}
        for c in MEAN_COLS:
            rec[c] = np.nanmean(grid(seg[c].values)[present], 1)
        for c in MIN_COLS:
            rec[f"{c}_min"] = np.nanmin(grid(seg[c].values)[present], 1)
        for c in MAX_COLS:
            rec[f"{c}_max"] = np.nanmax(grid(seg[c].values)[present], 1)
        rec["n_clear"] = grid(seg.cclear.values.astype(float))[present].sum(1).astype(int)
        rec["n_qf0"] = grid((seg.qf.values == 0).astype(float))[present].sum(1).astype(int)
        rec["n_abp_clear"] = grid((seg.abp.values == 0).astype(float))[present].sum(1).astype(int)
        rec["n_sel"] = grid((seg.sel.values == 0).astype(float))[present].sum(1).astype(int)
        rec["tai93"] = np.nanmean(grid(seg.tai93.values)[present], 1)
        rec["sounding_id0"] = grid(seg.sounding_id.values.astype(float))[present][:, 0].astype(np.int64)
        rec["day"] = grid(seg.day.values.astype(float))[present][:, 0].astype(int)
        rec["month"] = grid(seg.month.values.astype(float))[present][:, 0].astype(int)
        rec["glint"] = grid((seg["mode"].values == "GL").astype(float))[present][:, 0].astype(int)
        rec["n_sound"] = np.full(present.sum(), fa * fc, np.int8)
        out.append(pd.DataFrame(rec))
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="results/clouds")
    ap.add_argument("--months", default=ALL_MONTHS)
    ap.add_argument("--land-min", type=float, default=90.0)
    ap.add_argument("--shape", default="3x4", help="window shape of the --inst-dir files (frames x footprints)")
    ap.add_argument("--pure-land", action="store_true",
                    help="cloud-only variant: train on windows whose soundings are all 100%% land and drop the land / "
                         "water inputs (land_min, modis_water_pct), so surface water is handled separately")
    ap.add_argument("--target", default="clear12", choices=["clear12", "clear10", "abp12", "abp10", "abp_all", "clear_all", "qf0_all"],
                    help="clear*: A-band clear AND selected for retrieval (operational screening, includes the "
                         "IMAP-DOAS ratio tests); abp*: A-band clear only (cloud-only); 12 = all, 10 = >= 10 of 12; "
                         "*_all: every sounding of the window (any --shape); qf0_all: every sounding has a Lite "
                         "retrieval with xco2_quality_flag 0. Nested: A-band clear >= selected (= clear*) >= QF=0")
    ap.add_argument("--ebf-min", type=float, default=70.0)
    ap.add_argument("--plot-dir", default="plots/clouds")
    ap.add_argument("--sliding", action="store_true", help="train on overlapping windows at every offset")
    ap.add_argument("--inst-dir", default="", help="use the coincident-ABI window files of oco3_abi_matchups.py "
                    "(results/clouds/predictor/windows_inst) instead of building windows")
    ap.add_argument("--features", default="clim", choices=["clim", "inst", "both"],
                    help="ABI inputs: monthly climatology, coincident scan (inst_*), or both")
    ap.add_argument("--inst-set", default="all", choices=["all", "local", "local_dcloud", "local_b21"],
                    help="local: ablation without neighbourhood context -- ABI clear-sky-mask inputs at footprint scale "
                         "only (centre pixel, 3x3 fractions, 3x3 / 5x5 all clear) and band-2 texture boxes <= 15 px "
                         "(~7.5 km), no bright fractions; tag _local. local_dcloud / local_b21 add back distance to "
                         "cloud / the 21-px clear fraction (tags _local_dcloud / _local_b21)")
    ap.add_argument("--c02", action="store_true",
                    help="add ABI band-2 0.5 km texture inputs (c02_*, windows_<shape>_<month>_c02.parquet)")
    ap.add_argument("--met", default="none", choices=["none", "merra2"],
                    help="add hourly MERRA-2 aerosol / cloud / meteorology inputs (m2_*, scripts/clouds/m2_features.py)")
    a = ap.parse_args()
    t0 = time.time()
    out_dir = os.path.join(a.in_dir, "predictor")
    os.makedirs(out_dir, exist_ok=True)
    stag = "_sliding" if a.sliding else ""
    cache = os.path.join(out_dir, f"windows_3x4{stag}_land{a.land_min:.0f}.parquet")
    pack_file = os.path.join(out_dir, f"windows_3x4_packing_land{a.land_min:.0f}.parquet")
    if a.inst_dir:
        def load_month(f):
            w = pd.read_parquet(f)
            if a.c02:  # row-aligned band-2 texture sidecar (abi_c02_texture.py)
                c = pd.read_parquet(f.replace(".parquet", "_c02.parquet"))
                assert len(c) == len(w), f"{f}: c02 sidecar has {len(c)} rows, windows {len(w)}"
                w = pd.concat([w, c.drop(columns=["c02_dt_min"])], axis=1)
            return w
        W = pd.concat([load_month(f) for f in sorted(glob.glob(os.path.join(a.inst_dir,
                                                                           f"windows_{a.shape}_????-??.parquet")))],
                      ignore_index=True)
        n0 = len(W)
        W = W[W.inst_all3.notna()].reset_index(drop=True)
        if a.pure_land:
            W = W[W.land_min >= 100].reset_index(drop=True)
        W["goes19"] = (W.tai93 >= (pd.Timestamp("2025-04-07 15:00") - pd.Timestamp("1993-01-01")).total_seconds()).astype(int)  # GOES-East = GOES-19 from 2025-04-07
        print(f"{len(W):,} of {n0:,} windows have a coincident ABI scan ({W.goes19.sum():,} GOES-19)", flush=True)
        stag = "_inst" + ("" if a.shape == "3x4" else f"_{a.shape}")
    elif os.path.exists(cache):
        W = pd.read_parquet(cache)
    else:
        parts, packing = [], []
        for m in a.months.split(","):
            df = load_soundings(a.in_dir, [m], a.land_min, lite=True)
            df = df[df.abp <= 1].reset_index(drop=True)
            df["cclear"] = (df.abp == 0) & (df.sel == 0)
            df = add_modis(df, os.path.join(a.in_dir, "landcover", "mcd12c1_2022_forest.nc"),
                           glob.glob(os.path.join(a.in_dir, "landcover", "mcd43c3_albedo_*.nc")))
            df = add_abi(df, os.path.join(a.in_dir, "abi_2022"))
            w = windows_of(df, a.sliding, packing if a.sliding else None)
            print(f"{m}: {len(df):,} soundings -> {len(w):,} windows, all-clear {np.mean(w.n_clear == 12):.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
            parts.append(w)
        W = pd.concat(parts, ignore_index=True)
        W.to_parquet(cache)
        if a.sliding:
            pd.DataFrame(packing, columns=["kind", "lat", "lon", "day", "month"]).to_parquet(pack_file)
    if a.met == "merra2":
        from m2_features import add_merra2
        W = add_merra2(W, W.tai93.values)
    W["season"] = W.month.map(SEASON_OF)
    W["region"] = region_of(W.lat.values, W.lon.values)
    W["cos_sza"] = np.cos(np.radians(W.sza))
    ncol = {"abp": "n_abp_clear", "qf0": "n_qf0"}.get(a.target[:3], "n_clear")
    nsound = W["n_sound"] if "n_sound" in W else 12
    W["y"] = (W[ncol] >= (nsound if a.target.endswith("_all") else int(a.target[-2:]))).astype(int)
    print(f"{len(W):,} windows, {W.day.nunique()} days, {a.target} rate {W.y.mean():.3f}", flush=True)

    abi_pref = {"clim": ("abi",), "inst": ("inst_",), "both": ("abi", "inst_")}[a.features]
    feats = (["sza", "cos_sza", "lst", "month", "glint", "land_min"]
             + [c for c in W if c.startswith(("modis_", "alb_", "sig_") + abi_pref) and c != "inst_dt_min"]
             + (["goes19"] if "goes19" in W and W.goes19.nunique() > 1 else []))
    if a.met == "merra2":
        feats += [c for c in W if c.startswith("m2_")]
    if a.c02:
        feats += [c for c in W if c.startswith("c02_")]
    stag += "" if a.features == "clim" else f"_{a.features}"
    stag += "_g16g19" if "goes19" in feats else ""
    stag += "_m2" if a.met == "merra2" else ""
    stag += "_c02" if a.c02 else ""
    if a.inst_set != "all":
        from fit_window_model import inst_set_features
        feats = inst_set_features(feats, a.inst_set)
        stag += f"_{a.inst_set}"
    if a.pure_land:
        feats = [c for c in feats if c not in ("land_min", "modis_water_pct")]
        stag += "_pureland"
    X, y, g = W[feats].astype(np.float32), W.y.values, W.day.values
    pred = np.zeros(len(W))
    rng = np.random.default_rng(0)
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, g)):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100,
                                           l2_regularization=1.0, categorical_features=[feats.index("month")],
                                           early_stopping=True, validation_fraction=0.1, random_state=k)
        m.fit(X.iloc[tr], y[tr])
        pred[te] = m.predict_proba(X.iloc[te])[:, 1]
        if k == 0:
            sub = rng.choice(te, min(100_000, len(te)), replace=False)
            pi = permutation_importance(m, X.iloc[sub], y[sub], scoring="roc_auc", n_repeats=3, random_state=0,
                                        n_jobs=8)
            imps = pd.DataFrame(dict(feature=feats, auc_drop=pi.importances_mean, sd=pi.importances_std))
        print(f"  fold {k}: {m.n_iter_} trees, test AUC {roc_auc_score(y[te], pred[te]):.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    W["pred"] = pred
    abicol = "abi6_strict" if a.target.endswith("12") else "abi6_lenient"
    if "inst_all3" in W and a.features != "clim":
        abicol = "inst_clear_b3" if a.target.endswith("10") else "inst_all3"
    abi = W[abicol].fillna(W[abicol].mean()).clip(1e-4, 1 - 1e-4).values
    base = np.full(len(W), y.mean())

    def scores(p):
        return dict(auc=roc_auc_score(y, p), brier=brier_score_loss(y, p), logloss=log_loss(y, p))

    met = dict(target=a.target, n=int(len(W)), days=int(W.day.nunique()), rate=float(y.mean()), model=scores(pred),
               base_rate=scores(base), **{f"{abicol}_direct": scores(abi)})
    met["brier_skill_vs_base"] = 1 - met["model"]["brier"] / met["base_rate"]["brier"]
    if "goes19" in W and W.goes19.nunique() > 1:
        for sat, msk in (("goes16", W.goes19.values == 0), ("goes19", W.goes19.values == 1)):
            ys, ps = y[msk], pred[msk]
            met[sat] = dict(n=int(msk.sum()), days=int(W.day[msk].nunique()), auc=roc_auc_score(ys, ps),
                            brier_skill=1 - brier_score_loss(ys, ps) / brier_score_loss(ys, np.full(len(ys), ys.mean())),
                            obs=float(ys.mean()), pred=float(ps.mean()))
    met[f"brier_skill_{abicol}_vs_base"] = 1 - met[f"{abicol}_direct"]["brier"] / met["base_rate"]["brier"]
    forest = W.modis_ebf_pct >= a.ebf_min
    yf = y[forest]
    if 0 < yf.mean() < 1:
        met["forest"] = dict(n=int(forest.sum()), rate=float(yf.mean()), auc=roc_auc_score(yf, pred[forest]),
                             auc_abi=roc_auc_score(yf, abi[forest]),
                             brier_skill=1 - brier_score_loss(yf, pred[forest]) / brier_score_loss(yf, np.full(len(yf), yf.mean())))
    tag = f"window{stag}_{a.target}"
    json.dump(met, open(os.path.join(out_dir, f"{tag}_metrics.json"), "w"), indent=1, default=float)
    imps = imps.sort_values("auc_drop", ascending=False)
    imps.to_csv(os.path.join(out_dir, f"{tag}_importance.csv"), index=False)
    keep = [c for c in ("lat", "lon", "lst", "sza", "day", "month", "season", "region", "modis_ebf_pct", "tai93",
                        "n_clear", "n_qf0", "n_abp_clear", "n_sel", "y", "pred", abicol) if c in W]
    W[keep].to_parquet(os.path.join(out_dir, f"{tag}_cv_predictions.parquet"))
    print(json.dumps(met, indent=1, default=lambda v: round(float(v), 4)))
    print(imps.head(15).round(4).to_string(index=False))

    grp = (W[forest].groupby(["region", "season"])
           .agg(n=("y", "size"), days=("day", "nunique"), obs=("y", "mean"), pred=("pred", "mean"),
                abi=(abicol, "mean"), qf0_all12=("n_qf0", lambda s: (s == 12).mean()),
                qf0_frac=("n_qf0", lambda s: s.mean() / 12)).reset_index())
    grp.to_csv(os.path.join(out_dir, f"{tag}_by_group.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(grp[grp.region != "other"].round(3).to_string(index=False))

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    for p, lab, sty in ((pred, "model (out-of-fold)", "o-"), (abi, f"ABI {abicol.replace('abi6_', '6 km ')}, direct", "s--")):
        cal = pd.DataFrame(dict(b=np.digitize(p, bins), y=y, p=p)).groupby("b").agg(p=("p", "mean"), y=("y", "mean"),
                                                                                  n=("y", "size"))
        cal = cal[cal.n >= 50]
        ax.plot(cal.p, cal.y, sty, label=lab)
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlabel="predicted probability", ylabel="observed fraction", title="Reliability", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    top = imps.head(15)[::-1]
    ax.barh(top.feature, top.auc_drop, xerr=top.sd, color="tab:blue")
    ax.set(xlabel="drop in AUC when permuted", title="Permutation importance (fold 0)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(alpha=0.3, axis="x")
    ax = axes[2]
    g2 = grp[(grp.region != "other") & (grp.days >= 8)]
    for se, mk in zip(SEASON_NAME, "osD^"):
        q = g2[g2.season == se]
        ax.scatter(100 * q.obs, 100 * q.pred, marker=mk, s=25 + q.days, label=f"{SEASON_NAME[se]} model", alpha=0.8)
        ax.scatter(100 * q.obs, 100 * q.abi, marker=mk, s=25 + q.days, facecolor="none", edgecolor="0.4")
    lim = max(10, 100 * g2[["obs", "pred", "abi"]].values.max() * 1.1)
    ax.plot([0, lim], [0, lim], "k:", lw=1)
    ax.set(xlabel="observed OCO-3 (%)", ylabel="predicted (%)", xlim=(0, lim), ylim=(0, lim),
           title="Forest region x season (open: ABI direct)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[3]
    f = W[forest]
    h = f.groupby([f.season, np.floor(f.lst)]).agg(obs=("y", "mean"), pred=("pred", "mean"), abi=(abicol, "mean"),
                                                  days=("day", "nunique")).reset_index()
    for se, c in zip(SEASON_NAME, ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]):
        q = h[(h.season == se) & (h.days >= 8)]
        ax.plot(q.lst + 0.5, 100 * q.obs, "o", color=c, mfc="none")
        ax.plot(q.lst + 0.5, 100 * q.pred, "-", color=c, label=SEASON_NAME[se])
        ax.plot(q.lst + 0.5, 100 * q.abi, ":", color=c)
    ax.set(xlabel="local solar time (h)", ylabel="%", xlim=(6, 18),
           title="Forest: OCO-3 (o), model (—), ABI (···); ≥8 days")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    mm = met["model"]
    desc = ("all 12" if a.target.endswith("12") else "≥10 of 12") + (" soundings A-band clear" if a.target.startswith("abp")
            else " soundings A-band clear and selected")
    fig.suptitle(f"OCO-3 3x4 window (~7 km) {desc}, land, {W.day.nunique()} overpass days — day-grouped CV: "
                 f"AUC {mm['auc']:.3f}, Brier skill {met['brier_skill_vs_base']:.2f} (ABI {abicol} direct: AUC "
                 f"{met[f'{abicol}_direct']['auc']:.3f}, skill {met[f'brier_skill_{abicol}_vs_base']:.2f})",
                 fontsize=10.5)
    fig.tight_layout()
    out = os.path.join(a.plot_dir, f"predictor_{tag}.png")
    fig.savefig(out, dpi=140)
    print("wrote", out, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
