#!/usr/bin/env python
"""Fit and save the final instantaneous-ABI window model (the time-dependent screening model) on all coincident windows.
--c02 / --met merra2 add the ABI band-2 texture / MERRA-2 inputs exactly as in prototype_window_predictor.py.

Same model and features as prototype_window_predictor.py --features inst (whose day-grouped cross-validation gives
the skill scores), fit once on every matched window in results/clouds/predictor/windows_inst. Saved with joblib
together with the feature order and metadata, so that applications (animation, GeoCarb scan schedules) load this
exact model instead of refitting.

Output: results/clouds/models/window_inst_<target>.joblib (dict: model, features, target, meta) and a .json copy of the
metadata (training months, number of windows and days, clear rate, hyper-parameters, library versions, a hash of the
training table).

Load: d = joblib.load(path); p = d["model"].predict_proba(X[d["features"]].astype("float32"))[:, 1]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

PARAMS = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0,
              random_state=0)


def load_windows(inst_dir, shape="3x4", c02=False):
    files = sorted(glob.glob(os.path.join(inst_dir, f"windows_{shape}_????-??.parquet")))

    def load(f):
        w = pd.read_parquet(f)
        if c02:  # row-aligned band-2 texture sidecar (abi_c02_texture.py), as prototype_window_predictor.py --c02
            c = pd.read_parquet(f.replace(".parquet", "_c02.parquet"))
            assert len(c) == len(w), f"{f}: c02 sidecar has {len(c)} rows, windows {len(w)}"
            w = pd.concat([w, c.drop(columns=["c02_dt_min"])], axis=1)
        return w
    W = pd.concat([load(f) for f in files], ignore_index=True)
    W = W[W.inst_all3.notna()].reset_index(drop=True)
    W["cos_sza"] = np.cos(np.radians(W.sza))
    W["goes19"] = (W.tai93 >= (pd.Timestamp("2025-04-07 15:00") - pd.Timestamp("1993-01-01")).total_seconds()).astype(int)  # GOES-East = GOES-19 from 2025-04-07
    if "n_sound" not in W:
        W["n_sound"] = 12
    return W, [os.path.basename(f)[-15:-8] for f in files]


def features_of(W):
    """Same feature list and order as prototype_window_predictor.py (MERRA-2, then band-2 texture, appended last)."""
    return (["sza", "cos_sza", "lst", "month", "glint", "land_min"]
            + [c for c in W if c.startswith(("modis_", "alb_", "sig_", "inst_")) and c != "inst_dt_min"]
            + (["goes19"] if W.goes19.nunique() > 1 else [])
            + [c for c in W if c.startswith("m2_")] + [c for c in W if c.startswith("c02_")])


LOCAL_INST = {"inst_acm_c", "inst_all3", "inst_all5", "inst_clear_b3", "inst_lclear_b3"}
LOCAL_C02 = {"c02_mean_b7", "c02_std_b7", "c02_mean_b15", "c02_std_b15", "c02_cv_b15", "c02_rng_b15", "c02_max_b15"}


# add-back variants of the local set: one wide-context input restored, to separate cloud proximity from cloud regime
INST_SETS = {"all": None, "local": (), "local_dcloud": ("inst_dcloud",), "local_b21": ("inst_clear_b21",)}


def local_features(feats, add=()):
    """Ablation without neighbourhood cloud context: ABI clear-sky-mask inputs at footprint scale only and band-2
    texture boxes <= 15 pixels (~7.5 km; bright fractions dropped, their baseline is the 31-pixel box).
    add: wide-context inputs to keep anyway (add-back runs)."""
    keep = LOCAL_INST | set(add)
    return [f for f in feats if not (f.startswith("inst_") and f not in keep)
            and not (f.startswith("c02_") and f not in LOCAL_C02)]


def inst_set_features(feats, inst_set):
    return feats if inst_set == "all" else local_features(feats, INST_SETS[inst_set])


def target_of(W, target):
    ncol = {"abp": "n_abp_clear", "qf0": "n_qf0"}.get(target[:3], "n_clear")  # clear* = selected for retrieval
    need = W.n_sound if target.endswith("_all") else int(target[-2:])
    return (W[ncol] >= need).astype(int).values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", default=None, help="default: abp12,abp10,clear12,clear10 for 3x4, else abp_all,clear_all")
    ap.add_argument("--shape", default="3x4", help="window shape (frames x footprints) of the matchup files")
    ap.add_argument("--pure-land", action="store_true",
                    help="cloud-only variant: windows that are 100%% land in every sounding, without land_min and "
                         "modis_water_pct inputs; saved as window_inst_<target>[_<shape>]_pureland")
    ap.add_argument("--inst-set", default="all", choices=list(INST_SETS),
                    help="local: footprint-scale cloud inputs only (local_features); local_dcloud / local_b21 add back "
                         "distance to cloud / the 21-px clear fraction; saved with suffix _<inst-set>")
    ap.add_argument("--c02", action="store_true", help="add ABI band-2 texture inputs (c02_*); saved with suffix _c02")
    ap.add_argument("--met", choices=["none", "merra2"], default="none",
                    help="merra2: add hourly MERRA-2 inputs (m2_*, m2_features.py); saved with suffix _m2")
    ap.add_argument("--inst-dir", default="results/clouds/predictor/windows_inst")
    ap.add_argument("--out-dir", default="results/clouds/models")
    a = ap.parse_args()
    W, months = load_windows(a.inst_dir, a.shape, a.c02)
    if a.met == "merra2":
        from m2_features import add_merra2
        W = add_merra2(W, W.tai93.values)
    if a.pure_land:
        W = W[W.land_min >= 100].reset_index(drop=True)
    a.targets = a.targets or ("abp12,abp10,clear12,clear10" if a.shape == "3x4" else "abp_all,clear_all")
    feats = features_of(W)
    feats = inst_set_features(feats, a.inst_set)
    if a.pure_land:
        feats = [c for c in feats if c not in ("land_min", "modis_water_pct")]
    X = W[feats].astype(np.float32)
    h = hashlib.sha256(pd.util.hash_pandas_object(W[feats + ["n_abp_clear", "n_clear"]], index=False).values).hexdigest()
    os.makedirs(a.out_dir, exist_ok=True)
    for target in a.targets.split(","):
        t0 = time.time()
        y = target_of(W, target)
        m = HistGradientBoostingClassifier(**PARAMS, categorical_features=[feats.index("month")])
        m.fit(X, y)
        meta = dict(target=target, shape=a.shape, pure_land=a.pure_land, c02=a.c02, met=a.met, inst_set=a.inst_set, features=feats, months=months, n_windows=int(len(W)), n_days=int(W.day.nunique()),
                    n_goes19=int(W.goes19.sum()),
                    clear_rate=float(y.mean()), params=PARAMS, n_iter=int(m.n_iter_), training_table_sha256=h,
                    sklearn=sklearn.__version__, numpy=np.__version__, python=platform.python_version(),
                    script=os.path.relpath(__file__), fitted=time.strftime("%Y-%m-%d %H:%M:%S"))
        out = os.path.join(a.out_dir, f"window_inst_{target}" + ("" if a.shape == "3x4" else f"_{a.shape}")
                           + ("_pureland" if a.pure_land else "") + ("_m2" if a.met == "merra2" else "")
                           + ("_c02" if a.c02 else "") + ("" if a.inst_set == "all" else f"_{a.inst_set}") + ".joblib")
        joblib.dump(dict(model=m, features=feats, target=target, meta=meta), out)
        json.dump(meta, open(out.replace(".joblib", ".json"), "w"), indent=1)
        print(f"wrote {out}: {len(W):,} windows, clear rate {y.mean():.3f}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
