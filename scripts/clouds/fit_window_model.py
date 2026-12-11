#!/usr/bin/env python
"""Fit and save the final instantaneous-ABI window model (the time-dependent screening model) on all coincident windows.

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


def load_windows(inst_dir):
    files = sorted(glob.glob(os.path.join(inst_dir, "windows_3x4_*.parquet")))
    W = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    W = W[W.inst_all3.notna()].reset_index(drop=True)
    W["cos_sza"] = np.cos(np.radians(W.sza))
    return W, [os.path.basename(f)[12:19] for f in files]


def features_of(W):
    return (["sza", "cos_sza", "lst", "month", "glint", "land_min"]
            + [c for c in W if c.startswith(("modis_", "alb_", "sig_", "inst_")) and c != "inst_dt_min"])


def target_of(W, target):
    ncol = "n_abp_clear" if target.startswith("abp") else "n_clear"
    return (W[ncol] >= int(target[-2:])).astype(int).values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", default="abp12,abp10,clear12,clear10")
    ap.add_argument("--inst-dir", default="results/clouds/predictor/windows_inst")
    ap.add_argument("--out-dir", default="results/clouds/models")
    a = ap.parse_args()
    W, months = load_windows(a.inst_dir)
    feats = features_of(W)
    X = W[feats].astype(np.float32)
    h = hashlib.sha256(pd.util.hash_pandas_object(W[feats + ["n_abp_clear", "n_clear"]], index=False).values).hexdigest()
    os.makedirs(a.out_dir, exist_ok=True)
    for target in a.targets.split(","):
        t0 = time.time()
        y = target_of(W, target)
        m = HistGradientBoostingClassifier(**PARAMS, categorical_features=[feats.index("month")])
        m.fit(X, y)
        meta = dict(target=target, features=feats, months=months, n_windows=int(len(W)), n_days=int(W.day.nunique()),
                    clear_rate=float(y.mean()), params=PARAMS, n_iter=int(m.n_iter_), training_table_sha256=h,
                    sklearn=sklearn.__version__, numpy=np.__version__, python=platform.python_version(),
                    script=os.path.relpath(__file__), fitted=time.strftime("%Y-%m-%d %H:%M:%S"))
        out = os.path.join(a.out_dir, f"window_inst_{target}.joblib")
        joblib.dump(dict(model=m, features=feats, target=target, meta=meta), out)
        json.dump(meta, open(out.replace(".joblib", ".json"), "w"), indent=1)
        print(f"wrote {out}: {len(W):,} windows, clear rate {y.mean():.3f}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
