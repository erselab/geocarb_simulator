#!/usr/bin/env python
"""Is the box-level gap between the ABI models and Sentinel-2 due to ABI's information or to the training target?

The ABI models are trained on OCO-3 labels (QF = 0 / A-band clear) and rank the 0.05 deg boxes of a cell against
the Sentinel-2 clear share with median per-date Spearman rho ~0.6, while a predictor given ideal 0.5 km box summaries
reaches ~0.9 (csplus_ceiling_test.py). Here the SAME ABI inputs the models use (abi_cell_pixels.py --save-features,
columns f_*) are fitted directly to the Sentinel-2 box clear share cf_1x1 with grouped cross-validation:
  ~0.9  -> ABI carries the information; the gap comes from training on OCO-3 labels
  ~0.6  -> the limit is what ABI can see (radiometry, shadows, parallax, sub-0.5 km cloud)
Feature sets: all model inputs; ABI-only (inst_* and c02_*, no MODIS/geometry). Folds: by cell-date (other dates of
the same cell may be in training) and by cell (leave whole cells out, no cell climatology). Same cell-date filter as
csplus_spatial_tests.py (>= 200 boxes with valid >= 0.95, std of cf_1x1 >= 0.05); the ideal-summary rho of
csplus_ceiling_test.py is joined for comparison.

  python scripts/clouds/csplus_abi_feature_test.py
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CS = os.path.join(REPO, "results", "clouds", "csplus")
OUT = os.path.join(CS, "abi_feature_test_2022.csv")


def main():
    s2 = pd.read_csv(os.path.join(CS, "scale_boxes_2022.csv"))
    ab = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(CS, "abi_cell_features_s2dates", "*.csv"))])
    for d in (s2, ab):
        d["lat"] = d.lat.round(3)
        d["lon"] = d.lon.round(3)
    m = s2.merge(ab.drop(columns=["case"]), on=["cell_lat", "cell_lon", "date", "lat", "lon"])
    m = m[m.valid >= 0.95]
    keep = [k for k, g in m.groupby(["cell_lat", "cell_lon", "date"]) if len(g) >= 200 and g.cf_1x1.std() >= 0.05]
    m = m.merge(pd.DataFrame(keep, columns=["cell_lat", "cell_lon", "date"])).reset_index(drop=True)
    print(f"{len(keep)} cell-dates, {len(m):,} boxes, {m.groupby(['cell_lat', 'cell_lon']).ngroups} cells")
    allf = [c for c in m if c.startswith("f_")]
    sets = {"all": allf, "abi": [c for c in allf if c.startswith(("f_inst_", "f_c02_"))]}
    folds = {"by_date": m.groupby(["cell_lat", "cell_lon", "date"]).ngroup(),
             "by_cell": m.groupby(["cell_lat", "cell_lon"]).ngroup()}
    for sname, cols in sets.items():
        for fname, groups in folds.items():
            pred = np.full(len(m), np.nan)
            for tr, te in GroupKFold(5).split(m, groups=groups):
                r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)
                r.fit(m.iloc[tr][cols], m.cf_1x1.iloc[tr])
                pred[te] = r.predict(m.iloc[te][cols])
            m[f"fit_{sname}_{fname}"] = pred
    pc = [c for c in m if c.startswith(("p_", "fit_"))]
    rows = []
    for (la, lo, day), g in m.groupby(["cell_lat", "cell_lon", "date"]):
        r = dict(cell_lat=la, cell_lon=lo, date=day, region="north" if la >= 0 else "south")
        for c in pc:
            r[c] = spearmanr(g[c], g.cf_1x1).statistic
        rows.append(r)
    R = pd.DataFrame(rows)
    ceil = os.path.join(CS, "ceiling_test_2022.csv")
    if os.path.exists(ceil):
        R = R.merge(pd.read_csv(ceil)[["cell_lat", "cell_lon", "date", "pred_summary", "pred_summary+shift"]],
                    on=["cell_lat", "cell_lon", "date"], how="left")
    R.round(4).to_csv(OUT, index=False)
    cols = [c for c in R if c.startswith(("p_", "fit_", "pred_"))]
    print("median per-date Spearman rho vs Sentinel-2 box clear share")
    print(R.groupby("region")[cols].median().round(2).T.to_string())
    print(R[cols].median().round(2).to_string())


if __name__ == "__main__":
    main()
