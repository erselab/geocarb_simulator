#!/usr/bin/env python
"""Ceiling on box-by-box agreement for a predictor that sees only box summaries of a 0.5 km cloud field.

The ABI _c02 models see sub-pixel cloud through band-2 (0.5 km) texture, but only as summary statistics over square
boxes of 7, 15 and 31 band-2 pixels (abi_c02_texture.py), so below ~3.5 km they know how much cloud there is, not
where the gaps are. This test asks how well ANY predictor built on such summaries could rank the 0.05 deg boxes of a
cell by their Sentinel-2 clear share, using an idealised band 2: the Cloud Score+ cloudy share itself, averaged to
0.5 km (no surface noise, no thin-cloud ambiguity, no parallax, same time), so the result is an upper bound.

Feature sets (all at the box centre):
  summary     mean, std, max, bright fraction (> 0.05), p90 - p10 over 7, 15, 31 px boxes   (the model's information)
  summary+1.5 as summary, plus the same over a 3 px (1.5 km) box                          (finer placement)
  summary+shift  summary computed after shifting the cloud field 2 km in a random direction per date
                 (stand-in for ~5 min of cloud motion or parallax)
For each set a gradient-boosted regressor predicts the box cf_1x1 (5-fold cross-validation grouped by cell-date);
the per-date Spearman rho of the predictions is then compared with the ABI models' rho on the same cell-dates
(same filter as csplus_spatial_tests.py: >= 200 boxes with valid >= 0.95, std of cf_1x1 >= 0.05).

  python scripts/clouds/csplus_ceiling_test.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import csplus_spatial_tests as T  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(REPO, "results", "clouds", "csplus", "cf50")
OUT = os.path.join(REPO, "results", "clouds", "csplus", "ceiling_test_2022.csv")
AGG = 10                    # 50 m -> 0.5 km
BOXES = (7, 15, 31)         # band-2 pixels, as abi_c02_texture.py
SHIFT_KM = 2.0


def coarse(a):
    """50 m cloudy share (uint8 x 200, 255 no data) -> 0.5 km mean cloudy share (NaN where < half has data)."""
    ok = a != 255
    v = np.where(ok, a / 200.0, 0.0)
    n = ok.shape[0] // AGG
    s = v[:n * AGG, :n * AGG].reshape(n, AGG, n, AGG).sum((1, 3))
    c = ok[:n * AGG, :n * AGG].reshape(n, AGG, n, AGG).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c >= AGG * AGG / 2, s / c, np.nan)


def shifted(a, di, dj):
    b = np.full_like(a, 255)
    H, W = a.shape
    b[max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)] = a[max(0, di):H - max(0, -di), max(0, dj):W - max(0, -dj)]
    return b


def feats(F, centres, boxes):
    out = {}
    for b in boxes:
        h = b // 2
        st = []
        for i, j in centres:
            q = F[max(0, i - h):i + h + 1, max(0, j - h):j + h + 1]
            q = q[np.isfinite(q)]
            if q.size < 3:
                st.append([np.nan] * 5)
                continue
            p10, p90 = np.percentile(q, [10, 90])
            st.append([q.mean(), q.std(), q.max(), (q > 0.05).mean(), p90 - p10])
        st = np.array(st)
        for k, name in enumerate(("mean", "std", "max", "bright", "rng")):
            out[f"{name}_{b}"] = st[:, k]
    return out


def main():
    m = T.load(0.95)
    keep = []
    for key, g in m.groupby(["cell_lat", "cell_lon", "date"]):
        if len(g) >= 200 and g.cf_1x1.std() >= 0.05:
            keep.append(key)
    keep = pd.DataFrame(keep, columns=["cell_lat", "cell_lon", "date"])
    m = m.merge(keep)
    print(f"{len(keep)} cell-dates, {len(m):,} boxes")
    rng = np.random.default_rng(0)
    rows = []
    for (la, lo, day), g in m.groupby(["cell_lat", "cell_lon", "date"]):
        z = np.load(os.path.join(SRC, f"{la}_{lo}", f"{day}.npz"))
        a = z["cloudy"]
        res = float(z["dlon"])
        m0 = int(round((lo - float(z["lon0"])) / res))           # cell offset in 50 m pixels
        bi = np.rint((la + 1 - g.lat.values) / 0.05 - 0.5).astype(int)
        bj = np.rint((g.lon.values - lo) / 0.05 - 0.5).astype(int)
        nb = 0.05 / res                                          # 50 m pixels per box
        ci = ((m0 + (bi + 0.5) * nb) / AGG).astype(int)
        cj = ((m0 + (bj + 0.5) * nb) / AGG).astype(int)
        centres = list(zip(ci, cj))
        F = coarse(a)
        f = feats(F, centres, (3,) + BOXES)
        th = rng.uniform(0, 2 * np.pi)
        px = SHIFT_KM * 1000 / (111320 * res)
        Fs = coarse(shifted(a, int(round(px * np.sin(th))), int(round(px * np.cos(th)))))
        fs = feats(Fs, centres, BOXES)
        d = pd.DataFrame({"cell_lat": la, "cell_lon": lo, "date": day, "lat": g.lat.values, "lon": g.lon.values,
                          "cf_1x1": g.cf_1x1.values, "p_qf0": g.p_qf0_all_1x1_c02.values,
                          "p_clear": g.p_clear_all_1x1_c02.values, **f, **{f"s_{k}": v for k, v in fs.items()}})
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    sets = {
        "summary": [f"{s}_{b}" for b in BOXES for s in ("mean", "std", "max", "bright", "rng")],
        "summary+1.5": [f"{s}_{b}" for b in (3,) + BOXES for s in ("mean", "std", "max", "bright", "rng")],
        "summary+shift": [f"s_{s}_{b}" for b in BOXES for s in ("mean", "std", "max", "bright", "rng")],
    }
    groups = D.groupby(["cell_lat", "cell_lon", "date"]).ngroup()
    for name, cols in sets.items():
        pred = np.full(len(D), np.nan)
        for tr, te in GroupKFold(5).split(D, groups=groups):
            r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)
            r.fit(D.iloc[tr][cols], D.cf_1x1.iloc[tr])
            pred[te] = r.predict(D.iloc[te][cols])
        D[f"pred_{name}"] = pred
    res = []
    for (la, lo, day), g in D.groupby(["cell_lat", "cell_lon", "date"]):
        r = dict(cell_lat=la, cell_lon=lo, date=day, region="north" if la >= 0 else "south")
        for c in ["p_qf0", "p_clear"] + [f"pred_{n}" for n in sets]:
            r[c] = spearmanr(g[c], g.cf_1x1).statistic
        res.append(r)
    R = pd.DataFrame(res)
    R.round(4).to_csv(OUT, index=False)
    print("median per-date Spearman rho vs Sentinel-2 box clear share")
    print(R.groupby("region")[["p_clear", "p_qf0"] + [f"pred_{n}" for n in sets]].median().round(2).to_string())
    print(R[["p_clear", "p_qf0"] + [f"pred_{n}" for n in sets]].median().round(2).to_string())


if __name__ == "__main__":
    main()
