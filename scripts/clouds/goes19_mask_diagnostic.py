#!/usr/bin/env python
"""Why does the GOES-19 ABI clear-sky mask (ACM) flag more cloud over forest than GOES-16?

Uses the 1x1 (single OCO-3 footprint, ~2 km) OCO-3/ABI matchups and their row-aligned band-2 (0.64 um, 0.5 km)
texture sidecars (results/clouds/predictor/windows_inst/windows_1x1_<YYYY-MM>[_c02].parquet). GOES-16 = before
2025-04-07, GOES-19 = after. Only calendar months present for both satellites are used (OCO-3 matchups exist for
Dec 2021-Dec 2024 and Feb-Sep 2026), and GOES-16 statistics are reweighted to the GOES-19 month mix.

Tests (forest = MODIS EBF >= 70 %, and non-forest land, SZA < 70, no glint):
  1. ACM centre-pixel category shares (0 clear, 1 probably clear, 2 probably cloudy, 3 cloudy), overall and for
     soundings OCO-3 calls clear (A-band clear; QF=0): a satellite change that moves truly clear pixels to category
     1 or 2 points to thresholds/confidence, not to real cloud.
  2. Band-2 reflectance (c02_mean_b7, 7x7 0.5 km pixels) of OCO-3 QF=0 scenes: same canopy, so a shift means a
     calibration / spectral-response difference.
  3. P(ACM = clear) against band-2 reflectance: a sideways shift = different threshold or calibration; a steeper
     curve = less noise.
  4. Band-2 texture (c02_std_b7) of OCO-3 QF=0 scenes at matched reflectance: lower on GOES-19 = lower noise.

  python scripts/clouds/goes19_mask_diagnostic.py      # writes results/clouds/goes19_mask/*.csv, plots/clouds/goes19_mask_diagnostic.png
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(REPO, "results/clouds/predictor/windows_inst")
OUT = os.path.join(REPO, "results/clouds/goes19_mask")
PLOT = os.path.join(REPO, "plots/clouds/goes19_mask_diagnostic.png")
SWITCH = pd.Timestamp("2025-04-07")
WCOLS = ["sza", "lst", "modis_ebf_pct", "modis_water_pct", "glint", "tai93", "month", "n_sound", "n_qf0",
         "n_abp_clear", "inst_acm_c", "inst_clear_b3", "inst_all3"]
CCOLS = ["c02_mean_b7", "c02_std_b7", "c02_cv_b15"]
RBINS = np.r_[0:0.30:0.01, 0.30:0.61:0.05]


def load():
    parts = []
    for f in sorted(glob.glob(os.path.join(SRC, "windows_1x1_????-??.parquet"))):
        w = pd.read_parquet(f, columns=WCOLS)
        c = pd.read_parquet(f.replace(".parquet", "_c02.parquet"), columns=CCOLS)
        assert len(c) == len(w), f
        w = pd.concat([w, c], axis=1)
        w = w[(w.sza < 70) & (w.glint == 0) & (w.modis_water_pct < 10) & w.inst_acm_c.notna() & w.c02_mean_b7.notna()]
        t = pd.Timestamp("1993-01-01") + pd.to_timedelta(w.tai93, unit="s")
        w = w.assign(sat=np.where(t >= SWITCH, "G19", "G16"),
                     forest=np.where(w.modis_ebf_pct >= 70, "forest", "non-forest"),
                     qf0=w.n_qf0 >= w.n_sound, abp=w.n_abp_clear >= w.n_sound,
                     acm=w.inst_acm_c.round().astype(int))
        parts.append(w.drop(columns=["tai93", "glint", "modis_water_pct"]))
        print(os.path.basename(f), len(w), flush=True)
    W = pd.concat(parts, ignore_index=True)
    both = set(W[W.sat == "G16"].month) & set(W[W.sat == "G19"].month)
    W = W[W.month.isin(both)].copy()
    # weight GOES-16 rows so its month mix (per forest class) matches GOES-19
    W["w"] = 1.0
    for fc in W.forest.unique():
        g16 = (W.sat == "G16") & (W.forest == fc)
        n16 = W[g16].month.value_counts(normalize=True)
        n19 = W[(W.sat == "G19") & (W.forest == fc)].month.value_counts(normalize=True)
        W.loc[g16, "w"] = W.loc[g16, "month"].map(n19 / n16).fillna(0).values
    print("months used:", sorted(both), "rows:", W.sat.value_counts().to_dict())
    return W


def wmean(x, w):
    return float(np.sum(x * w) / np.sum(w))


def wquant(x, w, q):
    o = np.argsort(x.values)
    cw = np.cumsum(w.values[o]) / w.values.sum()
    return [float(x.values[o][np.searchsorted(cw, qq)]) for qq in q]


def tables(W):
    rows = []
    for (fc, sat), g in W.groupby(["forest", "sat"]):
        for cond, m in [("all", np.ones(len(g), bool)), ("OCO-3 A-band clear", g.abp.values), ("OCO-3 QF=0", g.qf0.values)]:
            h = g[m]
            r = dict(forest=fc, sat=sat, subset=cond, n=len(h), w=float(h.w.sum()),
                     qf0_rate=wmean(h.qf0, h.w), abp_rate=wmean(h.abp, h.w), inst_all3=wmean(h.inst_all3, h.w),
                     inst_clear_b3=wmean(h.inst_clear_b3, h.w))
            for k in range(4):
                r[f"acm{k}"] = wmean(h.acm == k, h.w)
            q = wquant(h.c02_mean_b7, h.w, [0.25, 0.5, 0.75])
            r.update(refl_p25=q[0], refl_p50=q[1], refl_p75=q[2])
            r["std_p50"] = wquant(h.c02_std_b7, h.w, [0.5])[0]
            rows.append(r)
    return pd.DataFrame(rows)


def curves(W):
    rows = []
    W = W.assign(rb=pd.cut(W.c02_mean_b7, RBINS))
    for (fc, sat, rb), g in W.groupby(["forest", "sat", "rb"], observed=True):
        if len(g) < 200:
            continue
        cl = g[g.qf0]
        rows.append(dict(forest=fc, sat=sat, refl=rb.mid, n=len(g), p_acm0=wmean(g.acm == 0, g.w),
                         p_acm01=wmean(g.acm <= 1, g.w), p_qf0=wmean(g.qf0, g.w),
                         std_p50_qf0=wquant(cl.c02_std_b7, cl.w, [0.5])[0] if len(cl) >= 100 else np.nan,
                         std_p50_all=wquant(g.c02_std_b7, g.w, [0.5])[0]))
    return pd.DataFrame(rows)


def figure(T, C):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    col = {"G16": "tab:blue", "G19": "tab:orange"}
    # (a) ACM category shares, forest
    a = ax[0, 0]
    sub = T[T.forest == "forest"]
    labels, x = [], 0
    for cond in ["all", "OCO-3 A-band clear", "OCO-3 QF=0"]:
        for sat in ["G16", "G19"]:
            r = sub[(sub.subset == cond) & (sub.sat == sat)].iloc[0]
            b = 0
            for k, c in zip(range(4), ["#2b8cbe", "#a6bddb", "#fdae6b", "#e6550d"]):
                a.bar(x, r[f"acm{k}"], bottom=b, color=c, label=["clear", "prob. clear", "prob. cloudy", "cloudy"][k] if x == 0 else None)
                b += r[f"acm{k}"]
            labels.append(f"{cond.replace('OCO-3 ', '')}\n{sat}")
            x += 1
        x += 0.5
    a.set_xticks([0, 1, 2.5, 3.5, 5, 6])
    a.set_xticklabels(labels, fontsize=7)
    a.set_ylabel("share of footprints (forest)")
    a.set_title("(a) ACM category at the footprint, by OCO-3 truth", fontsize=9)
    a.legend(fontsize=7, loc="lower right")
    # (b) P(ACM clear) vs reflectance
    a = ax[0, 1]
    for fc, ls in [("forest", "-"), ("non-forest", "--")]:
        for sat in ["G16", "G19"]:
            c = C[(C.forest == fc) & (C.sat == sat)]
            a.plot(c.refl, c.p_acm0, ls, color=col[sat], label=f"{sat} {fc}")
    a.set_xlabel("band-2 reflectance (7x7 0.5 km mean)")
    a.set_ylabel("P(ACM = clear)")
    a.set_title("(b) mask response to brightness", fontsize=9)
    a.legend(fontsize=7)
    # (c) reflectance of QF=0 scenes
    a = ax[1, 0]
    for fc, mk in [("forest", "o"), ("non-forest", "s")]:
        for i, sat in enumerate(["G16", "G19"]):
            r = T[(T.forest == fc) & (T.sat == sat) & (T.subset == "OCO-3 QF=0")].iloc[0]
            xx = (0 if fc == "forest" else 1) + 0.15 * (i - 0.5)
            a.errorbar(xx, r.refl_p50, yerr=[[r.refl_p50 - r.refl_p25], [r.refl_p75 - r.refl_p50]], fmt=mk,
                       color=col[sat], label=sat if fc == "forest" else None, capsize=3)
    a.set_xticks([0, 1])
    a.set_xticklabels(["forest", "non-forest"])
    a.set_ylabel("band-2 reflectance, OCO-3 QF=0 scenes")
    a.set_title("(c) calibration check: clear-scene brightness (median, IQR)", fontsize=9)
    a.legend(fontsize=7)
    # (d) texture of QF=0 scenes vs reflectance
    a = ax[1, 1]
    for fc, ls in [("forest", "-"), ("non-forest", "--")]:
        for sat in ["G16", "G19"]:
            c = C[(C.forest == fc) & (C.sat == sat)]
            a.plot(c.refl, c.std_p50_qf0, ls, color=col[sat], label=f"{sat} {fc}")
    a.set_xlabel("band-2 reflectance")
    a.set_ylabel("median 0.5 km std, OCO-3 QF=0 scenes")
    a.set_title("(d) noise check: texture of clear scenes", fontsize=9)
    a.legend(fontsize=7)
    for a in ax.flat[1:]:
        a.grid(alpha=0.3)
    ax[0, 1].set_xlim(0, 0.4)
    ax[1, 1].set_xlim(0, 0.3)
    fig.suptitle("GOES-16 vs GOES-19 at OCO-3 matchups (same calendar months; GOES-16 reweighted to GOES-19 month mix)", fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOT, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    W = load()
    T = tables(W)
    C = curves(W)
    T.to_csv(os.path.join(OUT, "goes19_mask_tables.csv"), index=False)
    C.to_csv(os.path.join(OUT, "goes19_mask_curves.csv"), index=False)
    figure(T, C)
    pd.set_option("display.width", 250)
    print(T.round(4).to_string())
    print(PLOT)


if __name__ == "__main__":
    main()
