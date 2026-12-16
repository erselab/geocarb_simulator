#!/usr/bin/env python
"""Sentinel-2 in our own OCO-3 period at the OCO-3 cells: does the clearest month still differ from OCO-3?

Inputs (s2_scl_cloudfree.py): results/clouds/s2_scl/s2_scl_s2forest_2021.csv (Frankenberg's forest sites, 2021) and
s2_scl_both_2022.csv (the same sites plus the 1 deg cells with OCO-3 forest soundings at 10-11 LST in 2022).

1. Calibration, 2021: our SCL-based cf (20 m, 20 km box; whole-cell check in s2_scl_domain_test.py) against Frankenberg's Cloud Score+ cf (10 m, 1 deg cell),
   scene by scene on the same site and date, and as monthly region means.
2. 2022: monthly seasonal cycle by forest region of
     CS+ 2018-21         Frankenberg cf_2000, their sites
     SCL box 2021 / 2022 ours, 20 km box, their sites (period change with one method)
     SCL cell 2022       ours, whole 1 deg cell (cell_both_2022_p*.csv from s2_scl_domain_test.py --sites both),
                         their sites and the OCO-3 cells
     Model 2022          P(A-band clear) and P(QF=0) ~2 km texture models near 10:30 LST every day at the OCO-3 cells
                         (results/clouds/s2_sites from abi_s2_sites.py)
     OCO-3 2022          single soundings at 10-11 LST in the OCO-3 cells, A-band clear and QF=0
   with bootstrap over dates (500 draws) for the clearest month, as in s2_period_check.py.

Outputs: results/clouds/s2_scl_compare.csv, results/clouds/s2_scl_peaks.csv, plots/clouds/s2_scl_compare.png
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from s2_period_check import ALL, EBF_MIN, MIN_SITES, boot, peaks, region_of, site_table, with_all  # noqa: E402
from s2_scl_cloudfree import oco3_cells  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
D = os.path.join(REPO, "results/clouds/s2_scl")
VAR = "cf_2000_all"
SPEC = [  # label, colour, linestyle, marker
    ("CS+ 2018-21, S2 sites", "#000000", "-", None),
    ("CS+ 2021, S2 sites", "#000000", ":", None),
    ("SCL box 2021, S2 sites", "#009E73", ":", None),
    ("SCL box 2022, S2 sites", "#009E73", "--", None),
    ("SCL cell 2022, S2 sites", "#009E73", "-", None),
    ("SCL cell 2022, OCO-3 cells", "#CC79A7", "-", None),
    ("Model A-band clear ~2 km 2022, OCO-3 cells", "#0072B2", "--", None),
    ("Model QF=0 ~2 km 2022, OCO-3 cells", "#D55E00", "--", None),
    ("OCO-3 A-band clear 2022", "#0072B2", "none", "o"),
    ("OCO-3 QF=0 2022", "#D55E00", "none", "s"),
]


def daily_mean(df, value, datecol):
    df = df.assign(month=pd.to_datetime(df[datecol]).dt.month)
    return df.groupby(["region", "month", datecol])[value].mean().rename("v").reset_index().rename(
        columns={datecol: "date"})


def main():
    S = site_table()                                   # Frankenberg forest sites with region
    sreg = dict(zip(zip(S.lat, S.lon), S.region))
    keep_regions = set(S.region)

    A = pd.read_csv(os.path.join(D, "s2_scl_s2forest_2021.csv"))
    B = pd.read_csv(os.path.join(D, "s2_scl_both_2022.csv"))
    Cc = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(D, "cell_both_2022_p*of*.csv")))])
    Cc = Cc[Cc.date != "none"].copy()
    Cc["region"] = region_of(Cc.lat.values, Cc.lon.values)
    Cc = Cc[Cc.region.isin(set(S.region))]
    F = pd.concat([pd.read_csv(f).assign(lat=la, lon=lo) for (la, lo), f in zip(zip(S.lat, S.lon), S.file)])
    F["date"] = F.Date
    F["region"] = [sreg[k] for k in zip(F.lat, F.lon)]

    # ---------------- 1. calibration 2021
    A["region"] = [sreg.get(k, "") for k in zip(A.lat, A.lon)]
    M = A.merge(F[["lat", "lon", "date", "cf_200", "cf_2000"]], on=["lat", "lon", "date"], how="inner")
    print(f"2021 scenes: ours {len(A):,}, matched with Frankenberg {len(M):,}")
    for a, b in (("cf_2000_all", "cf_2000"), ("cf_2000_nocirrus", "cf_2000"), ("cf_200_all", "cf_200")):
        r = M[[a, b]].corr(method="spearman").iloc[0, 1]
        print(f"  scene Spearman {a} vs CS+ {b}: {r:.3f}; means {M[a].mean():.3f} vs {M[b].mean():.3f}; "
              f"both zero {((M[a] < 0.02) & (M[b] < 0.02)).mean():.2f}, ours>=0.02 & CS+<0.02 "
              f"{((M[a] >= 0.02) & (M[b] < 0.02)).mean():.2f}, reverse {((M[a] < 0.02) & (M[b] >= 0.02)).mean():.2f}")
    mm = with_all(M).assign(month=lambda d: pd.to_datetime(d.date).dt.month).groupby(["region", "month"])[
        ["cf_2000_all", "cf_2000"]].mean()
    print("  monthly region-mean Pearson by region:",
          {r: round(float(g.corr().iloc[0, 1]), 2) for r, g in mm.groupby(level=0)})

    # ---------------- 2. seasonal cycles
    C = oco3_cells(2022)
    ocells = set(zip(C.lat, C.lon))
    B["region"] = region_of(B.lat.values, B.lon.values)
    B = B[B.region.isin(keep_regions)]
    Bs = B[[k in sreg for k in zip(B.lat, B.lon)]]
    Bo = B[[k in ocells for k in zip(B.lat, B.lon)]]
    print(f"2022: S2 sites {Bs[['lat','lon']].drop_duplicates().shape[0]}, OCO-3 cells "
          f"{Bo[['lat','lon']].drop_duplicates().shape[0]} (by region: "
          f"{Bo.drop_duplicates(['lat','lon']).region.value_counts().to_dict()})")

    fs = sorted(glob.glob(os.path.join(REPO, "results/clouds/predictor/windows_inst/windows_1x1_2022-??.parquet")))
    W = pd.concat([pd.read_parquet(f, columns=["lat", "lon", "lst", "month", "glint", "modis_ebf_pct", "n_abp_clear",
                                               "n_qf0", "n_sound", "day"]) for f in fs], ignore_index=True)
    W = W[(W.glint == 0) & (W.modis_ebf_pct >= EBF_MIN) & W.lst.between(10, 11)].copy()
    W["region"] = region_of(np.round(W.lat.values), np.round(W.lon.values))
    W = W[W.region.isin(keep_regions)]
    W["abp"] = (W.n_abp_clear >= W.n_sound).astype(float)
    W["qf0"] = (W.n_qf0 >= W.n_sound).astype(float)

    # model and raw ABI near 10:30 LST every day at the same sites (abi_s2_sites.py), 2022, OCO-3 cells
    import xarray as xr
    rows = []
    for f in sorted(glob.glob(os.path.join(REPO, "results/clouds/s2_sites/abi_sites_2022-??.nc"))):
        ds = xr.open_dataset(f)
        df = ds[["p_abp_all_1x1_c02", "p_qf0_all_1x1_c02"]].to_dataframe().reset_index()
        df["lat"] = np.round(ds.site_lat.values[df.site.values]).astype(float)
        df["lon"] = np.round(ds.site_lon.values[df.site.values]).astype(float)
        rows.append(df)
    G = pd.concat(rows)
    G = G[[k in ocells for k in zip(G.lat, G.lon)]].copy()
    G["region"] = region_of(G.lat.values, G.lon.values)
    G = G[G.region.isin(set(S.region))]
    G["date"] = G.date.dt.strftime("%Y-%m-%d")

    series = {
        "Model A-band clear ~2 km 2022, OCO-3 cells": daily_mean(G, "p_abp_all_1x1_c02", "date"),
        "Model QF=0 ~2 km 2022, OCO-3 cells": daily_mean(G, "p_qf0_all_1x1_c02", "date"),
        "CS+ 2018-21, S2 sites": daily_mean(F, "cf_2000", "date"),
        "CS+ 2021, S2 sites": daily_mean(F[F.date.str[:4] == "2021"], "cf_2000", "date"),
        "SCL box 2021, S2 sites": daily_mean(A[A.region != ""], VAR, "date"),
        "SCL box 2022, S2 sites": daily_mean(Bs, VAR, "date"),
        "SCL box 2022, OCO-3 cells": daily_mean(Bo, VAR, "date"),
        "SCL cell 2022, S2 sites": daily_mean(Cc[[k in sreg for k in zip(Cc.lat, Cc.lon)]], "cell_" + VAR, "date"),
        "SCL cell 2022, OCO-3 cells": daily_mean(Cc[[k in ocells for k in zip(Cc.lat, Cc.lon)]], "cell_" + VAR, "date"),
        "OCO-3 A-band clear 2022": W.groupby(["region", "month", "day"]).abp.mean().rename("v").reset_index()
                                    .rename(columns={"day": "date"}),
        "OCO-3 QF=0 2022": W.groupby(["region", "month", "day"]).qf0.mean().rename("v").reset_index()
                            .rename(columns={"day": "date"}),
    }
    tabs, prow = [], []
    for lab, d in series.items():
        d = pd.concat([d, d.assign(region=ALL)], ignore_index=True) if lab.startswith("OCO-3") else with_all(d)
        if not lab.startswith("OCO-3"):        # pooled region: one value per date across all sites
            d = d.groupby(["region", "month", "date"]).v.mean().reset_index()
        t, dr = boot(d, "v")
        t["series"] = lab
        tabs.append(t)
        prow += peaks(dr, lab)
    T = pd.concat(tabs, ignore_index=True)
    T.to_csv(os.path.join(REPO, "results/clouds/s2_scl_compare.csv"), index=False, float_format="%.5g")
    P = pd.DataFrame(prow)
    P.to_csv(os.path.join(REPO, "results/clouds/s2_scl_peaks.csv"), index=False, float_format="%.3g")
    with pd.option_context("display.width", 250):
        for v, h in (("peak_month", "Clearest month"), ("months_p10", "Months clearest in >= 10 % of draws")):
            print(f"\n{h}:\n", P.pivot_table(index="series", columns="region", values=v, aggfunc="first")
                  .to_string())
    plot(T)


def plot(T):
    regions = [ALL] + sorted(r for r in T.region.unique() if r != ALL)
    fig, axs = plt.subplots(2, len(regions), figsize=(4.2 * len(regions), 7.8), sharex=True, squeeze=False)
    for j, r in enumerate(regions):
        for lab, col, ls, mk in SPEC:
            q = T[(T.region == r) & (T.series == lab)].sort_values("month")
            if q.empty:
                continue
            for i, norm in enumerate((1.0, q["mean"].mean())):
                ax = axs[i, j]
                kw = dict(color=col, ls=ls, lw=1.8 if ls != "none" else 0, label=lab)
                if mk:
                    ax.errorbar(q.month, 100 * q["mean"] / norm if i == 0 else q["mean"] / norm,
                                yerr=[(q["mean"] - q.lo) / norm * (100 if i == 0 else 1),
                                      (q.hi - q["mean"]) / norm * (100 if i == 0 else 1)],
                                marker=mk, ms=5, mfc="white", mew=1.4, capsize=2, elinewidth=1, **kw)
                else:
                    ax.plot(q.month, (100 if i == 0 else 1) * q["mean"] / norm, **kw)
        axs[0, j].set_title(r, fontsize=11)
        axs[0, j].set_yscale("log")
        axs[1, j].axhline(1, color="0.7", lw=0.8, zorder=0)
        axs[1, j].set_xticks(range(1, 13)); axs[1, j].set_xticklabels("JFMAMJJASOND")
        for ax in axs[:, j]:
            ax.grid(alpha=0.25, lw=0.6)
    axs[0, 0].set_ylabel("Cloud-free 2 km footprints (%)")
    axs[1, 0].set_ylabel("Relative to annual mean")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Sentinel-2 cloud-free 2 km footprints in our OCO-3 period: Cloud Score+ (Frankenberg et al. 2018-21) "
                 "and L2A SCL (ours, 2021-22) vs OCO-3 at 10-11 LST", fontsize=11)
    fig.tight_layout(rect=(0, 0.11, 1, 0.96))
    out = os.path.join(REPO, "plots/clouds/s2_scl_compare.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
