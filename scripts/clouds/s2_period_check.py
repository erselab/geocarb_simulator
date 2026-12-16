#!/usr/bin/env python
"""Is the OCO-3 vs Sentinel-2 difference in the clearest month a period effect? (Frankenberg et al. 2024 sites)

Frankenberg et al.'s Sentinel-2 cloud-free fractions cover 2018-21; our OCO-3 training data Dec 2021 - Sep 2026.
This script bridges the two periods with the ABI-based models and raw ABI, evaluated at the same 1 deg Sentinel-2
sites near 10:30 LST every day (abi_s2_sites.py -> results/clouds/s2_sites/abi_sites_YYYY-MM.nc, from 2019-12, the
first GOES-16 clear-sky-mask month on AWS), and gives the sampling uncertainty of each series' clearest month.

Per forest region (EBF >= 70 % in the site's 1 deg cell, regions of plot_tropical_forests_americas) and month:
  S2        Sentinel-2 cf_2000 (fraction of 2 km footprints fully cloud free), 2018-19 and 2020-21 separately
  ABI/model daily site values near 10:30 LST, period A = Dec 2019 - Dec 2021 (Sentinel-2 overlap) and
            period B = Jan 2022 - Nov 2026 (our OCO-3 period): raw ABI ~2 km clear (abi2_clear), model P(A-band clear)
            and P(QF=0) at ~2 km and ~7 km (texture models)
  matched   model and raw ABI on exactly the Sentinel-2 scene dates and sites of Dec 2019 - Dec 2021
  OCO-3     single soundings at 10-11 LST in the 1 deg cells of the same Sentinel-2 forest sites (windows_1x1
            matchups, no glint): A-band clear and QF=0, Dec 2021 - Sep 2026
Regions with fewer than MIN_SITES forest sites are dropped; a pooled "All forest sites" region is added.
Uncertainty: bootstrap over dates (all sites of a region on one date resampled together), 500 draws, within each
region-month; peak-month probability = share of draws in which that month has the highest mean.
Also the clearest month of each single year 2020-2026 from the model and raw ABI.

Outputs: results/clouds/s2_period_check.csv (monthly table), results/clouds/s2_period_peaks.csv (peak months),
plots/clouds/s2_period_check.png
"""
from __future__ import annotations

import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from plot_tropical_forests_americas import REGIONS  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EBF_MIN = 70.0
NB = 500
MIN_SITES = 10        # regions with fewer Sentinel-2 forest sites are left out
ALL = "All forest sites"
RNG = np.random.default_rng(1)
NSITES = {}
MODEL_VARS = {"abi2_clear": "raw ABI ~2 km clear", "p_abp_all_1x1_c02": "model A-band clear ~2 km",
              "p_qf0_all_1x1_c02": "model QF=0 ~2 km", "p_abp12_c02": "model A-band clear ~7 km",
              "p_qf0_all_c02": "model QF=0 ~7 km", "abi6_clear": "raw ABI ~6 km clear"}


def region_of(lat, lon):
    out = np.full(len(lat), "", dtype=object)
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        out[(np.asarray(lat) >= la0) & (np.asarray(lat) < la1) & (np.asarray(lon) >= lo0) & (np.asarray(lon) < lo1)] = name
    return out


def site_table():
    lc = xr.open_dataset(os.path.join(REPO, "results/clouds/landcover/mcd12c1_2022_forest.nc"))
    rows = []
    for f in glob.glob(os.path.join(REPO, "results/clouds/frankenberg_s2/S2_*_*.csv")):
        m = re.search(r"S2_(-?[\d.]+)_(-?[\d.]+)\.csv$", f)
        rows.append((float(m.group(1)), float(m.group(2)), f))
    S = pd.DataFrame(rows, columns=["lat", "lon", "file"])
    S["ebf"] = [float(lc.ebf.sel(lat=slice(la - 0.5, la + 0.5), lon=slice(lo - 0.5, lo + 0.5)).mean())
                for la, lo in zip(S.lat, S.lon)]
    S["region"] = region_of(S.lat.values, S.lon.values)
    S = S[(S.ebf >= EBF_MIN) & (S.region != "")]
    n = S.region.value_counts()
    return S[S.region.isin(n[n >= MIN_SITES].index)].reset_index(drop=True)


def with_all(df):
    """Append a copy of the rows labelled as the pooled region."""
    return pd.concat([df, df.assign(region=ALL)], ignore_index=True)


def boot(daily, value):
    """daily: DataFrame with region, month, date, value (site-mean per date). Returns mean, 5/95 %, draws per cell."""
    out, draws = [], {}
    for (r, m), g in daily.groupby(["region", "month"]):
        v = g[value].to_numpy()
        v = v[np.isfinite(v)]
        if len(v) < 3:
            continue
        b = v[RNG.integers(0, len(v), (NB, len(v)))].mean(1)
        out.append(dict(region=r, month=m, mean=v.mean(), lo=np.percentile(b, 5), hi=np.percentile(b, 95), n_days=len(v)))
        draws[(r, m)] = b
    return pd.DataFrame(out), draws


def peaks(draws, label):
    rows = []
    for r in sorted({k[0] for k in draws}):
        ms = [m for m in range(1, 13) if (r, m) in draws]
        if len(ms) < 6:
            continue
        D = np.column_stack([draws[(r, m)] for m in ms])
        pk = np.array(ms)[D.argmax(1)]
        cnt = pd.Series(pk).value_counts(normalize=True)
        mean_pk = ms[int(np.argmax(D.mean(0)))]
        rows.append(dict(series=label, region=r, peak_month=mean_pk, p_peak=float(cnt.get(mean_pk, 0)),
                         months_p10=",".join(str(m) for m in sorted(cnt[cnt >= 0.1].index)), n_months=len(ms)))
    return rows


def main():
    S = site_table()
    NSITES.update(S.region.value_counts().to_dict(), **{ALL: len(S)})
    print(f"{len(S)} forest sites in regions: " + ", ".join(f"{r} {n}" for r, n in S.region.value_counts().items()))
    tabs, peak_rows = [], []

    # ---------------- Sentinel-2, by half of the record
    s2 = []
    for la, lo, f, r in zip(S.lat, S.lon, S.file, S.region):
        d = pd.read_csv(f, parse_dates=["Date"])
        d["lat"], d["lon"], d["region"] = la, lo, r
        s2.append(d)
    s2 = pd.concat(s2, ignore_index=True)
    s2["month"] = s2.Date.dt.month
    s2_all = with_all(s2)
    for lab, y0, y1 in (("S2 cf_2000 2018-19", 2018, 2019), ("S2 cf_2000 2020-21", 2020, 2021),
                        ("S2 cf_2000 2018-21", 2018, 2021)):
        sub = s2_all[s2_all.Date.dt.year.between(y0, y1)]
        daily = sub.groupby(["region", "month", "Date"]).cf_2000.mean().rename("v").reset_index()
        t, dr = boot(daily, "v")
        t["series"] = lab
        tabs.append(t)
        peak_rows += peaks(dr, lab)

    # ---------------- ABI / model at the sites near 10:30 LST
    fs = sorted(glob.glob(os.path.join(REPO, "results/clouds/s2_sites/abi_sites_????-??.nc")))
    A = xr.open_mfdataset(fs, combine="nested", concat_dim="date").load() if fs else None
    if A is not None:
        key = pd.DataFrame(dict(site=A.site.values, lat=A.site_lat.values, lon=A.site_lon.values))
        key = key.merge(S[["lat", "lon", "region"]], on=["lat", "lon"])
        sub = A.sel(site=key.site.values)
        dates = pd.to_datetime(sub.date.values)
        long = []
        for v in MODEL_VARS:
            if v not in sub:
                continue
            x = pd.DataFrame(sub[v].values, index=dates, columns=key.region.values)
            # site mean per region and date
            m = x.T.groupby(level=0).mean().T
            m[ALL] = x.mean(axis=1)
            m = m.stack().rename(v)
            long.append(m)
        L = pd.concat(long, axis=1).reset_index()
        L.columns = ["date", "region"] + list(L.columns[2:])
        L["month"] = L.date.dt.month
        L["year"] = L.date.dt.year
        perA = (L.date >= "2019-12-01") & (L.date <= "2021-12-31")
        perB = (L.date >= "2022-01-01")
        for v, lab in MODEL_VARS.items():
            if v not in L:
                continue
            for pl, msk in (("2020-21", perA), ("2022-26", perB)):
                t, dr = boot(L[msk].rename(columns={v: "v"})[["region", "month", "date", "v"]], "v")
                t["series"] = f"{lab} {pl}"
                tabs.append(t)
                peak_rows += peaks(dr, f"{lab} {pl}")
            # clearest month of each single year (whole years only)
            for y in range(2020, 2027):
                g = L[L.year == y]
                if g.month.nunique() < 12 and y != 2026:
                    continue
                mm = g.groupby(["region", "month"])[v].mean().unstack()
                for r in mm.index:
                    peak_rows.append(dict(series=f"{lab} year {y}", region=r, peak_month=int(mm.loc[r].idxmax()),
                                          p_peak=np.nan, months_p10="", n_months=int(mm.loc[r].notna().sum())))
        # ---------------- matched to the Sentinel-2 scene dates (Dec 2019 - Dec 2021)
        site_of = {(la, lo): s for s, la, lo in zip(key.site, key.lat, key.lon)}
        s2m = s2[(s2.Date >= "2019-12-01") & (s2.Date <= "2021-12-31")].copy()
        s2m["site"] = [site_of.get((la, lo), -1) for la, lo in zip(s2m.lat, s2m.lon)]
        s2m = s2m[s2m.site >= 0]
        di = pd.Index(pd.to_datetime(A.date.values)).get_indexer(s2m.Date)
        s2m = s2m[di >= 0]
        di = di[di >= 0]
        si = pd.Index(A.site.values).get_indexer(s2m.site)
        for v in ("abi2_clear", "p_abp_all_1x1_c02", "p_qf0_all_1x1_c02"):
            s2m[v] = A[v].values[di, si]
        s2m = s2m[np.isfinite(s2m.p_abp_all_1x1_c02)]
        s2m_all = with_all(s2m)
        for v, lab in (("cf_2000", "S2 cf_2000, matched days"), ("abi2_clear", "raw ABI ~2 km, S2 days"),
                       ("p_abp_all_1x1_c02", "model A-band clear ~2 km, S2 days"),
                       ("p_qf0_all_1x1_c02", "model QF=0 ~2 km, S2 days")):
            daily = s2m_all.groupby(["region", "month", "Date"])[v].mean().rename("v").reset_index()
            t, dr = boot(daily, "v")
            t["series"] = lab
            tabs.append(t)
            peak_rows += peaks(dr, lab)
        c = s2m[["cf_2000", "abi2_clear", "p_abp_all_1x1_c02", "p_qf0_all_1x1_c02"]].corr(method="spearman")
        print(f"matched site-days: {len(s2m):,}; Spearman with S2 cf_2000:",
              {k: round(float(c.loc['cf_2000', k]), 3) for k in c.columns[1:]})

    # ---------------- OCO-3 single soundings at 10-11 LST
    fs = sorted(glob.glob(os.path.join(REPO, "results/clouds/predictor/windows_inst/windows_1x1_????-??.parquet")))
    W = pd.concat([pd.read_parquet(f, columns=["lat", "lon", "lst", "month", "glint", "modis_ebf_pct", "n_abp_clear",
                                               "n_qf0", "n_sound", "day"]) for f in fs], ignore_index=True)
    W = W[(W.glint == 0) & (W.modis_ebf_pct >= EBF_MIN) & W.lst.between(10, 11)].copy()
    cell = dict(zip(zip(S.lat, S.lon), S.region))            # 1 deg cells centred on the Sentinel-2 forest sites
    W["region"] = [cell.get((la, lo), "") for la, lo in zip(np.round(W.lat.values), np.round(W.lon.values))]
    W = with_all(W[W.region != ""])
    W["abp"] = (W.n_abp_clear >= W.n_sound).astype(float)
    W["qf0"] = (W.n_qf0 >= W.n_sound).astype(float)
    for v, lab in (("abp", "OCO-3 A-band clear ~2 km 2022-26"), ("qf0", "OCO-3 QF=0 ~2 km 2022-26")):
        daily = W.groupby(["region", "month", "day"])[v].mean().rename("v").reset_index().rename(columns={"day": "date"})
        t, dr = boot(daily, "v")
        t["series"] = lab
        tabs.append(t)
        peak_rows += peaks(dr, lab)

    T = pd.concat(tabs, ignore_index=True)
    T.to_csv(os.path.join(REPO, "results/clouds/s2_period_check.csv"), index=False, float_format="%.5g")
    P = pd.DataFrame(peak_rows)
    P.to_csv(os.path.join(REPO, "results/clouds/s2_period_peaks.csv"), index=False, float_format="%.3g")
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        q = P[~P.series.str.contains("year")].pivot_table(index="series", columns="region", values="peak_month",
                                                          aggfunc="first")
        print("\nClearest month (mean over the period):\n", q.to_string())
        q = P[~P.series.str.contains("year")].pivot_table(index="series", columns="region", values="months_p10",
                                                          aggfunc="first")
        print("\nMonths that are the clearest in >= 10 % of bootstrap draws:\n", q.to_string())
        q = P[P.series.str.contains("year")].pivot_table(index="series", columns="region", values="peak_month",
                                                         aggfunc="first")
        print("\nClearest month by single year:\n", q.to_string())
    plot(T)


def plot(T):
    regs = [r for r in REGIONS if (T.region == r).any()] + [ALL]
    nc = 2 if len(regs) <= 4 else 3
    fig, axes = plt.subplots(int(np.ceil(len(regs) / nc)), nc, figsize=(6.2 * nc, 4.3 * np.ceil(len(regs) / nc)),
                             sharex=True, squeeze=False)
    # colour = quantity, line style = period; OCO-3 observed = markers with 90 % CI
    spec = [("S2 cf_2000 2018-19", "#000000", "--", None), ("S2 cf_2000 2020-21", "#000000", "-", None),
            ("model A-band clear ~2 km 2020-21", "#0072B2", "--", None),
            ("model A-band clear ~2 km 2022-26", "#0072B2", "-", None),
            ("model QF=0 ~2 km 2020-21", "#D55E00", "--", None), ("model QF=0 ~2 km 2022-26", "#D55E00", "-", None),
            ("OCO-3 A-band clear ~2 km 2022-26", "#0072B2", "none", "o"),
            ("OCO-3 QF=0 ~2 km 2022-26", "#D55E00", "none", "s")]
    for ax in axes.ravel()[len(regs):]:
        ax.set_visible(False)
    for ax, r in zip(axes.ravel(), regs):
        for lab, col, ls, mk in spec:
            g = T[(T.series == lab) & (T.region == r)].sort_values("month")
            if g.empty:
                continue
            if mk:
                ax.errorbar(g.month, 100 * g["mean"], yerr=[100 * (g["mean"] - g.lo), 100 * (g.hi - g["mean"])],
                            ls="none", marker=mk, ms=5, mfc="white", mec=col, ecolor=col, elinewidth=1, capsize=0,
                            label=lab, zorder=4)
            else:
                ax.fill_between(g.month, 100 * g.lo, 100 * g.hi, color=col, alpha=0.08, lw=0)
                ax.plot(g.month, 100 * g["mean"], color=col, ls=ls, lw=2, label=lab)
        ax.set_title(f"{r} ({NSITES.get(r, 0)} sites)", fontsize=11)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels("JFMAMJJASOND")
        ax.grid(True, color="0.92", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("clear / cloud-free fraction near 10:30 LST (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Seasonal cycle at the Frankenberg et al. Sentinel-2 forest sites: Sentinel-2 (2018-19, 2020-21) vs "
                 "ABI models in the Sentinel-2 overlap (2020-21) and the OCO-3 period (2022-26)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    out = os.path.join(REPO, "plots/clouds/s2_period_check.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
