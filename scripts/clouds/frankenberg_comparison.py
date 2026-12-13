#!/usr/bin/env python
"""Consistency check against Frankenberg et al. (2024, GRL 51, e2024GL108791): Sentinel-2 cloud-free fractions vs ours.

Frankenberg et al. compute, from 10 m Sentinel-2 cloud information, the fraction of 200 m and 2 km footprints that are
completely cloud free, at the Sentinel-2 overpass (~10:30 local solar time), 2018-2021, per 1 deg site
(github.com/cfranken/s2_data: files/S2_<lat>_<lon>.csv with Date, cf_200, cf_2000; downloaded to
results/clouds/frankenberg_s2/). Ours, for the same months and local time window (--lst, default 10-11), forest
(EBF >= 70 %) in each tropical-Americas forest region:
  OCO-3 observed: fraction of single soundings (1x1, ~2 km), 1x2 (~3 km), 2x2 (~4 km) and 3x4 (~7 km) windows that are
                  all A-band clear (windows_inst matchups, nadir mode, Dec 2021 - Sep 2026).
  OCO-3 QF=0:     fraction of single soundings (1x1) with a Lite retrieval and xco2_quality_flag 0 (good quality),
                  which is how Frankenberg et al. count OCO data yields; denominator = good-L1b land soundings.
  ABI coincident: raw ABI at exactly the OCO-3 windows and times (matchup features): centre pixel clear (ACM = 0,
                  ~2 km) and 3x3 all clear (~6 km), from the 1x1 and 3x4 matchups respectively (all years).
  ABI raw:        GOES-16 2022 monthly climatology (abi_clear_footprints.py): fraction of 1-pixel (~2 km) and 3x3-pixel
                  (~6 km) footprints with all pixels ACM = 0 (strict) / <= 1 (lenient) in the LST window.
Different years (2018-21 vs 2021-26 vs 2022) and very different cloud definitions (10 m cloud mask vs a 2 km ABI pixel
vs the OCO-3 A-band retrieval test) are expected to give different absolute values; what should agree is the ordering
of regions and months and the dependence on footprint size.

Outputs: results/clouds/frankenberg_comparison.csv, plots/clouds/frankenberg_comparison.png
"""
from __future__ import annotations

import argparse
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


def region_of(lat, lon):
    out = np.full(len(lat), "", dtype=object)
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        out[(lat >= la0) & (lat < la1) & (lon >= lo0) & (lon < lo1)] = name
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lst", default="10,11", help="local solar time window (h)")
    ap.add_argument("--ebf-min", type=float, default=70.0)
    a = ap.parse_args()
    l0, l1 = map(float, a.lst.split(","))
    lc = xr.open_dataset(os.path.join(REPO, "results/clouds/landcover/mcd12c1_2022_forest.nc"))

    # ---------------- Sentinel-2 (Frankenberg et al.)
    rows = []
    for f in glob.glob(os.path.join(REPO, "results/clouds/frankenberg_s2/S2_*_*.csv")):
        m = re.search(r"S2_(-?[\d.]+)_(-?[\d.]+)\.csv$", f)
        la, lo = float(m.group(1)), float(m.group(2))
        d = pd.read_csv(f, parse_dates=["Date"])
        d["lat"], d["lon"] = la, lo
        rows.append(d)
    S = pd.concat(rows, ignore_index=True)
    sites = S.groupby(["lat", "lon"]).size().reset_index()[["lat", "lon"]]
    # EBF of the 1 deg cell around each site
    sites["ebf"] = [float(lc.ebf.sel(lat=slice(la - 0.5, la + 0.5), lon=slice(lo - 0.5, lo + 0.5)).mean())
                    for la, lo in zip(sites.lat, sites.lon)]
    S = S.merge(sites, on=["lat", "lon"])
    S = S[S.ebf >= a.ebf_min]
    S["region"] = region_of(S.lat.values, S.lon.values)
    S["month"] = S.Date.dt.month
    s2 = S[S.region != ""].groupby(["region", "month"]).agg(s2_cf200=("cf_200", "mean"), s2_cf2000=("cf_2000", "mean"),
                                                            s2_n=("cf_2000", "size"))
    print(f"Sentinel-2: {S[['lat', 'lon']].drop_duplicates().shape[0]} forest sites in regions, "
          f"{S.Date.min():%Y-%m}..{S.Date.max():%Y-%m}", flush=True)

    # ---------------- OCO-3 windows by size
    shapes = {"1x1": "~2 km", "1x2": "~3 km", "2x2": "~4 km", "3x4": "~7 km"}
    oco = []
    for sh in shapes:
        fs = sorted(glob.glob(os.path.join(REPO, f"results/clouds/predictor/windows_inst/windows_{sh}_????-??.parquet")))
        cols = ["lat", "lon", "lst", "month", "glint", "modis_ebf_pct", "n_abp_clear", "day", "inst_acm_c", "inst_all3",
                "n_qf0"]
        W = pd.concat([pd.read_parquet(f, columns=cols + (["n_sound"] if sh != "3x4" else [])) for f in fs],
                      ignore_index=True)
        W = W[(W.glint == 0) & (W.modis_ebf_pct >= a.ebf_min) & W.lst.between(l0, l1)].copy()
        need = W.n_sound if "n_sound" in W else 12
        W["clear"] = (W.n_abp_clear >= need).astype(float)
        W["region"] = region_of(W.lat.values, W.lon.values)
        W["abi_c"] = (W.inst_acm_c == 0).astype(float).where(W.inst_acm_c.notna())
        agg = {f"oco3_{sh}": ("clear", "mean"), f"oco3_{sh}_days": ("day", "nunique")}
        W["qf0"] = (W.n_qf0 >= need).astype(float)
        if sh == "1x1":
            agg["abi_coinc_2km"] = ("abi_c", "mean")
            agg["oco3_qf0_2km"] = ("qf0", "mean")
        if sh == "3x4":
            agg["abi_coinc_6km"] = ("inst_all3", "mean")
        g = W[W.region != ""].groupby(["region", "month"]).agg(**agg)
        oco.append(g)
    O = pd.concat(oco, axis=1)

    # ---------------- ABI 2022 climatology
    abi = []
    for f in sorted(glob.glob(os.path.join(REPO, "results/clouds/abi_20??/abi_clear_goes16_20??-??.nc"))):
        ds = xr.open_dataset(f)
        mon = int(os.path.basename(f)[-5:-3])
        hs = ds.hour.values
        hsel = (hs >= l0) & (hs < l1)
        sub = ds.isel(hour=np.where(hsel)[0]).sum("hour")
        la, lo = np.meshgrid(ds.lat.values, ds.lon.values, indexing="ij")
        ebf = lc.ebf.interp(lat=ds.lat, lon=ds.lon, method="nearest").values
        reg = region_of(la.ravel(), lo.ravel()).reshape(la.shape)
        for k, km in ((1, "2km"), (3, "6km")):
            s = sub.sel(size=k)
            for d in ("strict", "lenient"):
                for r in REGIONS:
                    msk = (reg == r) & (ebf >= a.ebf_min)
                    v = float(s[d].values[msk].sum() / max(s.valid.values[msk].sum(), 1))
                    abi.append(dict(region=r, month=mon, var=f"abi_{km}_{d}", value=v))
    A = pd.DataFrame(abi).pivot_table(index=["region", "month"], columns="var", values="value")

    T = s2.join(O, how="outer").join(A, how="outer").reset_index()
    T.to_csv(os.path.join(REPO, "results/clouds/frankenberg_comparison.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        cols = ["region", "month", "s2_cf200", "s2_cf2000", "oco3_1x1", "oco3_1x2", "oco3_2x2", "oco3_3x4",
                "oco3_qf0_2km", "abi_coinc_2km", "abi_coinc_6km", "abi_2km_strict", "abi_6km_strict", "oco3_1x1_days"]
        print(T[cols].round(3).to_string(index=False))
        print("\nRank correlation across region x month (Spearman):")
        sub = T[cols[2:-1]].dropna()
        print(sub.corr(method="spearman").round(2).to_string())

    # ---------------- figure
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True)
    for ax, r in zip(axes.flat, REGIONS):
        q = T[T.region == r].set_index("month").reindex(range(1, 13))
        ax.plot(q.index, 100 * q.s2_cf2000, "k-o", lw=2, label="Sentinel-2 cf 2 km (Frankenberg)")
        ax.plot(q.index, 100 * q.s2_cf200, "k:", label="Sentinel-2 cf 200 m")
        for sh, c in zip(shapes, ["#08519c", "#3182bd", "#6baed6", "#9ecae1"]):
            ok = q[f"oco3_{sh}_days"] >= 3
            ax.plot(q.index[ok], 100 * q[f"oco3_{sh}"][ok], "-s", color=c, ms=4, label=f"OCO-3 {sh} {shapes[sh]}")
        ok = q["oco3_1x1_days"] >= 3
        ax.plot(q.index[ok], 100 * q.oco3_qf0_2km[ok], "-x", color="#54278f", ms=5, label="OCO-3 single sounding QF=0")
        ax.plot(q.index[ok], 100 * q.abi_coinc_2km[ok], "-D", color="#a63603", ms=4, label="ABI 2 km at OCO-3 (coincident)")
        ax.plot(q.index, 100 * q.abi_2km_strict, "-^", color="#d95f02", ms=4, label="ABI 2 km strict (2022 clim.)")
        ax.plot(q.index, 100 * q.abi_6km_strict, "--^", color="#fdae6b", ms=4, label="ABI 6 km strict (2022 clim.)")
        ax.set(title=r, ylim=(0, None))
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("month")
    for ax in axes[:, 0]:
        ax.set_ylabel("% footprints cloud free")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"Cloud-free fraction at {l0:g}-{l1:g} LST over forest (EBF >= {a.ebf_min:g}%): Sentinel-2 "
                 f"(Frankenberg et al. 2024, 2018-21) vs OCO-3 A-band clear by footprint size vs ABI", fontsize=11)
    fig.tight_layout()
    out = os.path.join(REPO, "plots/clouds/frankenberg_comparison.png")
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
