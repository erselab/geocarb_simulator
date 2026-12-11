#!/usr/bin/env python
"""Summarise the gridded GeoCarb clear-scene / SNR runs (geocarb_clear_snr_grid.py) by season and time of day.

All quantities are per footprint-scan, i.e. as if GeoCarb could look at every land footprint at every 10-min ABI scan:
  clear fraction       mean P(clear) (model abp12: a ~6-7 km area fully A-band clear)
  clear & SNR          mean of P x [strong-CO2 SNR >= snr_min]
  clear per snapshot   expected number of clear footprints in a region at one instant (sum of P over its footprints)
  SNR of clear scenes  P-weighted distribution per band, forest (EBF >= 70) vs other land
Regions are the forest boxes of plot_tropical_forests_americas.py (all land in the box, at 0.25 deg cells).

Outputs: plots/clouds/geocarb_grid_{utc_maps,lst_maps,lst_maps_snr,hourly,snr}.png,
results/clouds/geocarb_snr/summary_grid.csv and summary_grid.nc (season x hour maps, regional hourly series and SNR
histograms; see the variable attributes)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from plot_tropical_forests_americas import REGIONS  # noqa: E402
from prototype_qf_predictor import SEASON_NAME, SEASON_OF  # noqa: E402

COL = {1: "#1f77b4", 4: "#2ca02c", 7: "#d62728", 10: "#ff7f0e"}
BOX = (-85, -30, -35, 20)


def load(in_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(in_dir, "grid*_20??-??-??.nc"))):
        ds = xr.open_dataset(f).load()
        se = SEASON_OF[int(ds.attrs["date"][5:7])]
        ds = ds.assign(n_days=1)
        out[se] = ds if se not in out else out[se] + ds.drop_vars(["land_footprints"]).assign(
            land_footprints=ds.land_footprints)
        dates = (out[se].attrs.get("dates", "").split(",") if se in out and out[se].attrs.get("dates") else [])
        out[se].attrs = dict(ds.attrs, dates=",".join(sorted(set(dates + [ds.attrs["date"]]))))
    return out


def region_mask(ds, reg):
    la0, la1, lo0, lo1 = REGIONS[reg]
    return ((ds.lat >= la0) & (ds.lat < la1) & (ds.lon >= lo0) & (ds.lon < lo1))


def panel_maps(S, prefix, hours, var, title, out, vmax=0.6):
    fig, axes = plt.subplots(len(hours), len(S), figsize=(3.6 * len(S), 2.9 * len(hours)), constrained_layout=True,
                             squeeze=False)
    for c, se in enumerate(sorted(S)):
        ds = S[se]
        for r, h in enumerate(hours):
            n = ds[f"{prefix}_n"].sel(hour=h)
            v = (ds[f"{prefix}_{var}"].sel(hour=h) / n.where(n > 0))
            ax = axes[r, c]
            im = ax.imshow(v.values, origin="lower", extent=BOX, vmin=0, vmax=vmax, cmap="cividis")
            ax.set_facecolor("#d9d9d9")
            for name, (la0, la1, lo0, lo1) in REGIONS.items():
                ax.plot([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0], color="w", lw=0.5, ls="--")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{SEASON_NAME[se]} ({int(ds.n_days)} days)", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{h:02d}-{h + 1:02d} {prefix.upper()}", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.5, label=title)
    fig.suptitle(f"GeoCarb-size land footprints, every ABI scan (view from 85°W): {title}, by {prefix.upper()} hour",
                 fontsize=12)
    fig.savefig(out, dpi=100)
    print("wrote", out)


def write_netcdf(S, T, out, snr_min):
    """Season x hour summary as netCDF: maps (UTC and LST hour bins), regional hourly series, SNR histograms."""
    seasons = sorted(S)
    ds0 = S[seasons[0]]
    bands = list(ds0.band.values)
    O = xr.Dataset(coords=dict(season=[SEASON_NAME[s] for s in seasons], hour=ds0.hour.values, lat=ds0.lat.values,
                               lon=ds0.lon.values, band=bands, forest=ds0.forest.values, snr_bin=ds0.snr_bin.values))
    desc = dict(p12="clear fraction: mean P(~6-7 km area fully A-band clear), model abp12",
                p10="mean P(>= 10 of 12 soundings A-band clear), model abp10",
                abi6="ABI 6 km strict all-clear fraction (raw ABI, for comparison)",
                p12_snr=f"mean P(clear) x [strong-CO2 SNR >= {snr_min:.0f}]")
    for prefix, lab in (("utc", "UTC hour of the ABI scan"), ("lst", "local solar hour of the footprint")):
        n = np.stack([S[s][f"{prefix}_n"].values for s in seasons])
        O[f"{prefix}_footprint_scans"] = (("season", "hour", "lat", "lon"), n.astype(np.float32),
                                          dict(long_name=f"land footprint-scans with a model prediction, by {lab}"))
        nn = np.where(n > 0, n, np.nan)
        for k, d in desc.items():
            v = np.stack([S[s][f"{prefix}_{k}"].values for s in seasons]) / nn
            O[f"{prefix}_{k}"] = (("season", "hour", "lat", "lon"), v.astype(np.float32), dict(long_name=f"{d}, by {lab}"))
        p = np.stack([S[s][f"{prefix}_p12"].values for s in seasons])
        snr = np.stack([np.stack([S[s][f"{prefix}_p12_snr_{b}"].values for b in bands]) for s in seasons])
        O[f"{prefix}_snr_clear"] = (("season", "band", "hour", "lat", "lon"),
                                    (snr / np.where(p > 0, p, np.nan)[:, None]).astype(np.float32),
                                    dict(long_name=f"P(clear)-weighted mean SNR of clear scenes, by {lab}"))
    O["utc_clear_per_scan"] = (("season", "hour", "lat", "lon"),
                               np.stack([(S[s].utc_p12 / S[s].n_scans_utc.where(S[s].n_scans_utc > 0)).values
                                         for s in seasons]).astype(np.float32),
                               dict(long_name="expected clear footprints per 0.25 deg cell at one instant (per ABI scan)"))
    O["n_scans_utc"] = (("season", "hour"), np.stack([S[s].n_scans_utc.values for s in seasons]),
                        dict(long_name="ABI scans summed per UTC hour (all days of the season)"))
    O["n_days"] = ("season", np.array([int(S[s].n_days) for s in seasons]))
    O["land_footprints"] = (("lat", "lon"), ds0.land_footprints.values,
                            dict(long_name="0.05 deg land footprints per 0.25 deg cell"))
    O["snr_hist_clear"] = (("season", "hour", "forest", "band", "snr_bin"),
                           np.stack([S[s].hist.values for s in seasons]).astype(np.float32),
                           dict(long_name="P(clear)-weighted SNR histogram of clear scenes, by local solar hour"))
    # regional hourly series
    regs = sorted(T.region.unique())
    for col in ("clear_frac", "clear_snr_frac", "abi6_frac", "footprint_scans", "clear_per_scan"):
        for prefix in ("utc", "lst"):
            q = T[T.bin == prefix].pivot_table(index=["region", "season"], columns="hour", values=col)
            arr = np.full((len(regs), len(seasons), 24), np.nan, np.float32)
            for (r, se), row in q.iterrows():
                arr[regs.index(r), [SEASON_NAME[s] for s in seasons].index(se), row.index.values] = row.values
            if np.isfinite(arr).any():
                O[f"region_{prefix}_{col}"] = (("region", "season", "hour"), arr)
    O = O.assign_coords(region=regs)
    O.attrs.update(source="scripts/clouds/geocarb_clear_snr_grid.py daily files, summarised by "
                          "scripts/clouds/summarize_geocarb_snr.py", sat_lon=ds0.attrs["sat_lon"], snr_min=snr_min,
                   footprint_deg=0.05, cell_deg=0.25, bands=ds0.attrs["bands"],
                   dates=";".join(f"{SEASON_NAME[s]}: {S[s].attrs['dates']}" for s in seasons),
                   note="fractions are per footprint-scan (every land footprint at every 10-min ABI scan, SZA < 80)")
    O.to_netcdf(out, encoding={k: {"zlib": True, "complevel": 4} for k in O.data_vars})
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="results/clouds/geocarb_snr")
    a = ap.parse_args()
    S = load(a.in_dir)
    snr_min = float(next(iter(S.values())).attrs["snr_min"])

    # ------------------------------------------------------------ maps
    panel_maps(S, "utc", list(range(11, 23)), "p12", "clear fraction", "plots/clouds/geocarb_grid_utc_maps.png")
    panel_maps(S, "lst", list(range(6, 18)), "p12", "clear fraction", "plots/clouds/geocarb_grid_lst_maps.png")
    panel_maps(S, "lst", list(range(6, 18)), "p12_snr", f"clear & strong-CO2 SNR ≥ {snr_min:.0f}",
               "plots/clouds/geocarb_grid_lst_maps_snr.png")

    # ------------------------------------------------------------ hourly curves and table
    rows = []
    regs = ["all land"] + list(REGIONS)
    fig, axes = plt.subplots(2, len(regs), figsize=(3.2 * len(regs), 7.5), sharex="row", squeeze=False)
    for k, reg in enumerate(regs):
        for se, ds in sorted(S.items()):
            m = True if reg == "all land" else region_mask(ds, reg)
            for prefix, row in (("utc", 0), ("lst", 1)):
                n = ds[f"{prefix}_n"].where(m).sum(("lat", "lon"))
                p = ds[f"{prefix}_p12"].where(m).sum(("lat", "lon"))
                ps = ds[f"{prefix}_p12_snr"].where(m).sum(("lat", "lon"))
                ab = ds[f"{prefix}_abi6"].where(m).sum(("lat", "lon"))
                if prefix == "utc":  # expected clear footprints at one instant: per scan and day
                    ns = ds.n_scans_utc.where(ds.n_scans_utc > 0)
                    axes[0, k].plot(ds.hour, p / ns, "-", color=COL[se], label=SEASON_NAME[se])
                    axes[0, k].plot(ds.hour, ps / ns, ":", color=COL[se])
                else:
                    f = (p / n.where(n > 0))
                    axes[1, k].plot(ds.hour + 0.5, 100 * f, "-", color=COL[se])
                    axes[1, k].plot(ds.hour + 0.5, 100 * ps / n.where(n > 0), ":", color=COL[se])
                for h in ds.hour.values:
                    if float(n.sel(hour=h)) > 0:
                        rows.append(dict(region=reg, season=SEASON_NAME[se], bin=prefix, hour=int(h),
                                         footprint_scans=float(n.sel(hour=h)), clear_frac=float(p.sel(hour=h) / n.sel(hour=h)),
                                         clear_snr_frac=float(ps.sel(hour=h) / n.sel(hour=h)),
                                         abi6_frac=float(ab.sel(hour=h) / n.sel(hour=h)),
                                         clear_per_scan=float(p.sel(hour=h) / max(int(ds.n_scans_utc.sel(hour=h)), 1))
                                         if prefix == "utc" else np.nan))
        axes[0, k].set(title=reg, xlim=(10, 23))
        axes[1, k].set(xlim=(6, 18), xlabel="local solar time (h)")
        axes[0, k].set_xlabel("UTC hour")
        for ax in axes[:, k]:
            ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("expected clear footprints at one instant")
    axes[1, 0].set_ylabel("% of footprints clear")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"GeoCarb-size land footprints (85°W view), every ABI scan: clear (solid) and clear with strong-CO2 SNR "
                 f"≥ {snr_min:.0f} (dotted)", fontsize=11)
    fig.tight_layout()
    fig.savefig("plots/clouds/geocarb_grid_hourly.png", dpi=110)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.in_dir, "summary_grid.csv"), index=False)
    print("wrote plots/clouds/geocarb_grid_hourly.png")

    # ------------------------------------------------------------ SNR of clear scenes vs local hour
    bands = list(next(iter(S.values())).band.values)
    fig, axes = plt.subplots(1, len(bands), figsize=(4.6 * len(bands), 4.2), sharex=True, squeeze=False)
    axes = axes[0]
    for bi, b in enumerate(bands):
        ax = axes[bi]
        for se, ds in sorted(S.items()):
            H = ds.hist.isel(band=bi)
            x = ds.snr_bin.values
            for fi, st in ((0, "-"), (1, "--")):
                h = H.isel(forest=fi).values  # (hour, bin)
                cw = np.cumsum(h, 1)
                med = np.array([np.interp(0.5 * c[-1], c, x) if c[-1] > 0 else np.nan for c in cw])
                ok = h.sum(1) > 0.001 * h.sum()
                ax.plot(np.arange(24)[ok] + 0.5, med[ok], st, color=COL[se],
                        label=f"{SEASON_NAME[se]} {'forest' if fi == 0 else 'other'}" if bi == 0 else None)
        ax.set(title=f"{b}: median SNR of clear scenes", xlabel="local solar time (h)", xlim=(6, 18))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig("plots/clouds/geocarb_grid_snr.png", dpi=110)
    print("wrote plots/clouds/geocarb_grid_snr.png")
    write_netcdf(S, T, os.path.join(a.in_dir, "summary_grid.nc"), snr_min)
    with pd.option_context("display.width", 200):
        q = T[(T.bin == "lst") & T.hour.between(7, 16)]
        print(q.pivot_table(index=["region", "season"], columns="hour", values="clear_frac").mul(100).round(1).to_string())


if __name__ == "__main__":
    main()
