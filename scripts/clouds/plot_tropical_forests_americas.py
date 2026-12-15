#!/usr/bin/env python
"""Clear-footprint statistics over the tropical forests of the Americas, by region and season.

Uses the outputs of abi_clear_footprints.py (GOES-16 ABI) and
oco3_aband_soundings.py (OCO-3: every month on disk, i.e. all model-training years,
Dec 2021 - Dec 2024 and Feb - Sep 2026). Regions are lat/lon boxes intersected with a forest mask: grid cells whose
MODIS MCD12C1 2022 evergreen-broadleaf (IGBP 2) cover is at least --ebf-min percent (modis_forest_mask.py); OCO-3
soundings use the 0.05 deg MODIS cell they fall in.
ABI seasons sum three months: DJF = Dec 2021 + Jan + Feb 2022, MAM, JJA, SON 2022. OCO-3 seasons pool the same
calendar months of every year. (ISCCP-H was dropped: ABI covers
the Americas at footprint scale and 10-min resolution.)

Outputs:
    plots/clouds/forest_americas_map.png           daytime clear fraction (6 km, strict) per season, with regions
    plots/clouds/forest_americas_diurnal.png       diurnal cycle per region, 4 seasons, ABI
    plots/clouds/forest_americas_size.png          clear fraction vs footprint size per region and season
    results/clouds/forest_americas_summary.csv     daytime clear fraction per region, season, size, definition
    results/clouds/forest_americas_diurnal.csv     hourly clear fraction per region, season (6 km strict/lenient)
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from analyze_clear_soundings import load_abi, load_oco3  # noqa: E402

# name: (lat0, lat1, lon0, lon1)
REGIONS = {
    "Mesoamerica": (7, 19, -92, -77),
    "Chocó / Pacific Colombia": (0, 8, -80, -76),
    "Guiana Shield": (1, 8, -62, -51),
    "Western Amazon": (-15, 3, -75, -62),
    "Eastern Amazon": (-12, 2, -62, -46),
    "Atlantic Forest": (-30, -8, -48, -34),
}
SEASON = {1: "DJF (Dec 21-Feb 22)", 4: "MAM 2022", 7: "JJA 2022", 10: "SON 2022"}
COLORS = {1: "#1f77b4", 4: "#2ca02c", 7: "#d62728", 10: "#ff7f0e"}
K6 = 3  # ABI pixels ~ 6 km GeoCarb footprint


def forest_on_grid(ebf, lat, lon):
    """Mean EBF percent of the 0.05 deg MODIS cells inside each cell of a regular grid (centres lat, lon)."""
    res = float(lat[1] - lat[0])
    f = int(round(res / 0.05))
    sub = ebf.sel(lat=slice(lat[0] - res / 2, lat[-1] + res / 2), lon=slice(lon[0] - res / 2, lon[-1] + res / 2))
    c = sub.astype(np.float32).coarsen(lat=f, lon=f, boundary="trim").mean()
    assert c.shape == (len(lat), len(lon)), (c.shape, len(lat), len(lon))
    return c.values


def box_mask(lat, lon, box, land):
    la0, la1, lo0, lo1 = box
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    return (LA >= la0) & (LA < la1) & (LO >= lo0) & (LO < lo1) & land


def hourly(da, nh=24):
    """Sum half-hour bins into nh bins over the hour axis."""
    n = da.sizes["hour"] // nh
    return da.coarsen(hour=n).sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="results/clouds")
    ap.add_argument("--plot-dir", default="plots/clouds")
    ap.add_argument("--sza-max", type=float, default=80.0)
    ap.add_argument("--ebf-min", type=float, default=70.0, help="min evergreen broadleaf cover (%%) of a cell")
    ap.add_argument("--landcover", default="results/clouds/landcover/mcd12c1_2022_forest.nc")
    ap.add_argument("--oco3-min", type=int, default=200, help="min OCO-3 soundings for a 2-h point")
    ap.add_argument("--trust-days", type=int, default=8,
                    help="a local hour is trusted if pooled-forest OCO-3 has at least this many overpass days ...")
    ap.add_argument("--trust-ci", type=float, default=20.0,
                    help="... and a 90%% day-bootstrap interval of the OCO-3 clear fraction narrower than this (pts)")
    ap.add_argument("--trust-sza", type=float, default=70.0,
                    help="... and a median OCO-3 solar zenith angle below this (the A-band cloud screen over-flags "
                         "cloud at high airmass, which would otherwise look like a confident 0%% clear)")
    ap.add_argument("--nboot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.plot_dir, exist_ok=True)

    abi = load_abi(a.in_dir)
    oco3 = load_oco3(a.in_dir, a.sza_max)
    oco3 = oco3[oco3["mode"].isin(["ND", "GL"])].reset_index(drop=True)
    _ut = pd.to_datetime(oco3.t, unit="s", utc=True)
    _ym = sorted(set(zip(_ut.dt.year, _ut.dt.month)))
    oco3_lbl = f"OCO-3 {pd.Timestamp(*_ym[0], 1):%b %Y}–{pd.Timestamp(*_ym[-1], 1):%b %Y} ({len(_ym)} months)"
    print(oco3_lbl, len(oco3), "ND/GL soundings")
    g = next(iter(abi.values()))
    alat, alon = g.lat.values, g.lon.values
    ebf = xr.open_dataset(a.landcover).ebf
    aebf = forest_on_grid(ebf, alat, alon)
    aland = aebf >= a.ebf_min
    # OCO-3 soundings -> 0.05 deg MODIS cells
    e = ebf.values
    oi = np.clip(np.floor((oco3.lat.values + 90) / 0.05).astype(int), 0, e.shape[0] - 1)
    oj = np.clip(np.floor((oco3.lon.values + 180) / 0.05).astype(int), 0, e.shape[1] - 1)
    oland = e[oi, oj] >= a.ebf_min

    # ------------------------------------------------------------ OCO-3 confidence window (pooled forest cells)
    # Soundings on one overpass share the weather, so the unit of confidence is the overpass day, not the sounding.
    rng = np.random.default_rng(0)
    oday = np.floor(oco3.t.values / 86400).astype(int)
    ohr = np.floor(oco3.lst.values).astype(int)
    hb = np.minimum((oco3.lst.values * 2).astype(int), 47)
    ai = np.floor((oco3.lat.values - (alat[0] - (alat[1] - alat[0]) / 2)) / (alat[1] - alat[0])).astype(int)
    aj = np.floor((oco3.lon.values - (alon[0] - (alon[1] - alon[0]) / 2)) / (alon[1] - alon[0])).astype(int)
    inabi = (ai >= 0) & (ai < len(alat)) & (aj >= 0) & (aj < len(alon))
    wrows = []
    for mo, ds in sorted(abi.items()):
        k1 = ds.sel(size=1)
        pst = (k1.strict / k1.valid.where(k1.valid > 0)).values
        plen = (k1.lenient / k1.valid.where(k1.valid > 0)).values
        for b in range(5, 19):
            sel = oland & inabi & (oco3.month.values == mo) & (ohr == b)
            n = int(sel.sum())
            days, inv = np.unique(oday[sel], return_inverse=True)
            row = dict(month=mo, season=SEASON[mo], lst=b + 0.5, n=n, days=len(days))
            if n:
                clr = (oco3.cloud.values[sel] == 0).astype(float)
                ps, pl = pst[ai[sel], aj[sel], hb[sel]], plen[ai[sel], aj[sel], hb[sel]]
                nd, sd = np.bincount(inv), np.bincount(inv, clr)
                boot = []
                for _ in range(a.nboot):
                    w = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))
                    boot.append((w * sd).sum() / (w * nd).sum())
                lo, hi = np.percentile(boot, [5, 95])
                row.update(oco3=clr.mean(), lo=lo, hi=hi, abi2_strict=np.nanmean(ps), abi2_lenient=np.nanmean(pl),
                           sza=float(np.median(oco3.sza.values[sel])))
            row["trusted"] = bool(n and len(days) >= a.trust_days and 100 * (row["hi"] - row["lo"]) <= a.trust_ci
                                  and row["sza"] < a.trust_sza)
            wrows.append(row)
    win = pd.DataFrame(wrows)
    win.to_csv(os.path.join(a.in_dir, "forest_americas_oco3_window.csv"), index=False)
    trusted = {mo: set(win[(win.month == mo) & win.trusted].lst.values) for mo in abi}
    print("trusted local hours (bin centres):", {SEASON[m]: sorted(v) for m, v in trusted.items()})

    # ------------------------------------------------------------ summary tables
    rows, drows, orows = [], [], []
    for name, box in REGIONS.items():
        am = xr.DataArray(box_mask(alat, alon, box, aland), dims=("lat", "lon"))
        la0, la1, lo0, lo1 = box
        osel = oland & (oco3.lat >= la0) & (oco3.lat < la1) & (oco3.lon >= lo0) & (oco3.lon < lo1)
        for mo, ds in abi.items():
            tot = ds.where(am).sum(("lat", "lon"))
            day = tot.sum("hour")
            for k, km in zip(ds["size"].values, ds.size_km.values):
                for d in ("strict", "lenient"):
                    rows.append(dict(region=name, month=mo, season=SEASON[mo], source="ABI 2022", size_km=km,
                                     definition=d, clear_frac=float(day[d].sel(size=k) / day.valid.sel(size=k))))
            o = oco3[osel & (oco3.month == mo)]
            rows.append(dict(region=name, month=mo, season=SEASON[mo], source="OCO-3 ABP", size_km=np.nan,
                             definition="cloud_flag_abp", clear_frac=float((o.cloud == 0).mean()) if len(o) else np.nan,
                             n=len(o)))
            tw = np.isin(tot.hour.values // 1 + 0.5, list(trusted[mo]))
            tday = tot.isel(hour=tw).sum("hour")
            for k, km in zip(ds["size"].values, ds.size_km.values):
                for d in ("strict", "lenient"):
                    rows.append(dict(region=name, month=mo, season=SEASON[mo], source="ABI 2022 trusted hours",
                                     size_km=km, definition=d,
                                     clear_frac=float(tday[d].sel(size=k) / tday.valid.sel(size=k))
                                     if float(tday.valid.sel(size=k)) > 0 else np.nan))
            h = hourly(tot.sel(size=K6))
            oh = np.floor(o.lst.values).astype(int)
            oday = np.floor(o.t.values / 86400).astype(int)
            o2 = oh // 2
            for b in range(12):
                sel = o2 == b
                orows.append(dict(region=name, month=mo, lst=2 * b + 1.0, n=int(sel.sum()),
                                  days=len(np.unique(oday[sel])),
                                  oco3=float((o.cloud.values[sel] == 0).mean()) if sel.any() else np.nan))
            for b in range(24):
                ob = o.cloud.values[oh == b]
                drows.append(dict(region=name, month=mo, season=SEASON[mo], lst=b + 0.5,
                                  abi_valid=float(h.valid[b]),
                                  abi_strict=float(h.strict[b] / h.valid[b]) if h.valid[b] > 0 else np.nan,
                                  abi_lenient=float(h.lenient[b] / h.valid[b]) if h.valid[b] > 0 else np.nan,
                                  oco3_n=len(ob), oco3=float((ob == 0).mean()) if len(ob) else np.nan))
    summ = pd.DataFrame(rows)
    diur = pd.DataFrame(drows)
    o2h = pd.DataFrame(orows)
    summ.to_csv(os.path.join(a.in_dir, "forest_americas_summary.csv"), index=False)
    diur.to_csv(os.path.join(a.in_dir, "forest_americas_diurnal.csv"), index=False)

    # ------------------------------------------------------------ maps
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    ext = (-95, -33, -32, 22)
    sub = dict(lat=slice(ext[2], ext[3]), lon=slice(ext[0], ext[1]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.6), subplot_kw=dict(projection=ccrs.PlateCarree()),
                             layout="constrained")
    for ax, (mo, ds) in zip(axes.flat, sorted(abi.items())):
        d = ds.sel(size=K6).sel(**sub).sum("hour")
        frac = (d.strict / d.valid.where(d.valid > 0)) * 100
        im = ax.pcolormesh(frac.lon, frac.lat, frac, cmap="viridis", vmin=0, vmax=70, transform=ccrs.PlateCarree())
        ax.coastlines(lw=0.6)
        ax.contour(alon, alat, aland.astype(float), levels=[0.5],
                   colors="w", linewidths=0.5, transform=ccrs.PlateCarree())
        ax.add_feature(cfeature.BORDERS, lw=0.3, edgecolor="0.4")
        for name, (la0, la1, lo0, lo1) in REGIONS.items():
            ax.plot([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0], "w-", lw=1.2, transform=ccrs.PlateCarree())
        ax.set_extent(ext, ccrs.PlateCarree())
        ax.set_title(f"{SEASON[mo]}")
    for k, (name, (la0, la1, lo0, lo1)) in enumerate(REGIONS.items()):
        axes[0, 0].text(lo0 + 0.4, (la0 + 0.4) if k % 2 else (la1 - 0.4), str(k + 1), color="w", fontsize=9,
                        va="bottom" if k % 2 else "top", weight="bold", transform=ccrs.PlateCarree())
    axes[0, 0].text(0.01, 0.01, "\n".join(f"{k + 1} {n}" for k, n in enumerate(REGIONS)), color="w",
                    fontsize=7, transform=axes[0, 0].transAxes, va="bottom")
    cb = fig.colorbar(im, ax=axes, shrink=0.6)
    cb.set_label(f"clear 6 km footprints, daytime (%)  [ABI strict];  white contour: EBF ≥ {a.ebf_min:.0f}%")
    fig.suptitle("GOES-16 ABI clear-sky probability for a 6 km GeoCarb footprint, tropical Americas")
    fig.savefig(os.path.join(a.plot_dir, "forest_americas_map.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------ diurnal cycle per region
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, REGIONS):
        for mo in sorted(abi):
            q = diur[(diur.region == name) & (diur.month == mo)]
            tr = q.lst.isin(trusted[mo]) & (q.abi_valid > 0)
            ys, yl = (100 * q.abi_strict).where(tr), (100 * q.abi_lenient).where(tr)
            ax.plot(q.lst, ys, "-", color=COLORS[mo], lw=2, marker="o", ms=3, label=f"{SEASON[mo]}")
            ax.fill_between(q.lst, ys, yl, color=COLORS[mo], alpha=0.15, lw=0)
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.set_xlim(5, 19)
        ax.set_xticks(range(6, 19, 2))
    for ax in axes[1]:
        ax.set_xlabel("local solar time (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("clear (%)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color=COLORS[m], lw=2, label=SEASON[m]) for m in sorted(abi)]
    h += [Line2D([], [], color="k", lw=2, label="ABI 2022, 6 km strict"),
          Patch(color="k", alpha=0.15, label="… up to 6 km lenient"),
          ]
    fig.legend(handles=h, loc="lower center", ncol=8, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.008, f"Shown only for local hours where pooled-forest {oco3_lbl} has ≥{a.trust_days} overpass days "
             f"and a 90% day-bootstrap interval ≤ {a.trust_ci:.0f} pts, median SZA < {a.trust_sza:.0f}° (see forest_americas_oco3_window.png)",
             ha="center", fontsize=8.5, style="italic")
    fig.suptitle(f"Diurnal cycle of clear footprints over tropical forest regions of the Americas (EBF ≥ {a.ebf_min:.0f}% cells)")
    fig.tight_layout(rect=(0, 0.065, 1, 0.97))
    fig.savefig(os.path.join(a.plot_dir, "forest_americas_diurnal.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ OCO-3 window figure
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    for ax, mo in zip(axes, sorted(abi)):
        w = win[win.month == mo]
        ok_ = w.n > 0
        for _, r in w[w.trusted].iterrows():
            ax.axvspan(r.lst - 0.5, r.lst + 0.5, color="0.9", zorder=0)
        ax.errorbar(w.lst[ok_], 100 * w.oco3[ok_], yerr=[100 * (w.oco3 - w.lo)[ok_], 100 * (w.hi - w.oco3)[ok_]],
                    fmt="^", color=COLORS[mo], mec="k", mew=0.4, capsize=2, label="OCO-3 ABP (90% CI, by day)")
        ax.plot(w.lst, 100 * w.abi2_strict, "k-", lw=1.5, label="ABI 2 km strict at OCO-3 samples")
        ax.plot(w.lst, 100 * w.abi2_lenient, "k--", lw=1.2, label="ABI 2 km lenient at OCO-3 samples")
        for _, r in w[ok_].iterrows():
            ax.text(r.lst, 1, str(r.days), ha="center", fontsize=7, color="0.3")
        ax.set(title=f"{SEASON[mo]}", xlim=(5, 19), xticks=range(6, 19, 2), xlabel="local solar time (h)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("clear (%)")
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle(f"{oco3_lbl} vs ABI 2022 over all forest cells of the Americas (EBF ≥ {a.ebf_min:.0f}%); grey = trusted hours "
                 f"(≥{a.trust_days} overpass days, CI ≤ {a.trust_ci:.0f} pts, SZA < {a.trust_sza:.0f}°); numbers = overpass days")
    fig.tight_layout()
    fig.savefig(os.path.join(a.plot_dir, "forest_americas_oco3_window.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ footprint size per region
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, REGIONS):
        for mo in sorted(abi):
            q = summ[(summ.region == name) & (summ.month == mo)]
            for d, ls in (("strict", "-"), ("lenient", "--")):
                s = q[(q.source == "ABI 2022") & (q.definition == d)]
                ax.plot(s.size_km, 100 * s.clear_frac, ls, marker="o", ms=3, color=COLORS[mo])
            s = q[q.source.str.startswith("OCO-3")]
            ax.plot([1.6], 100 * s.clear_frac, "^", ms=7, color=COLORS[mo], mec="k", mew=0.4)
        ax.set_title(name)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("footprint size (km)")
    for ax in axes[:, 0]:
        ax.set_ylabel("clear daytime footprints (%)")
    h = [Line2D([], [], color=COLORS[m], lw=2, label=SEASON[m]) for m in sorted(abi)]
    h += [Line2D([], [], color="k", label="ABI strict"), Line2D([], [], color="k", ls="--", label="ABI lenient"),
          Line2D([], [], ls="", marker="^", color="k", label="OCO-3 ABP (~1.6x2.2 km)")]
    fig.legend(handles=h, loc="lower center", ncol=8, fontsize=8.5, frameon=False)
    fig.suptitle(f"Daytime clear fraction vs footprint size, tropical forest regions of the Americas (EBF ≥ {a.ebf_min:.0f}% cells)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(a.plot_dir, "forest_americas_size.png"), dpi=150)
    plt.close(fig)

    t = summ[(summ.size_km == 6) & (summ.definition == "strict") & (summ.source == "ABI 2022 trusted hours")].pivot(index="region", columns="season",
                                                                         values="clear_frac")
    print("ABI 6 km strict, clear fraction in trusted hours:\n", (100 * t).round(1).to_string())


if __name__ == "__main__":
    main()
