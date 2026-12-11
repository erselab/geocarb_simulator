#!/usr/bin/env python
"""Clear-sounding statistics for GeoCarb from ABI, ISCCP-H and OCO-3: tables and figures.

Inputs (results/clouds/):
    abi_2022/abi_clear_goes16_<YYYY-MM>.nc     scripts/clouds/abi_clear_footprints.py
    isccp/isccp_clear_<MM>_<years>.nc          scripts/clouds/isccp_clear_pixels.py
    oco3/oco3_abp_<YYYY-MM>.npz                scripts/clouds/oco3_aband_soundings.py

Outputs:
    results/clouds/summary_by_size.csv         clear fraction vs footprint size, month, land/ocean, definition
    results/clouds/summary_diurnal.csv         clear fraction vs local hour (1-h bins), 6 km and ISCCP, land/ocean
    results/clouds/oco3_vs_abi.csv             OCO-3 ABP clear fraction vs ABI sampled where/when OCO-3 looked
    plots/clouds/*.png

Land/ocean: Natural Earth 1:50m land polygons evaluated at cell centres. All fractions are count-weighted over
the domain (each daytime footprint sample counts once), i.e. "of all daytime footprints, the share that is clear".
"""
from __future__ import annotations

import argparse
import glob
import os
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

# Seasons are keyed by their middle-ish representative month; each sums all months present for it
# (DJF = Dec 2021 + Jan + Feb 2022, MAM, JJA, SON = 2022).
MONTHS = {1: "DJF", 4: "MAM", 7: "JJA", 10: "SON"}
SEASON_OF = {12: 1, 1: 1, 2: 1, 3: 4, 4: 4, 5: 4, 6: 7, 7: 7, 8: 7, 9: 10, 10: 10, 11: 10}
LAND_SHP = os.path.expanduser("~/.local/share/cartopy/shapefiles/natural_earth/physical/ne_50m_land.shp")


def land_mask(lat, lon):
    """Boolean (lat, lon) mask: cell centre on land."""
    import geopandas as gpd
    import shapely
    land = shapely.union_all(gpd.read_file(LAND_SHP).geometry.values)
    LO, LA = np.meshgrid(lon, lat)
    return shapely.contains_xy(land, LO, LA)


def _season_sum(items, what):
    """items: [(calendar month, dataset)] -> {season key: summed dataset}, with the months used in attrs."""
    out = {}
    for mo, ds in items:
        k = SEASON_OF[mo]
        ds = ds.astype(np.int64)
        if k in out:
            prev = out[k]
            months = prev.attrs["months"] + [mo]
            out[k] = prev + ds
            out[k].attrs["months"] = months
        else:
            out[k] = ds
            out[k].attrs["months"] = [mo]
    for k, ds in out.items():
        if len(ds.attrs["months"]) != 3:
            print(f"WARNING: {what} season {MONTHS[k]} has months {ds.attrs['months']} (expected 3)")
    return out


def load_abi(d):
    items = []
    for f in sorted(glob.glob(os.path.join(d, "abi_20??", "abi_clear_goes16_20??-??.nc"))):
        ds = xr.open_dataset(f)
        items.append((int(ds.attrs["month"][-2:]), ds.drop_vars("size_km").load()))
    out = _season_sum(items, "ABI")
    for ds in out.values():
        ds.coords["size_km"] = ("size", 2.0 * ds["size"].values)
    return out


def load_isccp(d):
    items = []
    for f in sorted(glob.glob(os.path.join(d, "isccp", "isccp_clear_??_2007-2016.nc"))):
        ds = xr.open_dataset(f)
        items.append((int(ds.attrs["month"]), ds.sum("year").load()))
    return _season_sum(items, "ISCCP")


def load_oco3(d, sza_max):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "oco3", "oco3_abp_20??-??.npz"))):
        z = np.load(f)
        if "lat" not in z:
            continue
        t = (datetime(1993, 1, 1, tzinfo=timezone.utc).timestamp() + z["tai93"] - 10.0)  # TAI-UTC since 1993: 10 s
        df = pd.DataFrame(dict(lat=z["lat"], lon=z["lon"], t=t, sza=z["sza"], land=z["land"], mode=z["mode"],
                               qual=z["qual"], cloud=z["cloud"]))
        df["cal_month"] = int(os.path.basename(f)[14:16])
        df["month"] = SEASON_OF[df["cal_month"].iloc[0]]  # season key
        rows.append(df)
    if not rows:
        return None
    df = pd.concat(rows, ignore_index=True)
    utc = pd.to_datetime(df.t, unit="s", utc=True)
    df["lst"] = np.mod(utc.dt.hour + utc.dt.minute / 60 + utc.dt.second / 3600 + df.lon / 15.0, 24.0)
    keep = (df.qual == 0) & (df.cloud <= 1) & (df.sza < sza_max)
    return df[keep].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="results/clouds")
    ap.add_argument("--plot-dir", default="plots/clouds")
    ap.add_argument("--sza-max", type=float, default=80.0)
    ap.add_argument("--oco3-modes", default="ND,GL", help="OCO-3 operation modes to use (targets excluded)")
    a = ap.parse_args()
    os.makedirs(a.plot_dir, exist_ok=True)

    abi, isccp = load_abi(a.in_dir), load_isccp(a.in_dir)
    oco3 = load_oco3(a.in_dir, a.sza_max)
    print("ABI months:", sorted(abi), " ISCCP months:", sorted(isccp),
          " OCO-3 soundings:", 0 if oco3 is None else len(oco3))
    any_abi = next(iter(abi.values()))
    abi_land = land_mask(any_abi.lat.values, any_abi.lon.values)
    isc_land = land_mask(next(iter(isccp.values())).lat.values, next(iter(isccp.values())).lon.values) if isccp else None
    sfc = {"land": lambda m: m, "ocean": lambda m: ~m}

    # ---------------- clear fraction vs footprint size ----------------
    rows = []
    for mo, ds in abi.items():
        for s, f in sfc.items():
            m = xr.DataArray(f(abi_land), dims=("lat", "lon"))
            tot = ds.where(m).sum(("lat", "lon", "hour"))
            for k, km in zip(ds["size"].values, ds.size_km.values):
                v = float(tot.valid.sel(size=k))
                for d in ("strict", "lenient", "buffer"):
                    rows.append(dict(source="ABI 2022", month=MONTHS[mo], surface=s, size_km=km, definition=d,
                                     clear_frac=float(tot[d].sel(size=k)) / v, samples=v))
        if mo in isccp:
            for s, f in sfc.items():
                m = xr.DataArray(f(isc_land), dims=("lat", "lon"))
                tot = isccp[mo].where(m).sum(("lat", "lon", "hour"))
                rows.append(dict(source="ISCCP-H 2007-2016", month=MONTHS[mo], surface=s, size_km=10.0,
                                 definition="pixel", clear_frac=float(tot.clear / tot.valid), samples=float(tot.valid)))
    by_size = pd.DataFrame(rows)
    by_size.to_csv(os.path.join(a.in_dir, "summary_by_size.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colors = dict(zip(MONTHS.values(), ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]))
    styles = {"strict": "-", "lenient": "--", "buffer": ":"}
    for ax, s in zip(axes, sfc):
        for mo in MONTHS.values():
            for d, ls in styles.items():
                q = by_size[(by_size.source == "ABI 2022") & (by_size.month == mo) & (by_size.surface == s)
                            & (by_size.definition == d)]
                if len(q):
                    ax.plot(q.size_km, 100 * q.clear_frac, ls, color=colors[mo], marker="o", ms=3,
                            label=f"{mo} ABI {d}" if s == "land" else None)
            q = by_size[(by_size.source != "ABI 2022") & (by_size.month == mo) & (by_size.surface == s)]
            if len(q):
                ax.plot(q.size_km, 100 * q.clear_frac, "s", color=colors[mo], mfc="none", ms=8,
                        label=f"{mo} ISCCP-H" if s == "land" else None)
        ax.set(title=f"{s.capitalize()}, daytime (SZA < {a.sza_max:.0f}°)", xlabel="footprint size (km, GeoCarb nadir)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("clear footprints (%)")
    axes[0].legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(a.plot_dir, "clear_fraction_vs_footprint_size.png"), dpi=150)
    plt.close(fig)

    # ---------------- diurnal cycle ----------------
    def hourly(ds, m, num, den="valid"):
        t = ds.where(xr.DataArray(m, dims=("lat", "lon"))).sum(("lat", "lon"))
        n = t[num].values.reshape(-1, 2).sum(1) if t.sizes["hour"] == 48 else t[num].values
        dd = t[den].values.reshape(-1, 2).sum(1) if t.sizes["hour"] == 48 else t[den].values
        with np.errstate(invalid="ignore", divide="ignore"):
            return n / dd, dd

    rows = []
    hours = np.arange(24) + 0.5
    for mo, ds in abi.items():
        d6 = ds.sel(size=3)
        for s, f in sfc.items():
            for d in ("strict", "lenient", "buffer"):
                fr, n = hourly(d6, f(abi_land), d)
                rows += [dict(source="ABI 2022 6 km", definition=d, month=MONTHS[mo], surface=s, hour=h,
                              clear_frac=x, samples=c) for h, x, c in zip(hours, fr, n)]
            if mo in isccp:
                fr, n = hourly(isccp[mo], f(isc_land), "clear")
                rows += [dict(source="ISCCP-H 10 km", definition="pixel", month=MONTHS[mo], surface=s, hour=h,
                              clear_frac=x, samples=c) for h, x, c in zip(hours, fr, n)]
    diurnal = pd.DataFrame(rows)
    diurnal.to_csv(os.path.join(a.in_dir, "summary_diurnal.csv"), index=False)

    # ---------------- OCO-3 vs ABI sampled at OCO-3 ----------------
    oco_rows = []
    if oco3 is not None:
        o = oco3[oco3["mode"].isin(a.oco3_modes.split(","))].copy()
        o["surface"] = np.where(o.land >= 0.9, "land", np.where(o.land <= 0.1, "ocean", "mixed"))
        lat0, lon0 = float(any_abi.lat[0]), float(any_abi.lon[0])
        dg = float(any_abi.lat[1] - any_abi.lat[0])
        o["i"] = np.floor((o.lat - (lat0 - dg / 2)) / dg).astype(int)
        o["j"] = np.floor((o.lon - (lon0 - dg / 2)) / dg).astype(int)
        o["h"] = np.minimum((o.lst * 2).astype(int), 47)
        nla, nlo = any_abi.sizes["lat"], any_abi.sizes["lon"]
        o = o[(o.i >= 0) & (o.i < nla) & (o.j >= 0) & (o.j < nlo)].copy()  # float32 edge cases at the domain edge
        for d in ("strict", "lenient", "buffer"):
            o[f"abi_{d}"] = np.nan
        for mo, ds in abi.items():
            sel = o.month == mo
            v = ds.valid.sel(size=1).values
            for d in ("strict", "lenient", "buffer"):
                c = ds[d].sel(size=1).values
                vv = v[o.i[sel], o.j[sel], o.h[sel]].astype(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    o.loc[sel, f"abi_{d}"] = np.where(vv > 0, c[o.i[sel], o.j[sel], o.h[sel]] / vv, np.nan)
        o = o[np.isfinite(o.abi_strict)]
        o["hbin"] = (o.lst // 2) * 2 + 1
        for keys, g in o.groupby(["month", "surface", "hbin"]):
            if len(g) < 200:
                continue
            oco_rows.append(dict(month=MONTHS[keys[0]], surface=keys[1], hour=keys[2], n_oco3=len(g),
                                 oco3_clear=float((g.cloud == 0).mean()), abi_strict=g.abi_strict.mean(),
                                 abi_lenient=g.abi_lenient.mean(), abi_buffer=g.abi_buffer.mean()))
        for keys, g in o.groupby(["surface"]):
            oco_rows.append(dict(month="all", surface=keys[0], hour=np.nan, n_oco3=len(g),
                                 oco3_clear=float((g.cloud == 0).mean()), abi_strict=g.abi_strict.mean(),
                                 abi_lenient=g.abi_lenient.mean(), abi_buffer=g.abi_buffer.mean()))
    oco_cmp = pd.DataFrame(oco_rows)
    oco_cmp.to_csv(os.path.join(a.in_dir, "oco3_vs_abi.csv"), index=False)

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True, sharey=True)
    for r, s in enumerate(sfc):
        for c, mo in enumerate(MONTHS.values()):
            ax = axes[r, c]
            for d, ls in styles.items():
                q = diurnal[(diurnal.source == "ABI 2022 6 km") & (diurnal.month == mo) & (diurnal.surface == s)
                            & (diurnal.definition == d) & (diurnal.samples > 0)]
                ax.plot(q.hour, 100 * q.clear_frac, ls, color="k", label=f"ABI 6 km {d}")
            q = diurnal[(diurnal.source == "ISCCP-H 10 km") & (diurnal.month == mo) & (diurnal.surface == s)
                        & (diurnal.samples > 0)]
            ax.plot(q.hour, 100 * q.clear_frac, "-", color="tab:blue", label="ISCCP-H 10 km")
            if len(oco_cmp):
                q = oco_cmp[(oco_cmp.month == mo) & (oco_cmp.surface == s)]
                ax.plot(q.hour, 100 * q.oco3_clear, "o", color="tab:red", label="OCO-3 A-band clear (~2 km)")
                ax.plot(q.hour, 100 * q.abi_strict, "x", color="tab:red", label="ABI 2 km strict at OCO-3 samples")
            ax.set_title(f"{mo}, {s}")
            ax.grid(alpha=0.3)
            ax.set_xlim(5, 19)
            if r == 1:
                ax.set_xlabel("local solar time (h)")
            if c == 0:
                ax.set_ylabel("clear (%)")
    axes[0, 0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(a.plot_dir, "clear_fraction_diurnal.png"), dpi=150)
    plt.close(fig)

    # ---------------- maps: 6 km strict clear probability at four local times ----------------
    try:
        import cartopy.crs as ccrs
        proj = ccrs.PlateCarree()
    except Exception:
        proj = None
    for mo in (1, 7):
        if mo not in abi:
            continue
        ds = abi[mo].sel(size=3)
        fig, axes = plt.subplots(1, 4, figsize=(16, 5.2), subplot_kw=dict(projection=proj) if proj else {})
        for ax, h0 in zip(axes, (8, 10, 13, 16)):
            hs = slice(2 * h0, 2 * h0 + 2)
            v = ds.valid.isel(hour=hs).sum("hour").values.astype(float)
            c = ds.strict.isel(hour=hs).sum("hour").values
            with np.errstate(invalid="ignore", divide="ignore"):
                p = np.where(v > 0, c / v, np.nan)
            kw = dict(transform=proj) if proj else {}
            im = ax.pcolormesh(ds.lon, ds.lat, 100 * p, vmin=0, vmax=80, cmap="viridis", shading="auto", **kw)
            if proj:
                ax.coastlines(lw=0.5, color="w")
            ax.set_title(f"{MONTHS[mo]} 2022, {h0:02d}-{h0 + 1:02d} LST")
        fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04,
                     label="6 km footprint clear (strict, %)")
        fig.savefig(os.path.join(a.plot_dir, f"clear_map_6km_{MONTHS[mo].lower()}.png"), dpi=130,
                     bbox_inches="tight")
        plt.close(fig)

    pd.set_option("display.width", 160)
    print(by_size.pivot_table(index=["surface", "definition", "size_km"], columns="month",
                              values="clear_frac").round(3))
    if len(oco_cmp):
        print(oco_cmp[oco_cmp.month == "all"].round(3))


if __name__ == "__main__":
    main()
