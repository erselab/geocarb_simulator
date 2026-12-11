#!/usr/bin/env python
"""How contiguous are OCO-3 clear soundings? Clear runs along track and clear ~6 km windows, vs ABI.

OCO-3 measures 8 footprints across its swath every 1/3 s. In nadir and glint mode over the tropics, frames are
2.31 km apart along track and footprints 1.7 km (nadir) to 2.0 km (glint) apart across track, so a window of
3 frames x 4 footprints covers ~6.9 x 6.8 km, the closest OCO-3 analogue of a 6 km ABI/GeoCarb footprint
(k = 3 ABI pixels). The swath is rebuilt from sounding_id (frame = id // 10, footprint = id % 10) and time.

A sounding is usable if sounding_qual_flag == 0, the ABP flag is 0/1 and, when IDP data are present, the IDP flag is
>= 0 (converged). It is clear if ABP == 0 and, with IDP, IDP >= 2 (probably clear / very clear). A window counts only
if all its soundings are usable; it is clear if all are clear. Unusable soundings break along-track runs.

Inputs: results/clouds/oco3/oco3_abp_<YYYY-MM>.npz [+ oco3_idp_<YYYY-MM>.npz], ABI and MODIS forest files.
Outputs: plots/clouds/oco3_contiguity_<surface>.png, results/clouds/oco3_contiguity_<surface>.csv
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
from scipy.ndimage import minimum_filter  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from analyze_clear_soundings import SEASON_OF, load_abi  # noqa: E402
from plot_tropical_forests_americas import REGIONS  # noqa: E402


def region_of(lat, lon):
    out = np.full(len(lat), "", dtype=object)
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        out[(lat >= la0) & (lat < la1) & (lon >= lo0) & (lon < lo1)] = name
    return out

SEASON = {1: "DJF (Dec 21-Feb 22)", 4: "MAM 2022", 7: "JJA 2022", 10: "SON 2022"}
COLORS = {1: "#1f77b4", 4: "#2ca02c", 7: "#d62728", 10: "#ff7f0e"}
FRAME_KM = 2.31
WINDOWS = {"single (1.7x2.3 km)": (1, 1), "2x2 (~4.6x3.4 km)": (2, 2), "3x4 (~6.9x6.8 km)": (3, 4),
           "4x6 (~9.2x10 km)": (4, 6)}


def load_month(d, month, use_idp):
    z = np.load(os.path.join(d, "oco3", f"oco3_abp_{month}.npz"))
    df = pd.DataFrame({k: z[k] for k in ("sounding_id", "lat", "lon", "tai93", "sza", "mode", "qual", "cloud")})
    df = df.rename(columns={"cloud": "abp"})
    if use_idp:
        zi = np.load(os.path.join(d, "oco3", f"oco3_idp_{month}.npz"))
        idp = pd.Series(zi["cloud"], index=zi["sounding_id"], name="idp")
        idp = idp[~idp.index.duplicated()]
        df = df.join(idp, on="sounding_id")
        df["idp"] = df.idp.fillna(-3).astype(int)  # -3: no IDP record
    return df


def swaths(df):
    """Yield (segment dataframe, frame index array) for runs of consecutive frames in one ND/GL mode."""
    df = df.sort_values(["tai93", "sounding_id"]).reset_index(drop=True)
    fr = df.sounding_id.values // 10
    ft = df.groupby(fr).tai93.transform("min").values
    newf = np.r_[True, fr[1:] != fr[:-1]]
    ftimes = ft[newf]
    fmode = df["mode"].values[newf]
    brk = np.r_[True, (np.diff(ftimes) > 0.5) | (fmode[1:] != fmode[:-1])]
    seg_of_frame = np.cumsum(brk) - 1
    frame_no = np.cumsum(newf) - 1
    seg = seg_of_frame[frame_no]
    for s in np.unique(seg):
        i = np.where(seg == s)[0]
        t0 = ftimes[seg_of_frame == s][0]
        fi = np.rint((ft[i] - t0) * 3).astype(int)
        yield df.iloc[i], fi


def run_lengths(clear_col, usable_col):
    """Lengths (frames) of runs of clear soundings in one footprint column (breaks at cloudy or unusable)."""
    c = np.r_[False, clear_col & usable_col, False].astype(np.int8)
    d = np.diff(c)
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="results/clouds")
    ap.add_argument("--plot-dir", default="plots/clouds")
    ap.add_argument("--landcover", default="results/clouds/landcover/mcd12c1_2022_forest.nc")
    ap.add_argument("--surface", default="forest", choices=["forest", "all"],
                    help="forest: window centre in an EBF >= --ebf-min cell; all: every sounding in the domain")
    ap.add_argument("--ebf-min", type=float, default=70.0)
    ap.add_argument("--lat", default="-30,25", help="latitude band (tropics by default)")
    ap.add_argument("--sza-max", type=float, default=70.0)
    ap.add_argument("--idp", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--min-days", type=int, default=8, help="fade region/season bars with fewer overpass days")
    a = ap.parse_args()

    abi = load_abi(a.in_dir)
    g = next(iter(abi.values()))
    alat, alon = g.lat.values, g.lon.values
    dla, dlo = alat[1] - alat[0], alon[1] - alon[0]
    ebf = xr.open_dataset(a.landcover).ebf.values
    lat_lim = tuple(map(float, a.lat.split(",")))
    win_rows, run_rows = [], []
    used_idp = {}
    for mo in sorted(abi):
        months = sorted(os.path.basename(f)[9:16] for f in glob.glob(os.path.join(a.in_dir, "oco3", "oco3_abp_20??-??.npz"))
                        if SEASON_OF[int(os.path.basename(f)[14:16])] == mo)
        has = all(os.path.exists(os.path.join(a.in_dir, "oco3", f"oco3_idp_{m}.npz")) for m in months)
        use = has if a.idp == "auto" else a.idp == "yes"
        used_idp[mo] = use
        if len(months) != 3:
            print(f"WARNING: OCO-3 season {SEASON[mo]} has months {months}")
        df = pd.concat([load_month(a.in_dir, m, use) for m in months], ignore_index=True)
        month = ",".join(months)
        df = df[df["mode"].isin(["ND", "GL"])]
        usable = (df.qual == 0) & (df.abp <= 1)
        clear = df.abp == 0
        if use:
            usable &= df.idp >= 0
            clear &= df.idp >= 2
        df = df.assign(usable=usable.values, clear=(clear & usable).values)
        ei = np.clip(((df.lat.values + 90) / 0.05).astype(int), 0, ebf.shape[0] - 1)
        ej = np.clip(((df.lon.values + 180) / 0.05).astype(int), 0, ebf.shape[1] - 1)
        inside = (df.lat.values >= lat_lim[0]) & (df.lat.values < lat_lim[1]) & (df.sza.values < a.sza_max)
        df = df.assign(sel=(ebf[ei, ej] >= a.ebf_min if a.surface == "forest" else True) & inside)
        utc = pd.to_datetime(pd.Timestamp("1993-01-01", tz="UTC") + pd.to_timedelta(df.tai93 - 10.0, unit="s"))
        df = df.assign(lst=np.mod(utc.dt.hour + utc.dt.minute / 60 + utc.dt.second / 3600 + df.lon / 15, 24),
                       day=(df.tai93 // 86400).astype(int))
        k1, k3 = abi[mo].sel(size=1), abi[mo].sel(size=3)
        P = {f"abi{n}_{d}": (k[d] / k.valid.where(k.valid > 0)).values
             for n, k in (("2", k1), ("6", k3)) for d in ("strict", "lenient")}
        nseg = 0
        for seg, fi in swaths(df):
            if not seg.sel.any():
                continue
            nseg += 1
            nf = fi.max() + 1
            fp = (seg.sounding_id.values % 10) - 1
            U = np.zeros((nf, 8), bool)
            C = np.zeros((nf, 8), bool)
            S = np.zeros((nf, 8), bool)
            LA = np.full((nf, 8), np.nan)
            LO = np.full((nf, 8), np.nan)
            LS = np.full((nf, 8), np.nan)
            DY = np.zeros((nf, 8), int)
            U[fi, fp], C[fi, fp], S[fi, fp] = seg.usable.values, seg.clear.values, seg.sel.values
            LA[fi, fp], LO[fi, fp], LS[fi, fp], DY[fi, fp] = seg.lat, seg.lon, seg.lst, seg.day
            REG = np.full((nf, 8), "", dtype=object)
            REG[fi, fp] = region_of(seg.lat.values, seg.lon.values)
            for c in range(8):
                cc = C[:, c] & S[:, c] & U[:, c]
                x = np.r_[False, cc, False].astype(np.int8)
                d = np.diff(x)
                for b, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                    run_rows.append(dict(month=mo, frames=e - b, region=REG[b, c]))
            for name, (ka, kc) in WINDOWS.items():
                u = minimum_filter(U, size=(ka, kc), mode="constant", cval=False)
                c = minimum_filter(C, size=(ka, kc), mode="constant", cval=False)
                ok = u & S
                if not ok.any():
                    continue
                ii, jj = np.where(ok)
                la, lo = LA[ii, jj], LO[ii, jj]
                ai = np.floor((la - (alat[0] - dla / 2)) / dla).astype(int)
                aj = np.floor((lo - (alon[0] - dlo / 2)) / dlo).astype(int)
                hb = np.minimum((LS[ii, jj] * 2).astype(int), 47)
                good = (ai >= 0) & (ai < len(alat)) & (aj >= 0) & (aj < len(alon))
                rec = dict(month=np.full(good.sum(), mo), window=name, clear=c[ii, jj][good],
                           region=region_of(la[good], lo[good]),
                           lst=LS[ii, jj][good], day=DY[ii, jj][good])
                for k, v in P.items():
                    rec[k] = v[ai[good], aj[good], hb[good]]
                win_rows.append(pd.DataFrame(rec))
        print(f"{month}: {nseg} swath segments with selected soundings, IDP {'on' if use else 'off'}", flush=True)

    W = pd.concat(win_rows, ignore_index=True)
    R = pd.DataFrame(run_rows)
    RR = R
    tag = a.surface + ("_abp_idp" if all(used_idp.values()) else "_abp")
    os.makedirs(a.plot_dir, exist_ok=True)

    # ------------------------------------------------------------ summary table
    rows = []
    for (mo, name), q in W.groupby(["month", "window"]):
        rows.append(dict(month=mo, season=SEASON[mo], window=name, n_windows=len(q), days=q.day.nunique(),
                         oco3_clear=q.clear.mean(), **{k: np.nanmean(q[k]) for k in q if k.startswith("abi")}))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.in_dir, f"oco3_contiguity_{tag}.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(T.round(3).to_string(index=False))

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for mo in sorted(abi):
        L = R[R.month == mo].frames.values
        if not len(L):
            continue
        km = np.sort(L * FRAME_KM)
        # share of clear soundings that sit in a run of at least x km
        w = np.sort(L)[::-1]
        x = np.arange(1, 30)
        share = [L[L >= n].sum() / L.sum() for n in x]
        ax.plot(x * FRAME_KM, 100 * np.array(share), "-o", ms=3, color=COLORS[mo], label=SEASON[mo])
    ax.axvline(6.9, color="k", ls=":", lw=1)
    ax.set(xlabel="along-track clear run length ≥ x (km)", ylabel="% of clear soundings in such runs",
           title="Along-track contiguity (one footprint column)", xlim=(0, 40))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    names = list(WINDOWS)
    for mo in sorted(abi):
        q = T[T.month == mo].set_index("window").reindex(names)
        ax.plot(range(len(names)), 100 * q.oco3_clear, "-^", color=COLORS[mo], mec="k", mew=0.4, label=SEASON[mo])
    ax.set_xticks(range(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set(ylabel="all-clear windows (%)", title="OCO-3 clear fraction vs window size")
    ax.grid(alpha=0.3)

    ax = axes[2]
    q6 = T[T.window == "3x4 (~6.9x6.8 km)"].set_index("month")
    q1 = T[T.window == "single (1.7x2.3 km)"].set_index("month")
    xs = np.arange(len(q6))
    bw = 0.13
    series = [(q1.oco3_clear, "OCO-3 single sounding", "#bbbbbb", None),
              (q1.abi2_strict, "ABI 2 km strict", "#9ecae1", None), (q1.abi2_lenient, "ABI 2 km lenient", "#c6dbef", "//"),
              (q6.oco3_clear, "OCO-3 3x4 window", "#444444", None),
              (q6.abi6_strict, "ABI 6 km strict", "#08519c", None), (q6.abi6_lenient, "ABI 6 km lenient", "#4292c6", "//")]
    for k, (v, lab, col, h) in enumerate(series):
        ax.bar(xs + (k - 2.5) * bw, 100 * v.values, bw, color=col, hatch=h, edgecolor="k", lw=0.3, label=lab)
    ax.set_xticks(xs, [SEASON[m] for m in q6.index])
    ax.set(ylabel="clear (%)", title="OCO-3 vs ABI at the same samples")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    idp_txt = "ABP + IDP" if all(used_idp.values()) else "ABP only"
    surf = f"forest (EBF ≥ {a.ebf_min:.0f}%)" if a.surface == "forest" else "all scenes"
    fig.suptitle(f"OCO-3 2022 clear-sounding contiguity, {surf}, lat {lat_lim[0]:.0f}..{lat_lim[1]:.0f}, "
                 f"SZA < {a.sza_max:.0f}°, cloud screen: {idp_txt}")
    fig.tight_layout()
    out = os.path.join(a.plot_dir, f"oco3_contiguity_{tag}.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)

    # ------------------------------------------------------------ by forest region
    rows = []
    for (reg, mo, name), q in W[W.region != ""].groupby(["region", "month", "window"]):
        rows.append(dict(region=reg, month=mo, season=SEASON[mo], window=name, n_windows=len(q),
                         days=q.day.nunique(), oco3_clear=q.clear.mean(),
                         **{k: np.nanmean(q[k]) for k in q if k.startswith("abi")}))
    TR = pd.DataFrame(rows)
    for (reg, mo), q in RR[RR.region != ""].groupby(["region", "month"]):
        L = q.frames.values
        TR.loc[(TR.region == reg) & (TR.month == mo), "share_in_runs_ge_6.9km"] = L[L >= 3].sum() / L.sum()
    TR.to_csv(os.path.join(a.in_dir, f"oco3_contiguity_{tag}_by_region.csv"), index=False)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharey=True)
    for ax in axes.flat:
        ax.set_ylim(0, 80)
    series = [("single (1.7x2.3 km)", "oco3_clear", "OCO-3 single sounding", "#bbbbbb", None),
              ("single (1.7x2.3 km)", "abi2_strict", "ABI 2 km strict", "#9ecae1", None),
              ("3x4 (~6.9x6.8 km)", "oco3_clear", "OCO-3 3x4 window (~7 km)", "#444444", None),
              ("3x4 (~6.9x6.8 km)", "abi6_strict", "ABI 6 km strict", "#08519c", None),
              ("3x4 (~6.9x6.8 km)", "abi6_lenient", "ABI 6 km lenient", "#4292c6", "//")]
    bw = 0.16
    for ax, reg in zip(axes.flat, REGIONS):
        q = TR[TR.region == reg]
        mos = sorted(abi)
        days = {m: q[(q.month == m) & (q.window == "3x4 (~6.9x6.8 km)")].days.max() for m in mos}
        for k, (win, col, lab, color, h) in enumerate(series):
            for i, m in enumerate(mos):
                v = q[(q.month == m) & (q.window == win)][col].mean()
                ax.bar(i + (k - 2) * bw, 100 * v, bw, color=color, hatch=h, edgecolor="k", lw=0.3,
                       alpha=1.0 if days[m] >= a.min_days else 0.3, label=lab if i == 0 else None)
        tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        for i, m in enumerate(mos):
            r6 = q[(q.month == m) & (q.window == "3x4 (~6.9x6.8 km)")]
            if len(r6):
                r6 = r6.iloc[0]
                ax.text(i, 0.98, f"{int(r6.days)} days\n{int(r6.n_windows):,} windows", ha="center", va="top",
                        fontsize=7.5, transform=tr, color="k" if r6.days >= a.min_days else "0.5")
        ax.set_xticks(range(len(mos)), [SEASON[m] for m in mos], fontsize=8.5)
        ax.set_title(reg)
        ax.grid(alpha=0.3, axis="y")
    for ax in axes[:, 0]:
        ax.set_ylabel("clear (%)")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle(f"OCO-3 vs ABI by forest region ({surf}, SZA < {a.sza_max:.0f}°, cloud screen: {idp_txt}); "
                 f"faded: < {a.min_days} OCO-3 overpass days")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = os.path.join(a.plot_dir, f"oco3_contiguity_{tag}_by_region.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)
    with pd.option_context("display.width", 220):
        print(TR[TR.window == "3x4 (~6.9x6.8 km)"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
