#!/usr/bin/env python
"""Compare the scene-file XCO (GEOS FP cocl) and XH2O (MERRA-2 TQV) with GEOS carbon vNRT (assimilated CO, QW) on the
days with geoscarb_vNRT_xco_<date>.nc. Land cells, daylight scan times, vNRT interpolated to the 0.05 deg grid.
Output: results/clouds/co_h2o_source_comparison.csv, plots/clouds/co_h2o_source_comparison.png
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from geocarb_hourly_scene import interp_grid  # noqa: E402

rows, maps = [], []
for f in sorted(glob.glob(os.path.join(REPO, "results/clouds/geoscarb/geoscarb_vNRT_xco_*.nc"))):
    d = os.path.basename(f)[-11:-3]
    date = f"{d[:4]}-{d[4:6]}-{d[6:]}"
    V = xr.open_dataset(f).load()
    S = xr.open_dataset(os.path.join(REPO, f"results/clouds/geocarb_scene/scene_{date}.nc"))
    lat, lon, L = S.lat.values.astype(float), S.lon.values.astype(float), S.land.values
    for k, t in enumerate(S.time.values):
        sza = S.sza.isel(time=k).values
        m = L & np.isfinite(sza) & (sza < 80)
        if m.sum() < 1000:
            continue
        rec = dict(date=date, utc=pd.Timestamp(t).hour, n=int(m.sum()))
        for g, sv in (("xco", "xco"), ("xh2o", "xh2o")):
            ref = interp_grid(V[g].values, V.time.values, t, V.lat.values, V.lon.values, lat, lon)[m]
            x = S[sv].isel(time=k).values[m]
            ok = np.isfinite(ref) & np.isfinite(x)
            ref, x = ref[ok], x[ok]
            rec.update({f"{g}_ref_mean": ref.mean(), f"{g}_mean": x.mean(), f"{g}_bias": (x - ref).mean(),
                        f"{g}_ratio": x.mean() / ref.mean(), f"{g}_r": np.corrcoef(x, ref)[0, 1],
                        f"{g}_rms_anom": np.sqrt((((x - x.mean()) - (ref - ref.mean())) ** 2).mean()),
                        f"{g}_ref_sd": ref.std(), f"{g}_sd": x.std(), f"{g}_ref_p99": np.percentile(ref, 99),
                        f"{g}_p99": np.percentile(x, 99)})
            if g == "xco" and pd.Timestamp(t).hour == 18:
                fx = S[sv].isel(time=k).values.copy()
                fr = interp_grid(V[g].values, V.time.values, t, V.lat.values, V.lon.values, lat, lon)
                fx[~L], fr[~L] = np.nan, np.nan
                maps.append((date, fr, fx, lat, lon))
        rows.append(rec)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(REPO, "results/clouds/co_h2o_source_comparison.csv"), index=False)
pd.set_option("display.width", 200)
for g in ("xco", "xh2o"):
    c = [f"{g}_{s}" for s in ("ref_mean", "mean", "bias", "ratio", "r", "ref_sd", "sd", "rms_anom", "ref_p99", "p99")]
    print(g)
    print(R.groupby("date")[c].mean().round(3).to_string())
if maps:
    fig, axs = plt.subplots(len(maps), 3, figsize=(13, 4.3 * len(maps)), constrained_layout=True)
    axs = np.atleast_2d(axs)
    cmap = plt.get_cmap("YlOrBr").copy()
    cmap.set_bad("#e4e4e4")
    dmap = plt.get_cmap("RdBu_r").copy()
    dmap.set_bad("#e4e4e4")
    for i, (date, fr, fx, lat, lon) in enumerate(maps):
        hi = np.nanpercentile(fr, 99.5)
        for j, (z, ttl) in enumerate(((fr, "GEOS carbon vNRT CO (assimilated)"), (fx, "GEOS FP cocl"))):
            im = axs[i, j].pcolormesh(lon[::4], lat[::4], z[::4, ::4], cmap=cmap, vmin=40, vmax=hi, shading="nearest")
            axs[i, j].set_title(f"{date} 18 UTC: {ttl}", fontsize=9)
            axs[i, j].set_aspect("equal")
        fig.colorbar(im, ax=axs[i, :2], shrink=0.8, label="XCO (ppb)")
        im = axs[i, 2].pcolormesh(lon[::4], lat[::4], (fx - fr)[::4, ::4], cmap=dmap, vmin=-40, vmax=40, shading="nearest")
        axs[i, 2].set_title("FP - vNRT", fontsize=9)
        axs[i, 2].set_aspect("equal")
        fig.colorbar(im, ax=axs[i, 2], shrink=0.8, label="ppb")
    fig.savefig(os.path.join(REPO, "plots/clouds/co_h2o_source_comparison.png"), dpi=130)
