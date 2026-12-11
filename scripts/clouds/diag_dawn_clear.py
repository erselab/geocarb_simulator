#!/usr/bin/env python
"""Diagnostic: is the low clear fraction at dawn over tropical forests real (fog / low cloud / nocturnal convection
remnants) or a cloud-mask artifact at the day/night terminator?

Input: an ABI run with no solar-zenith cut (--sza-max 180), e.g.
    MONTHS=2022-07 EXTRA_ARGS="--sza-max 180 --every 3 --sizes 1,3 --out-dir results/clouds/diag" \
        sbatch --array=0 scripts/clouds/submit_abi_clear.sbatch
At night the Enterprise cloud mask uses IR tests only; if clouds are already present at 03-05 LST the dawn minimum
is physical, if the night is clear and cloud appears only at sunrise the dawn minimum is a terminator artifact.
Output: plots/clouds/diag_dawn_clear_<month>.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from plot_tropical_forests_americas import REGIONS, box_mask, forest_on_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--diag", default="results/clouds/diag/abi_2022/abi_clear_goes16_2022-07.nc")
ap.add_argument("--prod", default="results/clouds/abi_2022/abi_clear_goes16_2022-07.nc")
ap.add_argument("--landcover", default="results/clouds/landcover/mcd12c1_2022_forest.nc")
ap.add_argument("--ebf-min", type=float, default=70.0)
ap.add_argument("--size", type=int, default=3)
a = ap.parse_args()
d, p = xr.open_dataset(a.diag), xr.open_dataset(a.prod)
lat, lon = d.lat.values, d.lon.values
forest = forest_on_grid(xr.open_dataset(a.landcover).ebf, lat, lon) >= a.ebf_min
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
for ax, (name, box) in zip(axes.flat, REGIONS.items()):
    m = xr.DataArray(box_mask(lat, lon, box, forest), dims=("lat", "lon"))
    for ds, lab, ls in ((d, "no SZA cut (day + night)", "-"), (p, "production (SZA < 80°)", "--")):
        t = ds.sel(size=a.size).where(m).sum(("lat", "lon"))
        ok = t.valid > 0.05 * float(t.valid.max())
        h = t.hour.values
        for v, c in (("strict", "k"), ("lenient", "tab:blue")):
            f = (t[v] / t.valid).where(ok)
            ax.plot(h, 100 * f, ls, color=c, lw=1.6, label=f"{v}, {lab}")
    ax.axvspan(0, 6, color="0.85", zorder=0)
    ax.axvspan(18, 24, color="0.85", zorder=0)
    ax.set(title=name, xlim=(0, 24), xticks=range(0, 25, 3))
    ax.grid(alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("local solar time (h)   [grey: night]")
for ax in axes[:, 0]:
    ax.set_ylabel(f"clear {2 * a.size} km footprints (%)")
axes[0, 0].legend(fontsize=7.5)
fig.suptitle(f"{d.attrs['month']}: ABI clear fraction through day and night, forest cells (EBF ≥ {a.ebf_min:.0f}%)")
fig.tight_layout()
out = f"plots/clouds/diag_dawn_clear_{d.attrs['month']}.png"
fig.savefig(out, dpi=140)
print("wrote", out)
