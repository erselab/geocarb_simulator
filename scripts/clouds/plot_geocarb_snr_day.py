#!/usr/bin/env python
"""Maps of SNR of clear scenes for one day of geocarb_clear_snr_grid.py output.

Per band (rows) and local-solar-time bin (columns, plus the whole day): P(clear)-weighted mean SNR of the clear scenes
in each 0.25 deg cell, i.e. sum(P x SNR) / sum(P) over the cell's land footprints and the ABI scans in that hour.
The SNR model is clear-sky (it does not depend on clouds), so SNR is only drawn where clear scenes are reasonably
likely: cells whose mean P(clear) over the bin is below --min-frac (default 0.1) are blank.

  python scripts/clouds/plot_geocarb_snr_day.py --file results/clouds/geocarb_snr/grid85W_2022-07-12.nc
Output: plots/clouds/geocarb_snr_day_<date>.png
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
from plot_tropical_forests_americas import REGIONS  # noqa: E402

VMAX = {"O2A": 500, "WCO2": 450, "SCO2": 300, "CH4CO": 250}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default="results/clouds/geocarb_snr/grid85W_2022-07-12.nc")
    ap.add_argument("--hours", default="7-9,9-11,11-13,13-15,15-17", help="local solar time bins")
    ap.add_argument("--min-frac", type=float, default=0.1, help="blank SNR where mean P(clear) is below this")
    a = ap.parse_args()
    ds = xr.open_dataset(a.file)
    bins = [tuple(map(int, h.split("-"))) for h in a.hours.split(",")] + [(0, 24)]
    bands = list(ds.band.values)
    ext = (float(ds.lon[0]) - 0.125, float(ds.lon[-1]) + 0.125, float(ds.lat[0]) - 0.125, float(ds.lat[-1]) + 0.125)
    fig, axes = plt.subplots(len(bands) + 1, len(bins), figsize=(3.3 * len(bins), 3.0 * (len(bands) + 1)),
                             constrained_layout=True, squeeze=False)
    for c, (h0, h1) in enumerate(bins):
        sl = slice(h0, h1 - 1)
        p = ds.lst_p12.sel(hour=sl).sum("hour")
        n = ds.lst_n.sel(hour=sl).sum("hour")
        lab = "whole day" if (h0, h1) == (0, 24) else f"{h0:02d}-{h1:02d} LST"
        frac = p / n.where(n > 0)
        for r, b in enumerate(bands + ["clear"]):
            ax = axes[r, c]
            if b == "clear":
                v = (p / n.where(n > 0)).values
                cm = plt.get_cmap("viridis").copy()
                cm.set_under("black")  # below --min-frac: the cells left blank in the SNR rows
                im = ax.imshow(v, origin="lower", extent=ext, vmin=a.min_frac, vmax=0.8, cmap=cm)
                ttl = f"clear fraction, {lab} (black < {a.min_frac:g})"
            else:
                v = (ds[f"lst_p12_snr_{b}"].sel(hour=sl).sum("hour") / p.where(frac >= a.min_frac)).values
                im = ax.imshow(v, origin="lower", extent=ext, vmin=0, vmax=VMAX.get(b, 400), cmap="magma")
                ttl = f"{b} SNR of clear scenes, {lab}"
            ax.set_facecolor("#d9d9d9")
            for name, (la0, la1, lo0, lo1) in REGIONS.items():
                ax.plot([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0], color="w", lw=0.5, ls="--")
            ax.set_title(ttl, fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == len(bins) - 1:
                fig.colorbar(im, ax=axes[r, :], shrink=0.85, label="SNR" if b != "clear" else "mean P(clear)",
                             extend="min" if b == "clear" else "neither")
    fig.suptitle(f"GeoCarb-size land footprints viewed from {abs(ds.attrs['sat_lon']):.0f}°W, every ABI scan on "
                 f"{ds.attrs['date']}: P(clear)-weighted SNR of clear scenes per 0.25° cell (blank: mean P(clear) < "
                 f"{a.min_frac:g}, water, or night)", fontsize=10.5)
    out = f"plots/clouds/geocarb_snr_day_{ds.attrs['date']}.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
