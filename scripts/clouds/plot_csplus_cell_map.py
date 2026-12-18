"""Map of the 1 deg cells used in the Cloud Score+ reproduction of Frankenberg et al. (2024).

Left: 2021 cells checked against the paper's own per-date values (development cells used to settle the method, and
the held-out validation cells). Right: 2022 cells at OCO-3 sites used to calibrate the ABI cloud models (priority
and lower-priority batches). Cells are drawn from their south-west corner (Frankenberg S2_<lat>_<lon> naming); a
filled square means the result file is in results/clouds/csplus, an open one that it is still queued. The 505 Amazon
cells of the paper are drawn in light grey.

  python scripts/clouds/plot_csplus_cell_map.py
"""
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.lines import Line2D

DEV = [(-3, -62), (-8, -72), (2, -59)]
VAL = [(-15, -67), (-12, -54), (-7, -65), (-6, -53), (-3, -63), (-2, -60), (1, -62), (2, -67), (2, -54), (3, -57),
       (5, -54), (7, -59)]
PRIO = [(-12, -54), (-11, -58), (-7, -55), (-6, -61), (-3, -51), (0, -55), (1, -60), (2, -58), (2, -55), (4, -62),
        (5, -54), (7, -62), (-15, -68), (-12, -74), (-8, -74), (-8, -67), (-5, -71), (-3, -65), (-1, -73), (1, -68)]
ALL22 = [(-15, -68), (-12, -74), (-12, -68), (-12, -54), (-11, -58), (-8, -74), (-8, -67), (-8, -62), (-8, -55),
         (-8, -54), (-7, -74), (-7, -72), (-7, -71), (-7, -61), (-7, -55), (-6, -72), (-6, -61), (-6, -56), (-6, -54),
         (-5, -73), (-5, -71), (-5, -56), (-3, -70), (-3, -65), (-3, -51), (-2, -58), (-1, -73), (-1, -56), (0, -73),
         (0, -72), (0, -55), (1, -73), (1, -72), (1, -68), (1, -60), (1, -56), (1, -54), (2, -68), (2, -58), (2, -56),
         (2, -55), (3, -54), (3, -52), (4, -62), (4, -57), (4, -53), (5, -54), (6, -62), (6, -60), (7, -62)]
LOW = [c for c in ALL22 if c not in PRIO]
COASTAL = [(5, -54), (7, -62), (7, -59)]

INK, MUTED, BLUE, VERM, GREEN, BLACK = "#222222", "#666666", "#0072B2", "#D55E00", "#009E73", "#000000"
D = "results/clouds/csplus"


def tag(v):
    return f"{'m' if v < 0 else ''}{abs(v)}p0"


def done(c, suffix):
    return any(os.path.exists(f"{D}/csplus_repro_{tag(c[0])}_{tag(c[1])}_{s}.csv") for s in suffix)


def square(ax, c, color, filled, lw=1.6):
    ax.add_patch(mpatches.Rectangle((c[1], c[0]), 1, 1, transform=ccrs.PlateCarree(), lw=lw, ec=color,
                                    fc=color if filled else "none", alpha=0.85 if filled else 1, zorder=4))


def main():
    ds = xr.open_dataset("results/clouds/cell_hours/abi_cell_hours_2022-06.nc")
    amz = list(zip(ds.cell_lat.values, ds.cell_lon.values))
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.6), subplot_kw={"projection": ccrs.PlateCarree()})
    for ax in axs:
        ax.set_extent([-80, -44, -18, 10], ccrs.PlateCarree())
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), fc="#EEF3F7", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.6, ec="#888888")
        ax.add_feature(cfeature.BORDERS.with_scale("110m"), lw=0.5, ec="#AAAAAA", ls=":")
        for la, lo in amz:
            ax.add_patch(mpatches.Rectangle((lo, la), 1, 1, transform=ccrs.PlateCarree(), lw=0.3, ec="#C8C8C8",
                                            fc="#F2F2F2", zorder=1))
        gl = ax.gridlines(draw_labels=True, lw=0.3, color="#DDDDDD", xlocs=range(-80, -40, 5), ylocs=range(-20, 15, 5))
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 8, "color": MUTED}

    ax = axs[0]
    for c in DEV:
        square(ax, c, BLACK, done(c, ["2021_jjas"]))
    for c in VAL:
        square(ax, c, GREEN, done(c, ["2021_val"]))
    ax.set_title("2021: reproduction checked against the paper's per-date values", loc="left", fontsize=10.5, color=INK)
    nv = sum(done(c, ['2021_val']) for c in VAL)
    h0 = [Line2D([], [], marker="s", ls="", ms=9, mfc=BLACK, mec=BLACK, label="Development (Jun-Sep 2021, method tuned here)"),
          Line2D([], [], marker="s", ls="", ms=9, mfc=GREEN, mec=GREEN, label=f"Validation, all of 2021: done ({nv})"),
          Line2D([], [], marker="s", ls="", ms=9, mfc="none", mec=GREEN, mew=1.6, label=f"Validation: queued ({len(VAL) - nv})")]

    bx = axs[1]
    for c, col in [(x, VERM) for x in LOW] + [(x, BLUE) for x in PRIO]:
        square(bx, c, col, done(c, ["2022_oco3"]))
    for c in COASTAL:
        if c in ALL22:
            bx.plot(c[1] + 0.5, c[0] + 1.6, marker="v", ms=6, color=INK, transform=ccrs.PlateCarree(), zorder=5)
    npd = sum(done(c, ["2022_oco3"]) for c in PRIO); nld = sum(done(c, ["2022_oco3"]) for c in LOW)
    bx.set_title("2022: OCO-3 cells used to calibrate the ABI cloud models", loc="left", fontsize=10.5, color=INK)
    h1 = [Line2D([], [], marker="s", ls="", ms=9, mfc=BLUE, mec=BLUE, label=f"Priority: done ({npd})"),
          Line2D([], [], marker="s", ls="", ms=9, mfc="none", mec=BLUE, mew=1.6, label=f"Priority: queued ({len(PRIO) - npd})"),
          Line2D([], [], marker="s", ls="", ms=9, mfc=VERM, mec=VERM, label=f"Lower priority: done ({nld})"),
          Line2D([], [], marker="s", ls="", ms=9, mfc="none", mec=VERM, mew=1.6, label=f"Lower priority: queued ({len(LOW) - nld})"),
          Line2D([], [], marker="v", ls="", ms=6, color=INK, label="Coastal, left out of calibration")]
    for a, h in ((ax, h0), (bx, h1)):
        a.legend(handles=h + [mpatches.Patch(fc="#F2F2F2", ec="#C8C8C8", label="Frankenberg et al. 2024 cells (505)")],
                 loc="upper left", bbox_to_anchor=(0, -0.06), ncol=2, fontsize=8, frameon=False)
    fig.text(0.01, 0.015, "Squares are 1\u00b0 cells drawn from their south-west corner. Cloud Score+ cs_cdf < 0.65, "
             "2 km window, clear if < 0.2 % cloudy (Frankenberg et al. 2024 method).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs("plots/clouds", exist_ok=True)
    fig.savefig("plots/clouds/csplus_cell_map.png", dpi=150)


if __name__ == "__main__":
    main()
