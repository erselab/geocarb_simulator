"""Reference map of the named regions used in the cloud study.

- Study domain (GeoCarb box used by the hourly maps, precision and QF attribution): 35 S-20 N, 85-30 W.
- Six forest region boxes, plot_tropical_forests_americas.REGIONS; "humid tropics" = Chocó, Guiana Shield,
  Western and Eastern Amazon (qf_attribution.FOREST_REGIONS, threshold_sweep_patterns.HUMID).
- Shading: MODIS MCD12C1 2022 evergreen broadleaf forest >= 70 % of the 0.05 deg cell (the study's forest mask).
Writes plots/clouds/region_map.png.
"""
import os
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_tropical_forests_americas import REGIONS  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HUMID = ["Chocó / Pacific Colombia", "Guiana Shield", "Western Amazon", "Eastern Amazon"]
DOMAIN = (-35, 20, -85, -30)  # lat0, lat1, lon0, lon1
EXT = (-96, -26, -38, 23)
C_HUMID, C_OTHER, C_FOREST = "#0072B2", "#D55E00", "#A8D5A2"
# label anchor (lon, lat) and alignment for each region; placed outside / beside the boxes to avoid overlaps
LABEL = {
    "Mesoamerica": (-91.5, 19.6, "left", "bottom"),
    "Chocó / Pacific Colombia": (-80.6, 3.0, "right", "center"),
    "Guiana Shield": (-50.4, 7.2, "left", "center"),
    "Western Amazon": (-74.5, -14.4, "left", "bottom"),
    "Eastern Amazon": (-45.6, -2.5, "left", "center"),
    "Atlantic Forest": (-48.6, -24.0, "right", "center"),
}

ebf = xr.open_dataset(os.path.join(REPO, "results", "clouds", "landcover", "mcd12c1_2022_forest.nc")).ebf
ebf = ebf.sel(lat=slice(EXT[2], EXT[3]), lon=slice(EXT[0], EXT[1]))

plt.rcParams.update({"font.size": 12})
fig = plt.figure(figsize=(9, 8))
ax = fig.add_subplot(projection=ccrs.PlateCarree())
ax.set_extent(EXT, crs=ccrs.PlateCarree())
ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "50m"), fc="#EDEDED", ec="none", zorder=0)
f = np.where(ebf.values >= 70, 1.0, np.nan)
ax.pcolormesh(ebf.lon, ebf.lat, f, cmap=ListedColormap([C_FOREST]), vmin=0, vmax=1, transform=ccrs.PlateCarree(),
              zorder=1, rasterized=True)
ax.coastlines("50m", lw=0.6, color="0.35", zorder=2)
ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "110m"), fc="none",
               ec="0.6", lw=0.4, zorder=2)

la0, la1, lo0, lo1 = DOMAIN
ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fc="none", ec="0.15", lw=1.6, ls=(0, (6, 3)), zorder=3,
                       transform=ccrs.PlateCarree()))
ax.text(lo1 - 0.6, la1 - 0.6, "study domain\n35° S–20° N, 85–30° W", ha="right", va="top", fontsize=11,
        color="0.15", zorder=6,
        transform=ccrs.PlateCarree(), path_effects=[pe.withStroke(linewidth=3, foreground="white")])

halo = [pe.withStroke(linewidth=3.5, foreground="white")]
for k, (name, (a0, a1, o0, o1)) in enumerate(REGIONS.items(), start=1):
    col = C_HUMID if name in HUMID else C_OTHER
    ax.add_patch(Rectangle((o0, a0), o1 - o0, a1 - a0, fc=col, alpha=0.08, ec="none", zorder=3,
                           transform=ccrs.PlateCarree()))
    ax.add_patch(Rectangle((o0, a0), o1 - o0, a1 - a0, fc="none", ec=col, lw=2.2, zorder=4,
                           transform=ccrs.PlateCarree()))
    x, y, ha, va = LABEL[name]
    lab = f"{k}  {name}".replace(" / ", " /\n   ") if k == 2 else f"{k}  {name}"
    ax.text(x, y, lab, ha=ha, va=va, fontsize=12, fontweight="bold", color=col, zorder=6,
            transform=ccrs.PlateCarree(), path_effects=halo)

gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.7", xlocs=range(-90, -20, 10), ylocs=range(-30, 30, 10))
gl.top_labels = gl.right_labels = False
ax.legend(handles=[Line2D([], [], color=C_HUMID, lw=2.2, label="humid tropics (regions 2–5)"),
                   Line2D([], [], color=C_OTHER, lw=2.2, label="other forest regions (1, 6)"),
                   Patch(fc=C_FOREST, label="evergreen broadleaf forest ≥ 70 % (MODIS 2022)"),
                   Line2D([], [], color="0.15", lw=1.6, ls=(0, (6, 3)), label="study domain")],
          loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=10, framealpha=0.95)
ax.set_title("Named regions in the cloud-free scene study")
out = os.path.join(REPO, "plots", "clouds", "region_map.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print(out)
