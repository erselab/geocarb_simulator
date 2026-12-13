#!/usr/bin/env python
"""Local-time coverage of OCO-3 3x4 windows (good-L1b land, SZA < 80) by month and by season, Dec 2021-Nov 2022.

Counts distinct overpass days per (month, local solar hour) and per (season, hour), for all land in the GeoCarb
domain, the tropical Americas forest (EBF >= 70%, lat -30..25) and each forest region. ISS precession moves the local
time of a given latitude through the day in ~2 months, so one month sees only part of the diurnal cycle.

Input: results/clouds/predictor/windows_inst/windows_3x4_????-??.parquet. Output: plots/clouds/oco3_diurnal_coverage.png,
results/clouds/oco3_diurnal_coverage.csv
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from plot_tropical_forests_americas import REGIONS  # noqa: E402
from prototype_qf_predictor import SEASON_OF, SEASON_NAME, region_of  # noqa: E402

W = pd.concat([pd.read_parquet(f, columns=["lat", "lon", "lst", "day", "month", "modis_ebf_pct", "n_clear"])
               for f in sorted(glob.glob("results/clouds/predictor/windows_inst/windows_3x4_????-??.parquet"))])
W["hour"] = np.floor(W.lst).astype(int)
W["season"] = W.month.map(SEASON_OF)
W["region"] = region_of(W.lat.values, W.lon.values)
forest = (W.modis_ebf_pct >= 70) & W.lat.between(-30, 25)
MONTHS = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
HOURS = range(6, 19)
MN = dict(zip(MONTHS, ["Dec 21", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov"]))


def days(df, key, keys):
    t = df.groupby([key, "hour"]).day.nunique().unstack(fill_value=0)
    return t.reindex(index=keys, columns=list(HOURS), fill_value=0)


sets = {"All land (domain)": W, "Tropical Americas forest (EBF ≥ 70%)": W[forest]}
rows = []
for name, df in sets.items():
    for key, keys in (("month", MONTHS), ("season", list(SEASON_NAME))):
        t = days(df, key, keys)
        for k in keys:
            for h in HOURS:
                rows.append(dict(set=name, by=key, key=k, hour=h, days=int(t.loc[k, h])))
for reg in REGIONS:
    t = days(W[forest & (W.region == reg)], "season", list(SEASON_NAME))
    for k in SEASON_NAME:
        for h in HOURS:
            rows.append(dict(set=reg, by="season", key=k, hour=h, days=int(t.loc[k, h])))
T = pd.DataFrame(rows)
T.to_csv("results/clouds/oco3_diurnal_coverage.csv", index=False)

fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(3, 6, height_ratios=[1.5, 0.75, 0.75], hspace=0.5, wspace=0.35)
cmap = plt.get_cmap("viridis").copy()
cmap.set_under("white")


def heat(ax, t, ylabels, title, vmax):
    im = ax.imshow(t.values, aspect="auto", cmap=cmap, vmin=0.5, vmax=vmax, origin="upper",
                   extent=(HOURS[0], HOURS[-1] + 1, len(t), 0))
    for i in range(t.shape[0]):
        for j, h in enumerate(HOURS):
            v = t.values[i, j]
            if v:
                ax.text(h + 0.5, i + 0.5, v, ha="center", va="center", fontsize=7,
                        color="w" if v < 0.6 * vmax else "k")
    ax.set_yticks(np.arange(len(t)) + 0.5, ylabels, fontsize=8)
    ax.set_xticks(range(HOURS[0], HOURS[-1] + 2, 2))
    ax.set_xlabel("local solar time (h)", fontsize=8)
    ax.set_title(title, fontsize=9.5)
    return im


for c, (name, df) in enumerate(sets.items()):
    t = days(df, "month", MONTHS)
    im = heat(fig.add_subplot(gs[0, 3 * c:3 * c + 3]), t, [MN[m] for m in MONTHS],
              f"{name}: overpass days per month and local hour", 30 if c == 0 else 12)
for c, (name, df) in enumerate(sets.items()):
    t = days(df, "season", list(SEASON_NAME))
    heat(fig.add_subplot(gs[1, 3 * c:3 * c + 3]), t, list(SEASON_NAME.values()),
         f"{name}: overpass days per season and local hour", 80 if c == 0 else 30)
for c, reg in enumerate(REGIONS):
    t = days(W[forest & (W.region == reg)], "season", list(SEASON_NAME))
    ax = fig.add_subplot(gs[2, c])
    heat(ax, t, list(SEASON_NAME.values()), reg, 15)
    ax.tick_params(labelsize=7)
fig.suptitle("OCO-3 local-time coverage, Dec 2021-Nov 2022: number of distinct overpass days with 3x4 windows (~7 km) on land, good L1b, SZA < 80° (blank = none; colour scales differ by panel)",
             fontsize=12)
os.makedirs("plots/clouds", exist_ok=True)
fig.savefig("plots/clouds/oco3_diurnal_coverage.png", dpi=130, bbox_inches="tight")
print("wrote plots/clouds/oco3_diurnal_coverage.png")
for name in sets:
    print(f"\n{name}, days by month x hour")
    print(days(sets[name], "month", MONTHS).rename(index=MN).to_string())
    print(days(sets[name], "season", list(SEASON_NAME)).rename(index=SEASON_NAME).to_string())
for reg in REGIONS:
    print(f"\n{reg}")
    print(days(W[forest & (W.region == reg)], "season", list(SEASON_NAME)).rename(index=SEASON_NAME).to_string())
