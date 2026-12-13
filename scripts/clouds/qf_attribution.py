#!/usr/bin/env python
"""Exact attribution of OCO-3 QF=0 failures among soundings selected for retrieval, by filter, local time, region and
season. OCO-3 v11r Lite, land soundings (land_fraction 100) in the GeoCarb simulation box BOX (35S-20N, 85W-30W,
as geocarb_clear_snr_grid.py).

xco2_quality_flag is a set of thresholds on retrieval / preprocessor covariates; xco2_qf_bitflag records which ones
each sounding failed (bit i = i-th entry of qf_variables, lowest bit first; verified: soundings with bit i set lie
outside the QF=0 range of variable i, the neighbouring bits do not). Read from results/clouds/oco3/oco3_litefilt_*.npz
(oco3_lite_filters.py), joined on sounding_id to oco3_lite_*.npz for land fraction, position, mode.

Filters are grouped (documented in GROUPS) by what they respond to:
  scatter_screen   preprocessor cloud/scattering screens: co2_ratio_bc, h2o_ratio_bc, dp_abp
  cloud_aerosol    retrieved scatterers: aod_water, water_height, aod_ice, ice_height, dws, dws+4*aod_ice, aod_total,
                   dust_height, aod_seasalt
  psurf_profile    retrieved surface pressure / CO2 profile shape: dp_o2a, dp_sco2, dpfrac, co2_grad_del, deltat
  surface          surface / terrain: altitude_stddev, albedo_slope_sco2, blended_albedo, albedo_wco2, s32, windspeed,
                   winspeed-windspeed_apriori
  fit_signal       fit quality / signal: color_slice_noise_ratio_wco2, chi2_wco2, chi2_sco2, eof*, rms_rel_wco2, fs_rel,
                   xco2_uncertainty, max_declocking_o2a, airmass
For each filter and group: "any" = share of selected soundings it flags; "sole" = share flagged by it and nothing
else (outside that group), i.e. the soundings it alone removes. Also the official xco2_qf_simple_bitflag groups.

Outputs: results/clouds/qf_attribution_<table>.csv, results/clouds/qf_attribution.json, plots/clouds/qf_attribution.png
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from plot_tropical_forests_americas import REGIONS  # noqa: E402

GROUPS = {
    "scatter_screen": ["co2_ratio_bc", "h2o_ratio_bc", "dp_abp"],
    "cloud_aerosol": ["aod_water", "water_height", "aod_ice", "ice_height", "dws", "dws+4*aod_ice", "aod_total",
                      "dust_height", "aod_seasalt"],
    "psurf_profile": ["dp_o2a", "dp_sco2", "dpfrac", "co2_grad_del", "deltat"],
    "surface": ["altitude_stddev", "albedo_slope_sco2", "blended_albedo", "albedo_wco2", "s32", "windspeed",
                "winspeed-windspeed_apriori"],
    "fit_signal": ["color_slice_noise_ratio_wco2", "chi2_wco2", "chi2_sco2", "eof2_2_rel", "eof1_3_rel",
                   "abs(eof3_2_rel)", "abs(eof3_1_rel)", "rms_rel_wco2", "fs_rel", "xco2_uncertainty",
                   "max_declocking_o2a", "airmass"],
}
GLABEL = {"scatter_screen": "cloud/scattering pre-screens (CO2, H2O ratio, dp_abp)",
          "cloud_aerosol": "retrieved cloud & aerosol (water, ice, dust, total AOD)",
          "psurf_profile": "retrieved surface pressure / CO2 profile",
          "surface": "surface & terrain (altitude stddev, albedo)",
          "fit_signal": "fit quality & signal"}
GCOLOR = {"scatter_screen": "#2166ac", "cloud_aerosol": "#67a9cf", "psurf_profile": "#ef8a62",
          "surface": "#8c510a", "fit_signal": "#999999"}
SIMPLE = ["direct_exclusion", "signal", "preprocessor", "surface_reflectivity", "cloud_aerosol", "fit_quality",
          "other_retrieval"]
SEASON_OF = {12: 1, 1: 1, 2: 1, 3: 4, 4: 4, 5: 4, 6: 7, 7: 7, 8: 7, 9: 10, 10: 10, 11: 10}
SEASON_NAME = {1: "DJF", 4: "MAM", 7: "JJA", 10: "SON"}
BOX = (-35.0, 20.0, -85.0, -30.0)  # lat0, lat1, lon0, lon1
FOREST_REGIONS = ["Western Amazon", "Eastern Amazon", "Guiana Shield", "Chocó / Pacific Colombia"]


def load():
    parts, names = [], None
    for f in sorted(glob.glob(f"{ROOT}/results/clouds/oco3/oco3_litefilt_*.npz")):
        z = np.load(f)
        nm = list(z["qf_variables"])
        assert names is None or nm == names, f"bit order differs in {f}"
        names = nm
        a = pd.DataFrame({"sounding_id": z["sounding_id"], "qf": z["qf"], "qf_bits": z["qf_bits"],
                          "qf_simple": z["qf_simple"]})
        l = np.load(f.replace("litefilt", "lite"))
        b = pd.DataFrame({c: l[c] for c in ("sounding_id", "lat", "lon", "land", "mode", "sza")})
        d = a.merge(b, on="sounding_id", how="inner")
        assert len(d) == len(a), f"join lost soundings in {f}"
        inbox = (d.lat >= BOX[0]) & (d.lat < BOX[1]) & (d.lon >= BOX[2]) & (d.lon < BOX[3])
        parts.append(d[(d.land == 100) & inbox])
    d = pd.concat(parts, ignore_index=True)
    sid = d.sounding_id.to_numpy()
    ymd, hms = sid // 10**8, (sid // 100) % 10**6
    utc = hms // 10000 + (hms // 100 % 100) / 60 + (hms % 100) / 3600
    d["day"] = ymd
    d["month"] = (ymd // 100 % 100).astype(int)
    d["season"] = d.month.map(SEASON_OF)
    d["hour"] = np.floor((utc + d.lon / 15.0) % 24).astype(int)
    d["region"] = "other land"
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        d.loc[(d.lat >= la0) & (d.lat < la1) & (d.lon >= lo0) & (d.lon < lo1), "region"] = name
    d["zone"] = np.where(d.region.isin(FOREST_REGIONS), "humid tropics", "other land")
    return d, names


def flags(d, names):
    bits = d.qf_bits.to_numpy(np.uint64)
    F = {n: ((bits >> np.uint64(i)) & np.uint64(1)).astype(bool) for i, n in enumerate(names)}
    G = {g: np.zeros(len(d), bool) for g in GROUPS}
    for g, members in GROUPS.items():
        for m in members:
            G[g] |= F[m]
    missing = [n for n in names if not any(n in v for v in GROUPS.values())]
    assert not missing, f"ungrouped filters: {missing}"
    ng = sum(G[g].astype(int) for g in GROUPS)
    S = {k: ((d.qf_simple.to_numpy() >> i) & 1).astype(bool) for i, k in enumerate(SIMPLE)}
    return F, G, ng, S


def table(d, F, G, ng, S, keys):
    cols = {"fail": d.qf.to_numpy() != 0}
    for g in GROUPS:
        cols[f"any_{g}"] = G[g]
        cols[f"sole_{g}"] = G[g] & (ng == 1)
    for k in SIMPLE:
        cols[f"simple_{k}"] = S[k]
    for n, v in F.items():
        cols[f"f_{n}"] = v
    X = pd.DataFrame(cols)
    for k in keys:
        X[k] = d[k].to_numpy()
    t = X.groupby(keys).mean()
    t.insert(0, "n", X.groupby(keys).size())
    return t.reset_index()


def main():
    d, names = load()
    F, G, ng, S = flags(d, names)
    fail = d.qf.to_numpy() != 0
    print(f"{len(d):,} land soundings selected for retrieval, {d.day.nunique()} days, QF!=0 {fail.mean():.3f}",
          flush=True)
    out = {}
    for zone in ("humid tropics", "other land"):
        m = d.zone.to_numpy() == zone
        fm = fail[m]
        r = dict(n=int(m.sum()), fail_rate=float(fm.mean()),
                 n_groups_failed=dict(pd.Series(ng[m][fm]).value_counts(normalize=True).sort_index().round(3)
                                      .rename(str)),
                 groups={g: dict(any=float(G[g][m].mean()), sole=float((G[g] & (ng == 1))[m].mean()))
                         for g in GROUPS},
                 simple={k: float(S[k][m].mean()) for k in SIMPLE},
                 filters={n: float(F[n][m].mean()) for n in names})
        r["filters"] = dict(sorted(r["filters"].items(), key=lambda t: -t[1]))
        out[zone] = r
        print(f"\n== {zone}: n={r['n']:,} fail {r['fail_rate']:.3f}; groups failed per failure {r['n_groups_failed']}")
        for g in GROUPS:
            print(f"  {g:15s} any {r['groups'][g]['any']*100:5.1f}%  sole {r['groups'][g]['sole']*100:5.1f}%")
        print("  top filters:", "; ".join(f"{k} {v*100:.1f}%" for k, v in list(r["filters"].items())[:10]))
    json.dump(dict(qf_variables=names, groups=GROUPS, **out), open(f"{ROOT}/results/clouds/qf_attribution.json", "w"),
              indent=1, default=float)
    tabs = {"hour": table(d, F, G, ng, S, ["zone", "hour"]),
            "season": table(d, F, G, ng, S, ["zone", "season"]),
            "region_season": table(d, F, G, ng, S, ["region", "season"]),
            "zone_season_hour": table(d, F, G, ng, S, ["zone", "season", "hour"])}
    for k, t in tabs.items():
        t[t.n >= 300].to_csv(f"{ROOT}/results/clouds/qf_attribution_{k}.csv", index=False)

    # figure: rows = humid tropics / other land; cols = fail rate + group "any" by hour, group "sole" by hour, season
    h, s = tabs["hour"], tabs["season"]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5), sharey="col")
    for r, zone in enumerate(("humid tropics", "other land")):
        q = h[(h.zone == zone) & h.hour.between(6, 17) & (h.n >= 1000)]
        x = q.hour + 0.5
        a = ax[r, 0]
        a.plot(x, q.fail * 100, "k-", lw=2.5, label="QF≠0 (any filter)")
        for g in GROUPS:
            a.plot(x, q[f"any_{g}"] * 100, "o-", ms=3.5, color=GCOLOR[g], label=GLABEL[g])
        a.set(ylabel=f"{zone}\n% of selected soundings", xlabel="local solar time (h)")
        a.set_title("flagged by each filter group (soundings can fail several)" if r == 0 else "")
        b = ax[r, 1]
        bottom = np.zeros(len(q))
        for g in GROUPS:
            b.bar(x, q[f"sole_{g}"] * 100, bottom=bottom, width=0.85, color=GCOLOR[g])
            bottom += q[f"sole_{g}"].to_numpy() * 100
        b.bar(x, q.fail * 100 - bottom, bottom=bottom, width=0.85, color="#dddddd", label="several groups")
        b.set(xlabel="local solar time (h)")
        b.set_title("failing ONE group only (stacked), grey = several groups" if r == 0 else "")
        c = ax[r, 2]
        qs = s[s.zone == zone]
        xs = np.arange(len(qs))
        w = 0.14
        c.bar(xs - 3 * w, qs.fail * 100, w, color="k", label="QF≠0")
        for k, g in enumerate(GROUPS):
            c.bar(xs + (k - 2) * w, qs[f"any_{g}"] * 100, w, color=GCOLOR[g])
        c.set_xticks(xs, [SEASON_NAME[v] for v in qs.season])
        c.set_title("by season (all hours)" if r == 0 else "")
        for a_ in ax[r]:
            a_.grid(alpha=0.3, axis="y")
    ax[0, 0].legend(fontsize=7.5, frameon=False, loc="upper right")
    ax[0, 1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle(f"Why OCO-3 soundings selected for retrieval fail QF=0 (v11r xco2_qf_bitflag; land, GeoCarb box 35S-20N 85W-30W, "
                 f"{len(d)/1e6:.1f}M soundings, {d.day.nunique()} days)\nhumid tropics = Amazon, Guiana Shield, Chocó "
                 "boxes", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{ROOT}/plots/clouds/qf_attribution.png", dpi=140)
    print("wrote plots/clouds/qf_attribution.png")


if __name__ == "__main__":
    main()
