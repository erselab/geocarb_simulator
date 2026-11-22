"""Why is the no-keystone joint-block posterior sigma ~4x the single-row per-row sigma? (2026-11-21)

Same tiles (8, 16, 24 of geometry_config_fpa0-1-2-3_nokeystone_rowbins_w32.json), noise1, three arms:
  baseline  -- albedo on the anchor grid (4 per row), along-slit PSF FWHM 1.5 rows
  albbins   -- albedo on the gas bin grid (--albedo-grid bins): does albedo's extra freedom inflate gas sigma?
  psf0.5    -- along-slit PSF FWHM 0.5 rows (--psf-fwhm-px 0.5): does PSF mixing of neighbouring rows couple adjacent
               bins (the -0.7 posterior neighbour correlation)?
Per arm and field: median posterior sigma, RMSE vs truth, RMS(err/sigma), median adjacent-bin posterior correlation.
Interior bins only (first/last bin of each tile dropped), as in posterior_sigma_comparison.py.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/scratch/scrowel3_lab/gert")
from geocarb_gert import along_slit_scene as als  # noqa: E402
from geocarb_gert.multiband_geometry import geomcfg_tag  # noqa: E402

DIR = REPO / "results/realistic_prior/multiband"
CFG = "geometry_config_fpa0-1-2-3_nokeystone_rowbins_w32.json"
TILES = [int(t) for t in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["8", "16", "24"])]
ARMS = {"baseline": "", "albbins": "_albbins", "psf0.5": "_psf0.5"}
FIELDS = ["co2_ppm", "ch4_ppb", "co_ppb", "p_surface_hpa", "h2o_surface_vmr", "t_offset_k", "albedo_O2_A",
          "albedo_CO2_weak"]
ALB = {"albedo_O2_A": "O2_A", "albedo_CO2_weak": "CO2_weak"}


def truth_of(name, x_km):
    if name in ALB:
        return np.asarray(als.SURFACE_FIELDS["albedo"](x_km, ALB[name]))
    return np.asarray(als.STATE_FIELDS[name](x_km))


def phys_jac(p):
    return {"scale": np.asarray(p["prior"], float), "log": np.asarray(p["values"], float)}.get(
        p["kind"], np.ones(len(p["positions"])))


tiles = {t["tile"]: t for t in json.load(open(REPO / CFG))["tiles"]}
res = {}
for arm, suf in ARMS.items():
    acc = {n: {"sig": [], "err": [], "lag1": []} for n in FIELDS}
    for i in TILES:
        rr = "_".join(f"r{f}-{lo}-{hi}" for f, (lo, hi) in sorted(tiles[i]["rows_by_fpa"].items(), key=lambda kv: int(kv[0])))
        f = DIR / (f"mb_fpa0-1-2-3_{rr}_free-co2-ch4-co-p-h2o-t-albedo_cover_g1.0_etaslit_prior-realistic"
                   f"_geomcfg-{geomcfg_tag(CFG)}_noise1_nokeystone_lmfast{suf}.pkl")
        if not f.exists():
            print(f"{arm}: missing tile {i} ({f.name})")
            continue
        j = pickle.load(open(f, "rb"))["joint"]
        C = np.asarray(j["cov"], float)
        for n in FIELDS:
            p = j["params"][n]
            a, b = j["slices"][n]
            Cb = C[a:b, a:b]
            sd = np.sqrt(np.diag(Cb))
            s = sd * np.abs(phys_jac(p))
            pos, vals = np.asarray(p["positions"], float), np.asarray(p["values"], float)
            sl = slice(1, -1)
            acc[n]["sig"].append(s[sl])
            acc[n]["err"].append(vals[sl] - truth_of(n, pos[sl] * als.SLIT_HALF_KM))
            acc[n]["lag1"].append(np.diag(Cb / np.outer(sd, sd), 1)[1:-1])
    res[arm] = {n: {k: np.concatenate(v) if v else np.array([]) for k, v in d.items()} for n, d in acc.items()}

print(f"tiles {TILES}")
print(f"{'field':16s} {'arm':9s} {'med_sigma':>10s} {'rmse':>10s} {'rms(z)':>7s} {'lag1':>6s}  sigma/baseline")
for n in FIELDS:
    base = np.median(res["baseline"][n]["sig"]) if res["baseline"][n]["sig"].size else np.nan
    for arm in ARMS:
        d = res[arm][n]
        if not d["sig"].size:
            continue
        ms = np.median(d["sig"])
        print(f"{n:16s} {arm:9s} {ms:10.4g} {np.sqrt(np.mean(d['err'] ** 2)):10.4g} "
              f"{np.sqrt(np.mean((d['err'] / d['sig']) ** 2)):7.2f} {np.median(d['lag1']):+6.2f}  {ms / base:5.2f}")
    print()
