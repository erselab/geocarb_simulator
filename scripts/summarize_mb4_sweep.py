"""Per-tile summary and recovered-vs-truth errors for a 4-band (FPA0+1+2+3) sweep, matching whichever tiling
`gd_multiband_window.py` actually used to produce it -- keystone-ful (default), keystone-ful with an explicit
`--geometry-config`, or no-keystone (`--geometry-config ..._nokeystone.json --no-keystone`, see
`submit_multiband_sweep.sbatch`'s GEOM=/EXTRA_ARGS=--no-keystone), with or without `--aerosol`.

Reads results/realistic_prior/multiband/mb_fpa0-1-2-3_r0-*_r1-*_r2-*_r3-*_free-<...>_cover_g1.0_etaslit<tags>.pkl
(one per tile) and matches each file to a tile:
  * `--geometry-config` given: matches on the JSON's own per-tile `rows_by_fpa` (tiles from a geometry config
    aren't `build_window_tiles_multiband` windows, unlike summarize_multiband_sweep.py's 2-band case), and tiers
    by each tile's `len(bin_centers)`.
  * no `--geometry-config`: rebuilds the tile list via `build_window_tiles_multiband(fpas, ..., overlap)` (same
    convention as summarize_multiband_sweep.py / `gd_multiband_window.py`'s own default when no config is given),
    matching/tiering on the reference band's (FPA0) row width.
Prints a per-tile table plus rms errors (retrieved and prior) by tier for CO2, CH4, CO, p, h2o, T, and all 4
albedo bands.

    PYTHONPATH=.:<gert> python scripts/summarize_mb4_sweep.py \\
        [--geometry-config geometry_config_fpa0-1-2-3_realistic_nokeystone.json] [--no-keystone] \\
        [--prior realistic] [--noise-seed 1] [--aerosol --aerosol-type smoke] [--overlap 2] [--lmfast]
"""
import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from geocarb_gert import along_slit_scene as als  # noqa: E402
from geocarb_gert.multiband_geometry import build_window_tiles_multiband, geomcfg_tag  # noqa: E402
import gd_joint_block_retrieve as gjr  # noqa: E402

FPAS = (0, 1, 2, 3)


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


GEOM = arg("--geometry-config")
NO_KEYSTONE = "--no-keystone" in sys.argv
PRIOR = arg("--prior", "realistic")
PSUF = "" if PRIOR == "structural" else f"_prior-{PRIOR}"
AEROSOL = "--aerosol" in sys.argv
AEROSOL_TYPE = arg("--aerosol-type")
NOISE_SEED = arg("--noise-seed", "1")
NSUF = f"_noise{NOISE_SEED}" if NOISE_SEED else ""
LMSUF = "_lmfast" if "--lmfast" in sys.argv else ""  # older pre-"--lm-fast-default" runs carry no tag at all
OVERLAP = int(arg("--overlap", "2"))
FREE_TAG = "co2-ch4-co-p-h2o-t-albedo" + ("-amplitude-height" if AEROSOL else "")

if NO_KEYSTONE and not GEOM:
    sys.exit("--no-keystone needs --geometry-config (matches gd_multiband_window.py's own requirement)")

ROWS = [("co2_ppm", None, "CO2 [ppm]"), ("ch4_ppb", None, "CH4 [ppb]"), ("co_ppb", None, "CO [ppb]"),
        ("p_surface_hpa", None, "p [hPa]"), ("h2o_surface_vmr", None, "h2o (vmr)"), ("t_offset_k", None, "T [K]"),
        ("albedo_O2_A", "O2_A", "albedo O2_A"), ("albedo_CO2_weak", "CO2_weak", "albedo CO2_weak"),
        ("albedo_CO2_strong", "CO2_strong", "albedo CO2_strong"), ("albedo_CH4_CO", "CH4_CO", "albedo CH4/CO")]
if AEROSOL:
    ROWS += [("amplitude_aerosol", None, "amp_aer"), ("height_aerosol", None, "height_aer [Pa]")]

#: 2026-09-22 (user: "let's leave out the boundary points when computing tile-scale statistics. We know they
#: aren't well constrained."): see summarize_multiband_sweep.py for the full rationale. Drop each row's
#: first/last position before pooling, everywhere.
DROP_BOUNDARY = True


def tile_key(rows_by_fpa):
    """`rows_by_fpa` as either the JSON's {str(fpa): [lo, hi]} or a pickle's {int(fpa): (lo, hi)} -> a hashable,
    comparable key: a tuple of (lo, hi) tuples in FPAS order."""
    return tuple(tuple(rows_by_fpa[k]) for k in (FPAS if isinstance(next(iter(rows_by_fpa)), int) else map(str, FPAS)))


if GEOM:
    cfg = json.load(open(REPO / GEOM if not Path(GEOM).is_absolute() else GEOM))
    cfg_tiles = cfg["tiles"]
    by_rows = {tile_key(t["rows_by_fpa"]): t["tile"] for t in cfg_tiles}
    size_by_tile = {t["tile"]: len(t["bin_centers"]) for t in cfg_tiles}
    n_tiles = len(cfg_tiles)
    tiers = {"A (bins >= 45)": lambda g: g >= 45, "B (35-45)": lambda g: 35 <= g < 45, "C (< 35)": lambda g: g < 35}
    size_label = "bins"
else:
    built_tiles = build_window_tiles_multiband(FPAS, gjr.MIN_WINDOW, 1.0, OVERLAP)
    by_rows = {tile_key(built_tiles[i].rows): i for i in range(len(built_tiles))}  # .rows is {fpa: (lo, hi)}
    size_by_tile = {i: built_tiles[i].rows[0][1] - built_tiles[i].rows[0][0] + 1 for i in range(len(built_tiles))}
    n_tiles = len(built_tiles)
    tiers = {"A (width >= 35)": lambda w: w >= 35, "B (27-35)": lambda w: 27 <= w < 35, "C (<= 27)": lambda w: w < 27}
    size_label = "width"

pattern = str(REPO / ("results/realistic_prior/multiband/"
                       f"mb_fpa{'-'.join(map(str, FPAS))}_" + "_".join(f"r{f}-*" for f in FPAS)
                       + f"_free-{FREE_TAG}_cover_g1.0_etaslit{PSUF}" + (f"_geomcfg-{geomcfg_tag(GEOM)}" if GEOM else "") + ("_aero" if AEROSOL else "")
                       + (f"_{AEROSOL_TYPE}" if (AEROSOL and AEROSOL_TYPE) else "") + NSUF
                       + ("_nokeystone" if NO_KEYSTONE else "") + LMSUF + ".pkl"))
files = sorted(glob.glob(pattern))
res = {}
for f in files:
    d = pickle.load(open(f, "rb"))
    k = by_rows.get(tile_key(d["rows_by_fpa"]))
    if k is not None:
        res[k] = d
missing = [i for i in range(n_tiles) if i not in res]
print(f"pattern: {pattern}")
print(f"{len(res)}/{n_tiles} tiles present; missing: {missing}\n")


def errs(d, name, label):
    p = d["joint"]["params"][name]
    x = np.asarray(p["positions"]) * als.SLIT_HALF_KM
    if label:
        tr = np.asarray(als.SURFACE_FIELDS["albedo"](x, label))
    elif name in als.SURFACE_FIELDS:
        tr = np.asarray(als.SURFACE_FIELDS[name](x))
    else:
        tr = np.asarray(als.STATE_FIELDS[name](x))
    e, pe = np.asarray(p["values"]) - tr, np.asarray(p["prior"]) - tr
    if DROP_BOUNDARY and e.size > 2:
        e, pe = e[1:-1], pe[1:-1]
    return e, pe


print(f"tile  {size_label:>5s}  n_free  t_solve[s]  rms_resid  FPA0      FPA1      FPA2      FPA3")
for i in sorted(res):
    d = res[i]
    rb = d["resid_rms_by_band"]
    print(f"{i:4d}  {size_by_tile[i]:5d}  {d['n_free']:6d}  {d['t_solve']:9.0f}  {d['resid_rms']:.2e}  "
          + "  ".join(f"{rb[f]:.2e}" for f in FPAS))

print(f"\nrms error, retrieved / prior, by {size_label} tier (all bins pooled, boundary points dropped)")
print(f"{'':18s}" + "".join(f"{lab:>22s}" for _, _, lab in ROWS))
for tn, cond in list(tiers.items()) + [("ALL", lambda s: True)]:
    ids = [i for i in res if cond(size_by_tile[i])]
    line = f"{tn + f' [{len(ids)}]':18s}"
    for name, label, _ in ROWS:
        avail = [i for i in ids if name in res[i]["joint"]["params"]]
        e = np.concatenate([errs(res[i], name, label)[0] for i in avail]) if avail else np.zeros(1)
        pr = np.concatenate([errs(res[i], name, label)[1] for i in avail]) if avail else np.zeros(1)
        line += f"{np.sqrt(np.mean(e ** 2)):>11.3g}/{np.sqrt(np.mean(pr ** 2)):<10.3g}"
    print(line)

worse = {name: 0 for name, _, _ in ROWS}
counted = {name: 0 for name, _, _ in ROWS}
for i in res:
    for name, label, _ in ROWS:
        if name not in res[i]["joint"]["params"]:
            continue
        e, pr = errs(res[i], name, label)
        worse[name] += np.sqrt(np.mean(e ** 2)) > np.sqrt(np.mean(pr ** 2))
        counted[name] += 1
print("\ntiles where the retrieved error exceeds the prior error:",
      {k: f"{v}/{counted[k]}" for k, v in worse.items()})
