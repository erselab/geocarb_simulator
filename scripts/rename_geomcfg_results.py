"""One-off migration (2026-11-21): give existing 4-band no-keystone `_geomcfg` results the config-specific tag
that gd_multiband_window.py now writes (`_geomcfg-<config stem minus 'geometry_config_'>`).

Before this, every --geometry-config run was tagged plain `_geomcfg`, so the joint-block, widened per-row and
single-row per-row no-keystone sweeps all saved as `..._geomcfg_noise1_nokeystone_lmfast.pkl`, distinguished only
by their row-range tags -- a later config reusing a row set would have silently overwritten an older result.

Each file is matched to its config by the `rows_by_fpa` stored INSIDE the pickle (not the filename) against every
candidate config's tiles; a file matching no config or more than one is reported and left alone, as is any file
whose new name already exists. Dry run by default; --apply renames.

    python scripts/rename_geomcfg_results.py            # dry run: prints the plan + any problems
    python scripts/rename_geomcfg_results.py --apply

Scope: only mb_fpa0-1-2-3 *_nokeystone* files with the old plain tag. The older single-band geomcfg sweeps
(fpa1/fpa2/fpa3) are left as-is: plot_error_histograms.py, plot_error_pairplots.py, compare_albedo_codepaths.py
and plot_singleband_vs_multiband.py hardcode their names, and those finished runs have no collision.
"""
import argparse
import glob
import json
import pickle
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from geocarb_gert.multiband_geometry import geomcfg_tag  # noqa: E402  same tag function the writer uses

DIR = REPO / "results/realistic_prior/multiband"
CONFIGS = [
    "geometry_config_fpa0-1-2-3_realistic_nokeystone.json",
    "geometry_config_fpa0-1-2-3_realistic_per_row_nokeystone.json",
    "geometry_config_fpa0-1-2-3_realistic_per_row_nokeystone_1row.json",
]


def key(rows_by_fpa):
    return tuple(sorted((int(f), int(lo), int(hi)) for f, (lo, hi) in rows_by_fpa.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    owners = {}   # row-set key -> set of config names containing it
    for c in CONFIGS:
        for t in json.load(open(REPO / c))["tiles"]:
            owners.setdefault(key(t["rows_by_fpa"]), set()).add(c)

    files = sorted(glob.glob(str(DIR / "mb_fpa0-1-2-3_*_geomcfg_*nokeystone*.pkl")))
    plan, problems = [], []
    for f in files:
        d = pickle.load(open(f, "rb"))
        if not d.get("no_keystone"):
            problems.append((f, "pickle says no_keystone=False"))
            continue
        cs = owners.get(key(d["rows_by_fpa"]), set())
        if len(cs) != 1:
            problems.append((f, f"rows match {len(cs)} configs: {sorted(cs)}"))
            continue
        (cfg,) = cs   # do not pop: the set is shared by every file with this row set (e.g. noise0 + noise1)
        new = re.sub(r"_geomcfg(?=_)", f"_geomcfg-{geomcfg_tag(cfg)}", Path(f).name, count=1)
        if new == Path(f).name or (DIR / new).exists():
            problems.append((f, f"target unchanged or already exists: {new}"))
            continue
        if len(new) > 255:
            problems.append((f, f"new name too long ({len(new)})"))
            continue
        plan.append((f, DIR / new, cfg))

    from collections import Counter
    print(f"{len(files)} old-tag 4-band no-keystone files; {len(plan)} to rename; {len(problems)} problems")
    for (c, noise), n in sorted(Counter((cfg, re.search(r"_geomcfg(_noise\d+)?", Path(f).name).group(1) or "noise0")
                                        for f, _, cfg in plan).items()):
        print(f"  {n:4d}  {geomcfg_tag(c)}  {noise}")
    for f, why in problems:
        print("  PROBLEM", Path(f).name, "--", why)
    if plan:
        print("example:", Path(plan[0][0]).name, "\n     ->", plan[0][1].name)
    if problems:
        sys.exit("not renaming anything while problems remain")
    if a.apply:
        for f, new, _ in plan:
            Path(f).rename(new)
        print(f"renamed {len(plan)} files")
    else:
        print("dry run; pass --apply to rename")


if __name__ == "__main__":
    main()
