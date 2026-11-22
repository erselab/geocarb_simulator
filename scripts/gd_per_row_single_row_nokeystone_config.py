"""Derive a keystone-free per-row geometry config with exactly ONE detector row per band per tile (2026-11-21).

gd_no_keystone_geometry_config.py widens each band's rows to cover the ground the keystone rows covered.
That is right for wide joint-block tiles, but applied to a per-row config it turns each single-row tile
into a 2-12 row window (median ~6) feeding one G=1 state value -- no longer a per-row retrieval.
Without keystone every column of a row images one slit position, so a true 1-D per-row retrieval uses
one row: here, for each tile and band, the row whose keystone-free eta (center column) is nearest the
tile's bin center. Same tiles, same bin_centers as the input per-row config.

Must run with GEOCARB_NO_KEYSTONE=1 so band_tables gives keystone-free row positions:
    GEOCARB_NO_KEYSTONE=1 PYTHONPATH=.:<gert> python scripts/gd_per_row_single_row_nokeystone_config.py \
        --in geometry_config_fpa0-1-2-3_realistic_per_row.json \
        --out geometry_config_fpa0-1-2-3_realistic_per_row_nokeystone_1row.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="keystone-ful per-row config (1 row per band per tile)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.environ.get("GEOCARB_NO_KEYSTONE") != "1":
        sys.exit("set GEOCARB_NO_KEYSTONE=1 (keystone-free row positions are needed)")
    from geocarb_gert.multiband_geometry import band_tables

    geom = json.load(open(a.inp))
    if geom.get("no_keystone"):
        sys.exit("--in must be the keystone-ful per-row config")
    tabs = {f: band_tables(f) for f in geom["fpas"]}
    n_same, n_tot, offsets, dist = 0, 0, [], []
    for t in geom["tiles"]:
        bc = float(t["bin_centers"][0])
        new = {}
        for fs, (lo, hi) in t["rows_by_fpa"].items():
            tb = tabs[int(fs)]
            r = int(np.argmin(np.abs(tb["eta_c"] - bc)))
            # keystone-free rows have zero eta extent across columns, so judge by distance in row spacings
            dist.append(abs(tb["eta_c"][r] - bc) / tb["spacing"])
            new[fs] = [r, r]
            n_tot += 1
            n_same += int(r == lo == hi)
            offsets.append(r - lo)
        t["rows_by_fpa_keystone"] = t["rows_by_fpa"]
        t["rows_by_fpa"] = new
    geom["no_keystone"] = True
    geom["single_row"] = True
    geom["derived_from"] = str(a.inp)
    json.dump(geom, open(a.out, "w"), indent=1)
    off = np.asarray(offsets)
    print(f"wrote {a.out}: {len(geom['tiles'])} tiles, {n_tot} band-tiles")
    print(f"chosen row == keystone row in {n_same}/{n_tot}; offset (new - keystone) min {off.min()} max {off.max()} "
          f"|offset|>1 in {(np.abs(off) > 1).sum()}")
    dist = np.asarray(dist)
    print(f"|chosen row eta - bin center| in row spacings: median {np.median(dist):.3f} max {dist.max():.3f} "
          f"(>0.5 in {(dist > 0.5).sum()})")


if __name__ == "__main__":
    main()
