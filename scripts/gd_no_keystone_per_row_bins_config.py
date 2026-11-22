"""Keystone-free joint-block geometry config with ONE BIN PER DETECTOR ROW and uniform tiles (2026-11-21).

gd_no_keystone_geometry_config.py keeps the keystone run's tiles and pixel-density bin_centers, only widening row
ranges. Those tiles/bins exist because of keystone: a keystone row smears over up to ~10 rows of slit, so tile
half-widths follow 2.2 x the keystone crossing and bins follow the smeared pixel density. Without keystone none
of that applies -- every column of a row images ONE slit position (row eta extent across columns is exactly 0),
and all four bands have the same row spacing (~2.74 km) with FPA1/2/3 offset from FPA0 by at most ~1 row. So the
natural joint-block geometry is:

  * bins     -- one per reference-band (FPA0) row, at that row's keystone-free eta (g_ratio = 1, "solve per row");
  * tiles    -- uniform blocks of --rows-per-tile FPA0 rows (no density weighting), extended by --overlap rows at
                each INTERIOR edge (state bins AND data rows), as build_window_tiles_multiband's overlap does;
  * rows     -- each band's rows are the rows whose keystone-free eta lies inside the tile's bin span, so every
                datum is interpolated between two bins, never extrapolated.

eta_lo/eta_hi are the tile's CORE interval (FPA0 core rows, no overlap), consecutive tiles abutting.
The last block absorbs a remainder shorter than half a tile.

    GEOCARB_NO_KEYSTONE=1 PYTHONPATH=.:<gert> python scripts/gd_no_keystone_per_row_bins_config.py \
        --out geometry_config_fpa0-1-2-3_nokeystone_rowbins_w32.json [--rows-per-tile 32] [--overlap 2]

Run with gd_multiband_window.py --no-keystone --geometry-config <out> --tile <i>.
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--fpas", default="0,1,2,3", help="first entry is the reference band (sets the bins)")
    ap.add_argument("--rows-per-tile", type=int, default=32, help="core FPA0 rows per tile")
    ap.add_argument("--overlap", type=int, default=2, help="rows added at each interior tile edge")
    a = ap.parse_args()
    if os.environ.get("GEOCARB_NO_KEYSTONE") != "1":
        sys.exit("set GEOCARB_NO_KEYSTONE=1 (keystone-free row positions are needed)")
    from geocarb_gert.gd_polynomials import N_PX
    from geocarb_gert.multiband_geometry import band_tables

    fpas = [int(t) for t in a.fpas.split(",")]
    ref = fpas[0]
    tabs = {f: band_tables(f) for f in fpas}
    for f, t in tabs.items():
        ext = float(np.max(t["eta_hi"] - t["eta_lo"]))
        if ext > 1e-12:
            sys.exit(f"FPA{f}: row eta extent across columns is {ext:g}, not 0 -- keystone-free mapping not active?")
    eta_ref = tabs[ref]["eta_c"]
    W, ov = a.rows_per_tile, a.overlap

    starts = list(range(0, N_PX, W))
    if N_PX - starts[-1] < W / 2 and len(starts) > 1:
        starts.pop()                                    # fold a short remainder into the last tile
    cores = [(s, (starts[i + 1] - 1) if i + 1 < len(starts) else N_PX - 1) for i, s in enumerate(starts)]

    tiles, n_rows = [], {f: [] for f in fpas}
    tol = 1e-12
    for i, (c_lo, c_hi) in enumerate(cores):
        b_lo = c_lo - ov if i > 0 else c_lo
        b_hi = c_hi + ov if i + 1 < len(cores) else c_hi
        bins = eta_ref[b_lo:b_hi + 1]
        rows = {}
        for f in fpas:
            idx = np.nonzero((tabs[f]["eta_c"] >= bins[0] - tol) & (tabs[f]["eta_c"] <= bins[-1] + tol))[0]
            rows[str(f)] = [int(idx[0]), int(idx[-1])]
            n_rows[f].append(int(idx[-1] - idx[0] + 1))
        # core interval: midpoints to the neighbouring core rows, so consecutive tiles abut exactly
        e_lo = eta_ref[c_lo] if c_lo == 0 else 0.5 * (eta_ref[c_lo - 1] + eta_ref[c_lo])
        e_hi = eta_ref[c_hi] if c_hi == N_PX - 1 else 0.5 * (eta_ref[c_hi] + eta_ref[c_hi + 1])
        tiles.append(dict(tile=i, eta_lo=float(e_lo), eta_hi=float(e_hi), core_rows_ref=[c_lo, c_hi],
                          rows_by_fpa=rows, bin_centers=[float(v) for v in bins]))

    geom = dict(fpas=fpas, overlap=ov, no_keystone=True, per_row_bins=True, rows_per_tile=W,
                reference_fpa=ref, tiles=tiles)
    json.dump(geom, open(a.out, "w"), indent=1)
    nb = [len(t["bin_centers"]) for t in tiles]
    print(f"wrote {a.out}: {len(tiles)} tiles, bins/tile {min(nb)}-{max(nb)} (total {sum(nb)}, "
          f"{sum(nb) - N_PX} duplicated by overlap)")
    for f in fpas:
        print(f"  FPA{f}: rows/tile {min(n_rows[f])}-{max(n_rows[f])}")


if __name__ == "__main__":
    main()
