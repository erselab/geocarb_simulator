"""Export a geometry config whose "tiles" are single detector rows -- one reference-band (FPA0 by
default) row per tile, with every other band's matched row via `cross_band.nearest_row_pairing_multi`,
and `bin_centers` a single eta value (that row's own). Loaded through `gd_multiband_window.py`'s
existing `--geometry-config --tile i` path exactly like a normal (wide) tile: `bin_centers_override`
there has no `G >= 2` floor, so a 1-element `bin_centers` genuinely solves G=1 -- one free state value
per row, with no neighbor-sharing/smoothing -- using the SAME forward model, free-parameter list,
prior, aerosol and `--no-keystone` handling as the joint block sweep (`solve_window_multiband`), not a
separate retrieval implementation. This is the "run it independently, 1D, per row" arm for a final
head-to-head comparison against the joint-block (wide-tile) sweep (2026-11-20, user: "I am thinking
now that a final comparison would be running the retrieval in 1D mode across all the rows
independently").

Feed the output through `gd_no_keystone_geometry_config.py` unchanged to get the no-keystone variant
(that script's row-widening logic is already generic over tile width, keystone-ful or not) --
no new code needed there.

    PYTHONPATH=.:<gert> python scripts/gd_export_per_row_geometry_config.py \
        --fpas 0,1,2,3 --row-step 2 --out geometry_config_fpa0-1-2-3_realistic_per_row.json
    PYTHONPATH=.:<gert> python scripts/gd_no_keystone_geometry_config.py \
        --in geometry_config_fpa0-1-2-3_realistic_per_row.json \
        --out geometry_config_fpa0-1-2-3_realistic_per_row_nokeystone.json
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from geocarb_gert.cross_band import nearest_row_pairing_multi  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fpas", default="0,1,2,3")
    ap.add_argument("--row-step", type=int, default=2,
                    help="subsample the reference band's rows (same convention as gd_per_row_retrieve.py's "
                         "own --row-step) -- keeps the per-row array size manageable; 1 = every row")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fpas = [int(t) for t in a.fpas.split(",")]
    ref = fpas[0]

    pairing = nearest_row_pairing_multi(fpas, rows_ref=None)  # every row 0..1023, then subsample below
    n_valid = len(pairing["rows"][ref])
    idx = list(range(0, n_valid, a.row_step))
    print(f"{n_valid} rows survive the {len(fpas)}-band intersection ({pairing['n_dropped']} dropped); "
          f"{len(idx)} tiles after --row-step {a.row_step}")

    tiles = []
    for i, k in enumerate(idx):
        eta = float(pairing["eta"][ref][k])
        tiles.append(dict(tile=i, eta_lo=eta, eta_hi=eta,
                          rows_by_fpa={str(f): [int(pairing["rows"][f][k])] * 2 for f in fpas},
                          bin_centers=[eta]))

    json.dump(dict(fpas=fpas, row_step=a.row_step, per_row=True, tiles=tiles), open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(tiles)} single-row tiles")


if __name__ == "__main__":
    main()
