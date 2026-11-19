"""Derive the geometry config for a keystone-free run from a keystone run's config (2026-11).

Same tiles, same bin_centers; only each band's ROW RANGE changes. With keystone, a detector row's pixels span
~up to 20 km of slit (rows_crossed up to ~10), and a tile's rows reach its outer bins through that spread.
Without keystone every row images one slit position, so the same rows cover a NARROWER ground interval and
the outer bins would be seen by no data at all (up to 5 bins per tile, 23.5 km, for the 4-band tiling).
Here each band's row range is widened to the smallest range whose keystone-free coverage contains the
ground interval that band's ORIGINAL rows covered with keystone -- same ground, same bins, so the two runs
differ only in the smearing. Ranges are clamped to the detector (rows 0..1023); any tile where that clamp
leaves a gap is reported.

    PYTHONPATH=.:<gert> python scripts/gd_no_keystone_geometry_config.py \
        --in geometry_config_fpa0-1-2-3_realistic.json --out geometry_config_fpa0-1-2-3_realistic_nokeystone.json
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _row_eta_extent(flag: bool) -> dict:
    """{fpa: (eta_lo[row], eta_hi[row])} over every column, computed in a child process so the
    environment switch (read at call time, lru-cached tables) is clean."""
    code = (
        "import json,sys,numpy as np; sys.path.insert(0,%r)\n"
        "from geocarb_gert.multiband_geometry import band_tables\n"
        "print(json.dumps({f: [band_tables(f)['eta_lo'].tolist(), band_tables(f)['eta_hi'].tolist()] for f in range(4)}))\n"
    ) % str(REPO)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("GEOCARB_NO_KEYSTONE", None)
    if flag:
        env["GEOCARB_NO_KEYSTONE"] = "1"
    out = subprocess.run([sys.executable, "-c", code], check=True, env=env, capture_output=True, text=True).stdout
    return {int(k): (np.asarray(v[0]), np.asarray(v[1])) for k, v in json.loads(out).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    geom = json.load(open(a.inp))
    ks, nk = _row_eta_extent(False), _row_eta_extent(True)
    n_rows_added, gaps = 0, []
    for t in geom["tiles"]:
        new = {}
        for fs, (lo, hi) in t["rows_by_fpa"].items():
            f = int(fs)
            want_lo, want_hi = ks[f][0][lo:hi + 1].min(), ks[f][1][lo:hi + 1].max()   # keystone ground coverage
            e_lo, e_hi = nk[f]                                                       # keystone-free row extents
            cand_lo = np.nonzero(e_lo <= want_lo)[0]
            cand_hi = np.nonzero(e_hi >= want_hi)[0]
            nlo = int(cand_lo.max()) if cand_lo.size else 0
            nhi = int(cand_hi.min()) if cand_hi.size else 1023
            nlo, nhi = min(nlo, lo), max(nhi, hi)                                    # never narrower than before
            if e_lo[nlo] > want_lo + 1e-12 or e_hi[nhi] < want_hi - 1e-12:
                gaps.append((t["tile"], f, round(float(max(e_lo[nlo] - want_lo, want_hi - e_hi[nhi])) * 1400.0, 2)))
            n_rows_added += (lo - nlo) + (nhi - hi)
            new[fs] = [nlo, nhi]
        t["rows_by_fpa_keystone"] = t["rows_by_fpa"]
        t["rows_by_fpa"] = new
    geom["no_keystone"] = True
    geom["derived_from"] = str(a.inp)
    json.dump(geom, open(a.out, "w"), indent=1)
    nbt = sum(len(t["rows_by_fpa"]) for t in geom["tiles"])
    print(f"wrote {a.out}: {len(geom['tiles'])} tiles, {n_rows_added} rows added over {nbt} band-tiles "
          f"(mean {n_rows_added / nbt:.1f} per band-tile)")
    print(f"coverage gaps after clamping to the detector: {gaps if gaps else 'none'}")


if __name__ == "__main__":
    main()
