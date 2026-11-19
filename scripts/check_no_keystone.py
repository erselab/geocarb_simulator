"""Checks for the keystone-free GD mapping ($GEOCARB_NO_KEYSTONE / gd_multiband_window.py --no-keystone).

Runs two child processes (flag off / on, since the switch is an environment variable read at call time and
the band tables are lru-cached per process) and compares:
  * flag OFF reproduces the plain polynomial evaluation bit for bit (the default path is untouched);
  * flag ON: keystone is exactly zero (rows_crossed == 0, within-row eta spread == 0, band_tables k_eta == 0)
    for all four FPAs, the wavelength map is bit-identical to OFF (smile kept), slit_eta_reference is
    identical, and eta at each row's long-wavelength reference column is identical (so tiles and bins
    keep their meaning);
  * the 4-band geometry config's bins all fall inside the eta range its rows cover with keystone removed.

    PYTHONPATH=.:<gert> python scripts/check_no_keystone.py [--geometry-config geometry_config_fpa0-1-2-3_realistic.json]
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

CHILD = r"""
import pickle, sys, numpy as np
sys.path.insert(0, %(repo)r)
from geocarb_gert import gd_polynomials as gp
from geocarb_gert.multiband_geometry import band_tables
cols = np.arange(gp.N_PX, dtype=float)
out = {"flag": gp.no_keystone()}
for f in range(gp.N_FPA):
    rows = np.arange(gp.N_PX, dtype=float)
    lam = np.empty((gp.N_PX, gp.N_PX)); s = np.empty((gp.N_PX, gp.N_PX))
    for i in range(gp.N_PX):
        lam[i], s[i] = gp.xy_to_wavelength_slit(f, cols, np.full(gp.N_PX, float(i)))
    c = gp._coeffs()
    XX, YY = np.meshgrid(cols, rows)
    out[f] = dict(lam=lam, s=s, rows_crossed=gp.rows_crossed(f, rows), eta_ref=gp.slit_eta_reference(f),
                  col_long=gp._long_wl_col(f), k_eta=band_tables(f)["k_eta"],
                  raw_s=gp._poly2d(c[f"B{f}"], XX, YY), raw_lam=gp._poly2d(c[f"A{f}"], XX, YY))
pickle.dump(out, open(sys.argv[1], "wb"))
"""


def run_child(flag: bool, path: Path) -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("GEOCARB_NO_KEYSTONE", None)
    if flag:
        env["GEOCARB_NO_KEYSTONE"] = "1"
    subprocess.run([sys.executable, "-c", CHILD % dict(repo=str(REPO)), str(path)], check=True, env=env)
    return pickle.load(open(path, "rb"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry-config", default=str(REPO / "geometry_config_fpa0-1-2-3_realistic.json"))
    ap.add_argument("--tmp", default=None, help="scratch directory for the two child-process dumps (default: a new temp dir)")
    a = ap.parse_args()
    if not a.tmp:
        import tempfile
        a.tmp = tempfile.mkdtemp(prefix="check_no_keystone_")
    off = run_child(False, Path(a.tmp) / "nk_off.pkl")
    on = run_child(True, Path(a.tmp) / "nk_on.pkl")
    assert not off["flag"] and on["flag"]
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + msg)

    from geocarb_gert.gd_polynomials import eta_of_s
    for f in range(4):
        o, n = off[f], on[f]
        check(np.array_equal(o["s"], o["raw_s"]) and np.array_equal(o["lam"], o["raw_lam"]),
              f"FPA{f} flag OFF: mapping bit-identical to the raw polynomials")
        check(np.array_equal(n["lam"], o["lam"]), f"FPA{f} flag ON: wavelength map (smile) bit-identical")
        check(np.max(np.abs(n["rows_crossed"])) == 0.0,
              f"FPA{f} flag ON: rows_crossed == 0 (OFF max {np.max(o['rows_crossed']):.2f})")
        check(np.max(np.ptp(n["s"], axis=1)) == 0.0, f"FPA{f} flag ON: within-row slit spread == 0")
        check(np.max(np.abs(n["k_eta"])) == 0.0, f"FPA{f} flag ON: band_tables k_eta == 0")
        check(n["eta_ref"] == o["eta_ref"], f"FPA{f} flag ON: slit_eta_reference unchanged {o['eta_ref']}")
        cl = int(o["col_long"])
        check(np.array_equal(n["s"][:, cl], o["s"][:, cl]),
              f"FPA{f} flag ON: slit position at long-wl column {cl} unchanged for every row")
        shift = np.abs(eta_of_s(f, n["s"][:, 512]) - eta_of_s(f, o["s"][:, 512])) * 1400.0
        print(f"     FPA{f}: centre-column ground position moves by up to {shift.max():.1f} km (median {np.median(shift):.1f})")

    # Tile coverage: with the no-keystone config (rows widened by gd_no_keystone_geometry_config.py), each band's
    # keystone-free rows must cover at least the ground interval its ORIGINAL rows covered with keystone.
    geom = json.load(open(a.geometry_config))
    if "rows_by_fpa_keystone" not in geom["tiles"][0]:
        print(f"NOTE {a.geometry_config} is a keystone config (no rows_by_fpa_keystone): skipping the coverage check; "
              "derive the no-keystone one with scripts/gd_no_keystone_geometry_config.py")
    else:
        bad, worst, edge = 0, 0.0, []
        for t in geom["tiles"]:
            for fs, (lo, hi) in t["rows_by_fpa"].items():
                f = int(fs)
                klo, khi = t["rows_by_fpa_keystone"][fs]
                want = eta_of_s(f, off[f]["s"][klo:khi + 1, :])
                have = eta_of_s(f, on[f]["s"][lo:hi + 1, :])
                g_lo = max(have.min() - want.min(), 0.0) * 1400.0
                g_hi = max(want.max() - have.max(), 0.0) * 1400.0
                # a gap on a side whose row range already sits at the detector edge (row 0 / 1023) is ground that
                # only keystone smearing made visible -- outside the keystone-free field of view, not a tiling error
                if g_lo > 0 and lo == 0:
                    edge.append((t["tile"], f, round(g_lo, 1))); g_lo = 0.0
                if g_hi > 0 and hi == 1023:
                    edge.append((t["tile"], f, round(g_hi, 1))); g_hi = 0.0
                worst = max(worst, g_lo, g_hi)
                bad += (g_lo > 0) or (g_hi > 0)
        check(bad == 0, f"{len(geom['tiles'])} tiles: every band's keystone-free rows cover its keystone ground interval "
                        f"({bad} band-tiles short, worst {worst:.2f} km)")
        print(f"     detector-edge gaps (ground only keystone made visible; expected): {edge}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
