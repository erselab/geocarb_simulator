"""Schematic of the OCO-3 'windows' used as GeoCarb-footprint analogues, and the training-set size per window shape.

Panels a-d: the same 6-frame x 8-footprint OCO-3 swath segment (sounding ~1.7 km across x ~2.3 km along track) with
an ILLUSTRATIVE (hand-placed) pattern of soundings that fail the screen, tiled into the fixed, non-overlapping windows
of prototype_window_predictor.windows_of (frames x footprints = 1x1, 1x2, 2x2, 3x4). A window passes only if every
one of its soundings passes. Panel e: matched training windows per shape and the observed QF=0 pass rate, read from
results/clouds/models/window_inst_qf0_all[_<shape>]_c02.json.
Writes plots/clouds/oco3_window_schematic.png.
"""
import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DX, DY = 1.7, 2.3  # km: one footprint across track, one frame along track
NF, NC = 6, 8
CLOUDY = {(0, 6), (0, 7), (1, 6), (1, 7), (2, 7), (3, 5), (4, 2), (5, 1), (5, 2)}  # (frame, footprint), illustrative
SHAPES = [(1, 1), (1, 2), (2, 2), (3, 4)]
SIZE = {(1, 1): "~2 km", (1, 2): "~3 km", (2, 2): "~4 km", (3, 4): "~7 km"}
PASS, FAIL, CLOUD = "#0072B2", "#5B6770", "#B9C0C6"


def model_meta(shape):
    tag = "" if shape == (3, 4) else f"_{shape[0]}x{shape[1]}"
    with open(os.path.join(REPO, "results", "clouds", "models", f"window_inst_qf0_all{tag}_c02.json")) as f:
        return json.load(f)


plt.rcParams.update({"font.size": 11})
fig = plt.figure(figsize=(16, 5.4), constrained_layout=True)
gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.35])
for k, (fa, fc) in enumerate(SHAPES):
    ax = fig.add_subplot(gs[k])
    for f in range(NF):
        for c in range(NC):
            ax.add_patch(Rectangle((c * DX, f * DY), DX, DY, fc=CLOUD if (f, c) in CLOUDY else "white",
                                   ec="0.75", lw=0.6))
    n_pass = n_win = 0
    for f0 in range(0, NF, fa):
        for c0 in range(0, NC, fc):
            ok = not any((f, c) in CLOUDY for f in range(f0, f0 + fa) for c in range(c0, c0 + fc))
            n_pass += ok
            n_win += 1
            ax.add_patch(Rectangle((c0 * DX + 0.12, f0 * DY + 0.12), fc * DX - 0.24, fa * DY - 0.24,
                                   fc=PASS if ok else "none", alpha=0.18 if ok else 1, ec="none"))
            ax.add_patch(Rectangle((c0 * DX + 0.12, f0 * DY + 0.12), fc * DX - 0.24, fa * DY - 0.24, fc="none",
                                   ec=PASS if ok else FAIL, lw=2.2 if ok else 1.2, ls="-" if ok else "--"))
    n = fa * fc
    ax.set_title(f"{'abcd'[k]}) {fa}×{fc} = {n} sounding{'s' if n > 1 else ''} ({SIZE[(fa, fc)]})\n"
                 f"{fc * DX:.1f} × {fa * DY:.1f} km · {n_pass} of {n_win} pass", fontsize=11)
    ax.set_xlim(-0.2, NC * DX + 0.2)
    ax.set_ylim(-0.2, NF * DY + 0.2)
    ax.set_aspect("equal")
    ax.set_xticks([0, 4 * DX, 8 * DX], ["0", f"{4 * DX:.1f}", f"{8 * DX:.1f}"])
    ax.set_yticks([0, 3 * DY, 6 * DY], ["0", f"{3 * DY:.1f}", f"{6 * DY:.1f}"])
    ax.set_xlabel("across track (km), 8 footprints")
    if k == 0:
        ax.set_ylabel("along track (km), 6 frames")
    for s in ax.spines.values():
        s.set_visible(False)
fig.legend(handles=[Patch(fc="white", ec="0.6", label="sounding passes"),
                    Patch(fc=CLOUD, ec="0.6", label="sounding fails (illustrative pattern)"),
                    Patch(fc=PASS, alpha=0.35, ec=PASS, lw=2, label="window passes: every sounding passes"),
                    Patch(fc="none", ec=FAIL, ls="--", label="window fails")],
           loc="lower left", bbox_to_anchor=(0.0, -0.13), ncol=4, frameon=False)

ax = fig.add_subplot(gs[4])
meta = [model_meta(s) for s in SHAPES]
nwin = [m["n_windows"] / 1e6 for m in meta]
ax.bar(range(4), nwin, width=0.6, color=PASS)
for i, (m, s) in enumerate(zip(meta, SHAPES)):
    ax.text(i, nwin[i] + 0.8, f"{nwin[i]:.1f} M\nQF=0: {100 * m['clear_rate']:.1f} %", ha="center", va="bottom",
            fontsize=9)
ax.set_xticks(range(4), [f"{s[0]}×{s[1]}\n{s[0] * s[1]} sdg\n{SIZE[s]}" for s in SHAPES])
ax.set_ylim(0, 52)
ax.set_ylabel("windows (millions)")
ax.set_title(f"e) Matched training windows\n(land, {min(m['n_days'] for m in meta):,}–"
             f"{max(m['n_days'] for m in meta):,} overpass days)", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)

out = os.path.join(REPO, "plots", "clouds", "oco3_window_schematic.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print(out, [round(x, 2) for x in nwin], [m["n_days"] for m in meta])
