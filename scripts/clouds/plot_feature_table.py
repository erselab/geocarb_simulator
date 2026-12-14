"""Tables (as figures, sized for a 16:9 slide) of the screening-model inputs: those in the final models and those tried
and dropped. The kept list is read from the saved final model (window_inst_qf0_all_c02.joblib; every final target and
size uses the same 49 inputs); the dropped ones from the MERRA-2 variant (window_inst_qf0_all_m2_c02) and the
monthly-climatology model (E5). Writes plots/clouds/feature_table_kept.png and feature_table_dropped.png.
"""
import os
import textwrap

import joblib
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MOD = os.path.join(REPO, "results", "clouds", "models")
W_IN, H_IN = 9.4, 3.55   # slide figure box (inches): drawn at final size so 10 pt here is 10 pt on the slide
COLS = [("Group", 1.55), ("Inputs", 3.65), ("What they represent", 4.15)]
FS = 10

KEPT = [
    ("Geometry, time (6)", "sza, cos_sza, lst, month, glint, land_min",
     "Solar zenith angle and its cosine; local solar time; month; OCO-3 glint vs nadir mode; smallest land "
     "fraction of the window's soundings"),
    ("Satellite (1)", "goes19", "1 for GOES-19 scans (from Apr 2025), 0 for GOES-16: absorbs the two cloud masks' "
     "different cloud rates"),
    ("Land cover (3)", "modis_ebf_pct, modis_forest_pct, modis_water_pct",
     "MODIS 2022 % evergreen broadleaf forest, all forest and water"),
    ("Surface albedo (11)", "alb_bsa_b2/b6/b7, alb_wsa_b7, alb_snow_pct, sig_b2/b6/b7, sig_b6_min, sig_b7_min, "
     "alb_bsa_b7_min, alb_quality_max",
     "MODIS 8-day albedo at 0.86 / 1.64 / 2.13 µm; sig = albedo × cos SZA (signal level); window minima; snow %; "
     "worst albedo quality"),
    ("ABI cloud mask at the scan (14)", "inst_clear_b3/5/7/11/21, inst_lclear_b3/7/21, inst_all3, inst_all5, "
     "inst_dcloud, inst_good_b7, inst_acm_c",
     "Clear fraction in 3–21 pixel boxes (2 km pixels; strict, and lenient = 'probably clear' allowed); box all "
     "clear; distance to cloud; good-pixel fraction; centre-pixel mask"),
    ("ABI band-2 texture (14)", "c02_mean, c02_std (b7/15/31), c02_cv, c02_rng (b15/31), c02_max_b15, "
     "c02_bright (b7/15/31)",
     "0.64 µm, 0.5 km reflectance in 3.5 / 7.5 / 15.5 km boxes: mean, std, std/mean, p90–p10, max, fraction "
     "brighter than the local dark surface + 0.05"),
]
DROPPED = [
    ("ABI monthly climatology (4)", "abi2_strict, abi2_lenient, abi6_strict, abi6_lenient",
     "Monthly clear probability at the window's 0.25° cell and half-hour local time. Replaced by the scan itself: "
     "Brier skill 0.23 → 0.59 (7 km, selected, 2022)"),
    ("MERRA-2 hourly (27)", "TOTEXTTAU, TOTANGSTR, DU/OC/BC/SU/SSEXTTAU, CLDLOW/MID/HGH/TOT, TAULOW/MID/HGH, "
     "TQV, TQI, TQL, PS, U10M, V10M, WS10, T2M, OMEGA500, CLDPRS, PBLH, PRECCON, PRECTOT",
     "Aerosol optical depth by species, cloud fraction and optical depth by level, column water, surface met. "
     "+0.01–0.02 Brier skill, but over forest it lowers the P ≥ 0.5 count ratio (0.74 → 0.69); kept only as a "
     "variant (_m2_c02)"),
    ("Stored, never inputs", "lat, lon, inst_dt_min, c02_dt_min",
     "Window position and the scan-time offset, kept for matching and diagnostics only"),
]


def wrap_to(ax, text, width_in, **kw):
    """Greedy word wrap using measured text widths (inches)."""
    r = ax.figure.canvas.get_renderer()
    def w(t):
        bb = ax.text(0, 0, t, **kw).get_window_extent(renderer=r)
        ax.texts[-1].remove()
        return bb.width / ax.figure.dpi
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if cur and w(cand) > width_in:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    return lines + [cur]


def draw(rows, out, status, color):
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=250)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(H_IN, 0)
    ax.axis("off")
    lh = FS * 1.22 / 72
    x0 = [sum(w for _, w in COLS[:i]) + 0.05 for i in range(len(COLS))]
    y = 0.03
    for i, (name, _) in enumerate(COLS):
        ax.text(x0[i], y + lh * 0.7, name, fontsize=FS, fontweight="bold", va="center")
    ax.text(W_IN - 0.05, y + lh * 0.7, status, fontsize=FS, fontweight="bold", va="center", ha="right", color=color)
    y += lh * 1.4
    ax.plot([0.05, W_IN - 0.05], [y, y], color="0.3", lw=0.8)
    for r, row in enumerate(rows):
        styles = [dict(fontsize=FS, fontweight="bold"), dict(fontsize=FS, color="0.25"), dict(fontsize=FS)]
        wrapped = [wrap_to(ax, t, COLS[i][1] - 0.15, **styles[i]) for i, t in enumerate(row)]
        n = max(len(w) for w in wrapped)
        h = n * lh + 0.07
        if r % 2 == 0:
            ax.add_patch(plt.Rectangle((0.05, y), W_IN - 0.1, h, color="#EAF1F7", lw=0))
        for i, w in enumerate(wrapped):
            st = dict(styles[i])
            if i == 0:
                st["color"] = color
            ax.text(x0[i], y + 0.035, "\n".join(w), va="top", linespacing=1.22, **st)
        y += h
    if y > H_IN:
        raise SystemExit(f"{out}: table height {y:.2f} in > {H_IN} in; shorten text")
    fig.savefig(out)
    from PIL import Image  # crop the unused space below the table
    im = Image.open(out)
    im.crop((0, 0, im.width, min(im.height, int((y + 0.05) * fig.dpi)))).save(out)
    print(out, f"height {y:.2f} of {H_IN} in")


kept = list(joblib.load(os.path.join(MOD, "window_inst_qf0_all_c02.joblib"))["features"])
m2 = list(joblib.load(os.path.join(MOD, "window_inst_qf0_all_m2_c02.joblib"))["features"])
assert len(kept) == 49 and sum(int(r[0].rsplit("(", 1)[1].rstrip(")")) for r in KEPT) == 49
assert len([f for f in m2 if f.startswith("m2_")]) == 27
draw(KEPT, os.path.join(REPO, "plots", "clouds", "feature_table_kept.png"), "In final model: yes (49)",
     "#0072B2")
draw(DROPPED, os.path.join(REPO, "plots", "clouds", "feature_table_dropped.png"), "In final model: no",
     "#D55E00")
