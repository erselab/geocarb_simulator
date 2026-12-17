"""Plot spectroscopy_error_shapes.py output: plots/clouds/spectroscopy_error_shapes_{rscale,wco2wide}.png."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
res = np.load("results/clouds/spectroscopy_error_shapes.npy", allow_pickle=True).item()
BLUE, VERM, GREY, INK, MUTED = "#0072B2", "#D55E00", "#8C8C8C", "#222222", "#666666"
BANDS = ["O\u2082 A", "Weak CO\u2082", "Strong CO\u2082", "CH\u2084 / CO"]
GAS = ["o2", "co2", "co2", "ch4"]; GLAB = {"o2": "O\u2082", "co2": "CO\u2082", "ch4": "CH\u2084", "h2o": "H\u2082O"}
ZOOM = [(0.7640, 0.7660), (1.6020, 1.6045), (2.0600, 2.0630), (2.3200, 2.3240)]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#BBBBBB", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

def panel(ax, b, key, runs, cols, zoom=None, label=True):
    for run, c in zip(runs, cols):
        d = res[run]; m = d["band"] == b
        wl, z = d["wl"][m], d[key][m] / d["sig"][m]
        o = np.argsort(wl); wl, z = wl[o], z[o]
        if zoom: k = (wl >= zoom[0]) & (wl <= zoom[1]); wl, z = wl[k], z[k]
        grey = c == GREY
        ax.plot(wl, z, color=c, lw=(0.8 if not zoom else 1.4), ls="--" if grey else "-", marker=None if (grey or not zoom) else "o", ms=2.5, label=run, zorder=3 if grey else 2)
        if label and not zoom:
            tot = np.sqrt(np.sum((d[key][m] / d["sig"][m]) ** 2))
            ax.text(0.99, 0.06 + 0.11 * runs.index(run), f"{run}: \u221a\u03a3(\u0394y/\u03c3)\u00b2 = {tot:.0f}",
                    transform=ax.transAxes, va="bottom", ha="right", fontsize=7.5, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.axhline(0, color="#DDDDDD", lw=0.6, zorder=0); ax.grid(False)

# Figure 1: R x1 vs R x0.5, all four bands
runs, cols = ["R x1", "R x0.5"], [BLUE, VERM]
fig, axs = plt.subplots(4, 3, figsize=(13, 11), gridspec_kw={"width_ratios": [1, 1, 0.6]})
for b in range(4):
    gs = GAS[b]
    panel(axs[b, 0], b, (gs, "S"), runs, cols)
    panel(axs[b, 1], b, (gs, "W"), runs, cols)
    panel(axs[b, 2], b, (gs, "W"), runs, cols, zoom=ZOOM[b])
    axs[b, 0].set_ylabel(f"{BANDS[b]}\n\u0394y / noise", color=INK)
    axs[b, 0].set_title(f"{GLAB[gs]} line intensity +1 %", fontsize=9, loc="left", color=INK)
    axs[b, 1].set_title(f"{GLAB[gs]} line width +2 %", fontsize=9, loc="left", color=INK)
    axs[b, 2].set_title(f"width +2 %, zoom", fontsize=9, loc="left", color=INK)
for ax in axs[-1]: ax.set_xlabel("Wavelength (\u00b5m)", color=INK)
h, l = axs[0, 0].get_lines()[:2], runs
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.98, 0.995))
fig.suptitle("Spectral signature of spectroscopy errors (truth perturbed, Amazon-like clear scene, noise = ~2 km footprint, 10 s)",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.text(0.01, 0.005, "Width +2 % emulated by looking up the Voigt tables at 1.02 p. The tables have no O\u2082 CIA or line mixing, so those errors are not shown. "
         "Text: total signal over the band, before any retrieval absorbs it.", fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.015, 1, 0.97))
fig.savefig("plots/clouds/spectroscopy_error_shapes_rscale.png", dpi=150)

# Figure 2: weak CO2 band, wide-band options; CH4 and CO2 and H2O perturbations
runs, cols = ["R x1", "wide wCO2, R kept", "wide wCO2, same pixels"], [GREY, BLUE, VERM]
keys = [("ch4", "S"), ("ch4", "W"), ("co2", "S"), ("co2", "W"), ("h2o", "W")]
names = ["CH\u2084 intensity +1 %", "CH\u2084 width +2 %", "CO\u2082 intensity +1 %", "CO\u2082 width +2 %", "H\u2082O width +2 %"]
fig, axs = plt.subplots(5, 2, figsize=(13, 12), gridspec_kw={"width_ratios": [1.6, 0.6]})
for i, (k, nmz) in enumerate(zip(keys, names)):
    panel(axs[i, 0], 1, k, runs, cols)
    panel(axs[i, 1], 1, k, runs, cols, zoom=(1.6645, 1.6680) if k[0] == "ch4" else (1.6020, 1.6045))
    axs[i, 0].set_title(nmz, fontsize=9, loc="left", color=INK); axs[i, 0].set_ylabel("\u0394y / noise", color=INK)
    axs[i, 1].set_title("zoom", fontsize=9, loc="left", color=INK)
for ax in axs[-1]: ax.set_xlabel("Wavelength (\u00b5m)", color=INK)
fig.legend(axs[0, 0].get_lines()[:3], runs, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.98, 0.995))
fig.suptitle("Weak CO\u2082 band: spectroscopy-error signatures for the widened band (1.590\u20131.675 \u00b5m)",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig("plots/clouds/spectroscopy_error_shapes_wco2wide.png", dpi=150)
