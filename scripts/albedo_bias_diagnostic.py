"""Where does the no-keystone albedo bias (~1.85 sigma, same with/without noise) come from? (2026-11-23)

Per run, per albedo anchor: error vs truth, posterior sigma, averaging-kernel diagonal A_ii, whether the anchor is
in the tile's pad (outside the gas-bin span) or its core, and its distance to the nearest data row of its own band.
Also the prior-pull prediction  x_hat - x_t ~= (I - A)(x_a - x_t) + G eps  over the FULL state: if the bias is prior
pull, err - (I-A)(x_a-x_t) should look like noise (rms(err_resid/sigma) ~ <1, and ~0 for noise-free runs).
State is packed (joint_state.apply): scale value = prior*x, absolute value = x.
"""
import glob, json, os, pickle, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), "/scratch/scrowel3_lab/gert"]
os.environ.setdefault("GEOCARB_NO_KEYSTONE", "1")
from geocarb_gert import along_slit_scene as als  # noqa: E402
from geocarb_gert.instrument import GEOCARB_BANDS  # noqa: E402
from geocarb_gert.multiband_geometry import band_tables  # noqa: E402

D = REPO / "results/realistic_prior/multiband"
ALB = {f"albedo_{GEOCARB_BANDS[f][0]}": f for f in range(4)}
RUNS = {
    "JB 3-row bins, albedo L=1km": ("*rowbins3_w33_noise1_nokeystone_lmfast_albcorr1.pkl", None),
    "JB 3-row bins": ("*rowbins3_w33_noise1_nokeystone_lmfast.pkl", "geometry_config_fpa0-1-2-3_nokeystone_rowbins3_w33.json"),
    "JB 1-row bins": ("*rowbins_w32_noise1_nokeystone_lmfast.pkl", "geometry_config_fpa0-1-2-3_nokeystone_rowbins_w32.json"),
    "JB keystone-era bins": ("*geomcfg-fpa0-1-2-3_realistic_nokeystone_noise1_nokeystone_lmfast.pkl", None),
    "JB keystone-era bins noise0": ("*geomcfg-fpa0-1-2-3_realistic_nokeystone_nokeystone_lmfast.pkl", None),
    "per-row 1row": ("*per_row_nokeystone_1row_noise1_nokeystone_lmfast.pkl", None),
}
TABS = {f: band_tables(f) for f in range(4)}


def truth(name, eta):
    x = np.asarray(eta) * als.SLIT_HALF_KM
    if name in ALB:
        return np.asarray(als.SURFACE_FIELDS["albedo"](x, name[len("albedo_"):]))
    return np.asarray((als.SURFACE_FIELDS.get(name) or als.STATE_FIELDS[name])(x))


def analyse(pat):
    rec = {k: [] for k in ("band", "err", "sig", "aii", "pad", "dist", "pred", "per_row")}
    for f in sorted(glob.glob(str(D / pat))):
        d = pickle.load(open(f, "rb"))
        j = d["joint"]
        C, A = np.asarray(j["cov"]), np.asarray(j["avk"])
        xa, xt, J = np.zeros(len(j["x"])), np.zeros(len(j["x"])), np.zeros(len(j["x"]))
        for n, p in j["params"].items():
            if n not in j["slices"]:
                continue
            a, b = j["slices"][n]
            pr, tv = np.asarray(p["prior"], float), truth(n, p["positions"])
            if p["kind"] == "scale":
                xa[a:b], xt[a:b], J[a:b] = 1.0, tv / pr, pr
            elif p["kind"] == "absolute":
                xa[a:b], xt[a:b], J[a:b] = pr, tv, 1.0
            else:
                raise ValueError(p["kind"])
        pred = (np.eye(len(xa)) - A) @ (xa - xt)
        bc = np.asarray(d["bin_centers"])
        for n, fpa in ALB.items():
            p = j["params"][n]; a, b = j["slices"][n]
            pos = np.asarray(p["positions"])
            lo, hi = d["rows_by_fpa"][fpa]
            rows_eta = TABS[fpa]["eta_c"][lo:hi + 1]
            sp = TABS[fpa]["spacing"]
            rec["band"].append(np.full(pos.size, fpa))
            rec["err"].append(np.asarray(p["values"]) - truth(n, pos))
            rec["sig"].append(np.sqrt(np.diag(C)[a:b]) * np.abs(J[a:b]))
            rec["aii"].append(np.diag(A)[a:b])
            rec["pad"].append((pos < bc.min() - 1e-12) | (pos > bc.max() + 1e-12) if bc.size > 1
                              else np.abs(pos - bc[0]) > 0.5 * sp)
            rec["dist"].append(np.min(np.abs(pos[:, None] - rows_eta[None, :]), axis=1) / sp)
            rec["pred"].append(pred[a:b] * J[a:b])
            rec["per_row"].append(np.full(pos.size, bc.size == 1))
    return {k: np.concatenate(v) for k, v in rec.items()}


def line(lab, m, r):
    if m.sum() == 0:
        return
    e, s, pr = r["err"][m], r["sig"][m], r["pred"][m]
    z = e / s
    print(f"  {lab:28s} n={m.sum():6d}  med A_ii={np.median(r['aii'][m]):.2f}  rmse={np.sqrt(np.mean(e**2)):.4f}  "
          f"rms(e/s)={np.sqrt(np.mean(z**2)):.2f}  mean(e/s)={np.mean(z):+.2f}  "
          f"rms(pred/s)={np.sqrt(np.mean((pr/s)**2)):.2f}  rms((e-pred)/s)={np.sqrt(np.mean(((e-pr)/s)**2)):.2f}  "
          f"corr(e,pred)={np.corrcoef(e, pr)[0, 1]:+.2f}")


for run, (pat, _) in RUNS.items():
    r = analyse(pat)
    if r["err"].size == 0:
        print(run, "no files"); continue
    print(f"\n{run}")
    line("all anchors", np.ones_like(r["pad"]), r)
    line("pad (outside gas bins)", r["pad"], r)
    line("core", ~r["pad"], r)
    for lo, hi in [(0, .125), (.125, .25), (.25, .375), (.375, .5), (.5, 99)]:
        line(f"core, |d|/row in [{lo},{hi})", ~r["pad"] & (r["dist"] >= lo) & (r["dist"] < hi), r)
    for lo, hi in [(0, .2), (.2, .5), (.5, .8), (.8, 1.01)]:
        line(f"A_ii in [{lo},{hi})", (r["aii"] >= lo) & (r["aii"] < hi), r)
    for f in range(4):
        line(f"band FPA{f} core", ~r["pad"] & (r["band"] == f), r)


# ---- (2) is the PRIOR's own error consistent with its stated covariance, and (3) is albedo calibrated at the
#      resolution the data resolve (one detector row, optionally PSF-weighted) rather than per anchor?
def row_scale(pat, psf_fwhm_rows=1.5):
    out = {k: [] for k in ("chi2n", "zprior", "z_anchor", "z_box", "z_psf", "e_box", "e_psf")}
    for f in sorted(glob.glob(str(D / pat))):
        d = pickle.load(open(f, "rb"))
        j = d["joint"]; C = np.asarray(j["cov"])
        bc = np.asarray(d["bin_centers"])
        for n, fpa in ALB.items():
            p = j["params"][n]; a, b = j["slices"][n]
            pos = np.asarray(p["positions"]); pr = np.asarray(p["prior"]); val = np.asarray(p["values"])
            tv = truth(n, pos)
            r = (1.0 - tv / pr)                                   # prior error in packed (scale) units
            L, s = float(p["corr_length"]), float(p["sigma"])
            Sa = s ** 2 * np.exp(-np.abs(pos[:, None] - pos[None, :]) / L)
            out["chi2n"].append(float(r @ np.linalg.solve(Sa, r)) / r.size)
            out["zprior"].append(r / s)
            Cp = C[a:b, a:b] * np.outer(pr, pr)
            e = val - tv
            core = (pos >= bc.min()) & (pos <= bc.max())
            out["z_anchor"].append((e / np.sqrt(np.diag(Cp)))[core])
            lo, hi = d["rows_by_fpa"][fpa]
            sp = TABS[fpa]["spacing"]
            for ec in TABS[fpa]["eta_c"][lo:hi + 1]:
                if ec < bc.min() or ec > bc.max():
                    continue
                for kind in ("box", "psf"):
                    if kind == "box":
                        w = (np.abs(pos - ec) <= 0.5 * sp).astype(float)
                    else:   # 1-row box convolved with Gaussian PSF, sampled on anchors
                        sg = psf_fwhm_rows * sp / 2.3548
                        from scipy.special import erf
                        w = 0.5 * (erf((pos - ec + 0.5 * sp) / (np.sqrt(2) * sg)) - erf((pos - ec - 0.5 * sp) / (np.sqrt(2) * sg)))
                    if w.sum() == 0:
                        continue
                    w /= w.sum()
                    out[f"z_{kind}"].append(np.atleast_1d((w @ e) / np.sqrt(w @ Cp @ w)))
                    out[f"e_{kind}"].append(np.atleast_1d(w @ e))
    return {k: (np.array(v) if k == "chi2n" else np.concatenate(v)) for k, v in out.items()}


print("\n\n(2)/(3): prior consistency and albedo calibration at row scale (core only)")
for run, (pat, _) in RUNS.items():
    if run.startswith("per-row"):
        continue
    o = row_scale(pat)
    rms = lambda z: np.sqrt(np.mean(z ** 2))
    print(f"{run:28s} prior: rms((xa-xt)/sigma_a)={rms(o['zprior']):.2f}  median chi2/n under Sa={np.median(o['chi2n']):.1f}   "
          f"rms(e/s): per anchor={rms(o['z_anchor']):.2f}  1-row box={rms(o['z_box']):.2f}  row*PSF={rms(o['z_psf']):.2f}   "
          f"rmse: 1-row box={rms(o['e_box']):.4f}  row*PSF={rms(o['e_psf']):.4f}")
