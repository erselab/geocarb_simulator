"""Spectral signatures of spectroscopy errors for the GeoCarb spectral-trade configurations.
Truth forward model with perturbed cross-sections minus unperturbed, in units of the 1x1 / 10 s noise."""
import copy, importlib.util, os, sys, time
import numpy as np
os.environ.setdefault("GERT_ROOT", "/scratch/scrowel3_lab/gert_logtau")
spec = importlib.util.spec_from_file_location("g1d", "scripts/clouds/geocarb_1d_retrieval.py")
g1d = importlib.util.module_from_spec(spec); spec.loader.exec_module(g1d)
import gert
from gert.forward_model import ForwardModel
from gert.geometry import Geometry

absco = gert.ABSCOTable.load_all(str(g1d.GERT_ROOT / "input/absco/absco.h5"))
solar = gert.SolarSpectrum.load(str(g1d.GERT_ROOT / "input/solar/solar.h5"))
solver = g1d.SingleScatterSolver()

def perturbed(mol, kind, d):
    t = copy.copy(absco[mol]); base = absco[mol].sigma
    if kind == "S":
        t.sigma = lambda p, T, a, b: base(p, T, a, b) * (1 + d)
    else:  # Lorentz width x (1+d): Voigt tables depend on p only through the pressure broadening
        t.sigma = lambda p, T, a, b: base(np.asarray(p) * (1 + d), T, a, b)
    out = dict(absco); out[mol] = t; return out

# Amazon-like clear scene: tropical noon-ish geometry, vegetation albedo, light aerosol
geom = Geometry(sza=30.0, vza=25.0, raa=120.0)
atm = g1d.build_atm(100000.0, 420.0, 1900.0, 90.0, 4000.0)
taus = {"sulfate": 0.05}
ssa, g, q = g1d.mixed_optics(taus)
alb = np.array([0.30, 0.32, 0.17, 0.12])

CONFIGS = {"R x1": dict(r=1.0), "R x0.5": dict(r=0.5),
           "wide wCO2, R kept": dict(r=1.0, wco2=(1.59, 1.675)),
           "wide wCO2, same pixels": dict(r=1.0, wco2=(1.59, 1.675), wr=0.37)}
PERTS = [(m, k, d) for m in ("o2", "co2", "ch4", "h2o") for k, d in (("S", 0.01), ("W", 0.02))]

def run(inst, nm, tabs):
    aprops = g1d.props_lists(inst, ssa, g, q, geom)
    fm = ForwardModel(atm, tabs, inst, geom, solver=solver, solar_spectrum=solar)
    return fm.run(albedo=alb, albedo_slope=np.zeros(4), tau_aerosol=sum(taus.values()),
                  height_aerosol=100000.0 - 15000.0, thickness_aerosol=5000.0, **aprops)

res = {}
for name, c in CONFIGS.items():
    inst, nm, bands = g1d.scaled_instrument(c["r"], c.get("wco2"), True, c.get("wr"))
    t0 = time.time(); r0 = run(inst, nm, absco)
    sig = np.asarray(nm.sigma(r0.R_band, inst.windows), float) * np.sqrt(g1d.REF_AT / (g1d.SIZES["1x1"] * 10.0))
    lens = [len(R) for R in r0.R_band]
    wl = []
    for w, n in zip(inst.windows, lens):
        for attr in ("wl_instrument", "wn_instrument"):
            if hasattr(w, attr) and np.size(getattr(w, attr)) == n:
                v = np.asarray(getattr(w, attr), float); wl.append(1e4 / v if v.mean() > 100 else v); break
        else:
            raise SystemExit(f"no channel grid attr on window; attrs: {[a for a in dir(w) if not a.startswith('_')]}")
    d = {"y0": np.asarray(r0.y, float), "sig": sig, "wl": np.concatenate(wl), "band": np.repeat(np.arange(4), lens)}
    for m, k, dd in PERTS:
        d[(m, k)] = np.asarray(run(inst, nm, perturbed(m, k, dd)).y, float) - d["y0"]
    res[name] = d
    print(name, f"{time.time()-t0:.0f}s", "max |dy|/sig:", {f"{m}{k}": round(float(np.abs(d[(m, k)] / sig).max()), 1) for m, k, _ in PERTS}, flush=True)
np.save("results/clouds/spectroscopy_error_shapes.npy", res, allow_pickle=True)
