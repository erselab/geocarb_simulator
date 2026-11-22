"""Where does the joint-block gas sigma come from? Data-information (Fisher) decomposition (2026-11-21).

From a saved result: F = S_hat^-1 - Sa^-1 is the data's information matrix in packed state units (Sa rebuilt from
the saved params exactly as joint_state.Sa_block does: exponential, sigma^2 exp(-|d|/L)). For each gas, the
median over interior bins of the 1-sigma uncertainty (physical units) under progressively fewer assumptions:
  data, all else known     1/sqrt(F_ii)                         -- this bin's own information
  + same-gas bins free     that gas's F block (+ its prior)     -- cost of neighbour see-saw
  + other gases free       all gas/met rows, albedo known
  + albedo free (= full)   marginal sigma from S_hat            -- what the retrieval reports
Prints, for the same gas, the CO2-style "own information" ratio: joint-block F_ii vs per-row F_ii.

    python scripts/fisher_decomposition.py <result.pkl> [<result.pkl> ...]
"""
import pickle
import sys

import numpy as np

GASES = ["co2_ppm", "ch4_ppb", "co_ppb", "p_surface_hpa", "h2o_surface_vmr", "t_offset_k"]


def Sa_block(p):
    pos = np.asarray(p["positions"], float)
    s = float(np.atleast_1d(p["sigma"])[0]) if np.ndim(p["sigma"]) else float(p["sigma"])
    d = np.abs(pos[:, None] - pos[None, :])
    return s ** 2 * np.exp(-d / max(float(p["corr_length"]), 1e-12))


def phys_jac(p):
    return {"scale": np.asarray(p["prior"], float), "log": np.asarray(p["values"], float)}.get(
        p["kind"], np.ones(len(p["positions"])))


def analyse(path):
    d = pickle.load(open(path, "rb"))
    j = d["joint"]
    S = np.asarray(j["cov"], float)
    n = S.shape[0]
    Sa = np.zeros((n, n))
    idx = {}
    for name, (a, b) in j["slices"].items():
        Sa[a:b, a:b] = Sa_block(j["params"][name])
        idx[name] = np.arange(a, b)
    Sa_inv = np.linalg.inv(Sa)
    F = np.linalg.inv(S) - Sa_inv
    P = F + Sa_inv                                   # posterior precision
    alb = np.concatenate([v for k, v in idx.items() if k.startswith("albedo")])
    met = np.concatenate([idx[g] for g in GASES if g in idx])
    print(f"\n{path.split('/')[-1][:90]}")
    print(f"  {'field':16s} {'nbins':>5s} {'own-data':>10s} {'+same-gas':>10s} {'+other-met':>10s} {'+albedo=full':>12s}"
          f"   ratios to own-data")
    out = {}
    for g in GASES:
        if g not in idx:
            continue
        ii = idx[g]
        J = np.abs(phys_jac(j["params"][g]))
        inner = slice(1, -1) if ii.size > 2 else slice(None)
        own = 1.0 / np.sqrt(np.maximum(np.diag(F)[ii], 1e-300)) * J
        s_same = np.sqrt(np.diag(np.linalg.inv(P[np.ix_(ii, ii)]))) * J
        sub = np.linalg.inv(P[np.ix_(met, met)])
        pos_in_met = np.searchsorted(met, ii)
        s_met = np.sqrt(np.diag(sub)[pos_in_met]) * J
        s_full = np.sqrt(np.diag(S)[ii]) * J
        row = [np.median(v[inner]) for v in (own, s_same, s_met, s_full)]
        out[g] = row
        print(f"  {g:16s} {ii.size:5d} {row[0]:10.4g} {row[1]:10.4g} {row[2]:10.4g} {row[3]:12.4g}   "
              + " ".join(f"{r / row[0]:5.2f}" for r in row[1:]))
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        analyse(f)
