"""Summarise the instrument-calibration experiments (job array of submit_calibration_experiments.sbatch).

Per task (label from slurm_out/calexp_tasks.tsv, output pickle from the log's 'saved' line) and per
gas: mean error vs truth and mean posterior sigma over the tile's interior state positions; for the
calibration rows: retrieved value, posterior sigma and the injected truth. Baseline A of experiment 1
is the existing matched run (same tile geometry and noise seed, no calibration rows).

    python scripts/summarize_calibration_experiments.py --job 2653338
    python scripts/summarize_calibration_experiments.py --job 2657175 --tasks slurm_out/calexp3_tasks.tsv \
        --log-prefix calexp3 --out results/summary/calibration_experiment3_summary.pkl

"""
import argparse, pickle, re, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), "/scratch/scrowel3_lab/gert"]
_src = (REPO / "scripts/posterior_sigma_comparison.py").read_text().split("data = {}")[0]
_ns = {"__file__": str(REPO / "scripts/posterior_sigma_comparison.py"), "__name__": "psc"}
exec(_src, _ns)
collect, FIELDS = _ns["collect"], _ns["FIELDS"]
D = REPO / "results/realistic_prior/multiband"
GASES = ["co2_ppm", "ch4_ppb", "co_ppb", "p_surface_hpa", "t_offset_k"]
INST_RE = re.compile(r"^(disp_a\d+|ils_scale|zlo|stray_amp)_(.+)$")


def baseline(tag, tile_file):
    """Existing no-calibration run with the same rows (tile)."""
    rows = re.search(r"(mb_fpa0-1-2-3_r0-[\d-]+_r1-[\d-]+_r2-[\d-]+_r3-[\d-]+)", tile_file).group(1)
    pat = (f"{rows}_free-co2-ch4-co-p-h2o-t-albedo_cover_g3.0_etaslit_prior-realistic_noise1_lmfast_albcorr1.pkl"
           if tag == "ks" else
           f"{rows}_free-co2-ch4-co-p-h2o-t-albedo_cover_g1.0_etaslit_prior-realistic_geomcfg-fpa0-1-2-3_nokeystone_rowbins3_w33_noise1_nokeystone_lmfast_albcorr1.pkl")
    f = D / pat
    return f if f.exists() else None


def gas_stats(f):
    c = collect([f], False)
    return {g: (float(np.mean(c[g]["err"])), float(np.sqrt(np.mean(c[g]["err"] ** 2))), float(np.mean(c[g]["sig"]))) for g in GASES}


def inst_stats(f):
    d = pickle.load(open(f, "rb")); j = d["joint"]
    C = np.asarray(j["cov"], float); out = {}
    for name, p in j["params"].items():
        m = INST_RE.match(name)
        if not m:
            continue
        a, b = j["slices"][name]
        out[name] = (float(np.asarray(p["values"]).ravel()[0]), float(np.sqrt(C[a, a])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--tasks", default="slurm_out/calexp_tasks.tsv")
    ap.add_argument("--log-prefix", default="calexp")
    ap.add_argument("--out", default="results/summary/calibration_experiments_summary.pkl")
    a = ap.parse_args()
    labels = [l.split("\t")[0] for l in (REPO / a.tasks).read_text().splitlines()]
    rows = []
    for i, lab in enumerate(labels):
        log = REPO / f"slurm_out/{a.log_prefix}_{a.job}_{i}.out"
        m = re.search(r"^saved (\S+)$", log.read_text(), re.M) if log.exists() else None
        if not m:
            continue
        exp, cfg, tile = lab.rsplit("_", 2)[0], lab.rsplit("_", 2)[1], lab.rsplit("_", 1)[1]
        rows.append(dict(label=lab, exp=exp, cfg=cfg, geom=tile[:2], tile=tile, file=Path(m.group(1))))
    res = {}
    for r in rows:
        d = pickle.load(open(r["file"], "rb"))
        res[r["label"]] = dict(r, gas=gas_stats(r["file"]), inst=inst_stats(r["file"]),
                               resid_rms_by_band=d.get("resid_rms_by_band"))
        if r["exp"] == "exp1" and r["cfg"] == "D":
            b = baseline(r["geom"], r["file"].name)
            if b is not None:
                lab = f"exp1_A_{r['tile']}"
                res[lab] = dict(label=lab, exp="exp1", cfg="A", geom=r["geom"], tile=r["tile"], file=b,
                                gas=gas_stats(b), inst={})
    pickle.dump(res, open(REPO / a.out, "wb"))
    print(f"{len(rows)} task outputs (+ baselines) -> {a.out}")


if __name__ == "__main__":
    main()
