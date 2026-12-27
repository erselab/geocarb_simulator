#!/usr/bin/env python
"""Lagrangian vs Eulerian persistence of cloud-free probability anomalies in the 10-min ABI sample.

Question: does moving the latest image along the observed cloud motion forecast the clear-sky field better than
leaving it in place?  On the 0.05 deg grid, in 2 deg tiles (40 x 40 cells):

  anomaly    a(t) = x(t) - clim(t)  (clim.npz from cloud_persistence.py, linear in time of day)
  motion     integer shift d (cells, |dy|,|dx| <= --search) maximising corr(m(t-M) shifted by d, m(t)) over the tile,
             m = --motion-var (default the raw ABI clear-sky fraction: the model-probability anomalies carry fixed
             spatial structure that pins the match at zero shift), M = --motion-slots (default 3 = 30 min);
             estimated from past images only, ties go to the smallest shift
  forecasts  Eulerian   f_E = a(t)                         at lead L (slots)
             Lagrangian f_L(i) = a(t)(i + round(d L / M)), where a(t)(i) ~ a(t-M)(i + d)
  scores     per tile, UTC slot, lead and method: n, sum f^2, sum f y, sum y^2 with y = a(t+L) (cells where both
             are finite); skill of a damped forecast rho f is 1 - min_rho MSE / sum y^2 = (sum f y)^2 / (sum f^2 sum y^2)

  python scripts/clouds/cloud_advection.py run --month 2023-07          # -> results/clouds/persistence/advect_<M>.npz
  python scripts/clouds/cloud_advection.py summary                      # -> advect_summary.csv + figure
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cloud_persistence as cp  # noqa: E402

T = 40  # tile size in 0.05 deg cells (2 deg)
LEADS = [1, 2, 3, 6, 9, 12]  # slots of 10 min
STAT = ["n", "ff", "fy", "yy"]
FVARS = ["p_qf0_all_c02", "abi6_clear"]  # forecast fields (anomalies)


def shifted(P, S, dy, dx, H, W):
    """View of the NaN-padded field P (pad S) such that out[i, j] = a(i + dy, j + dx)."""
    return P[S + dy: S + dy + H, S + dx: S + dx + W]


def tsum(x, nty, ntx):
    return x[: nty * T, : ntx * T].reshape(nty, T, ntx, T).sum(axis=(1, 3))


def motion(a0, a1, S, nty, ntx, min_frac=0.5):
    """Per-tile integer shift d maximising corr(a0(i + d), a1(i)); (dy, dx, ok)."""
    H, W = a1.shape
    P = np.pad(a0, S, constant_values=np.nan)
    shifts = sorted(((dy, dx) for dy in range(-S, S + 1) for dx in range(-S, S + 1)),
                    key=lambda d: (d[0] ** 2 + d[1] ** 2, d))
    best = np.full((nty, ntx), -np.inf, np.float32)
    bd = np.zeros((nty, ntx, 2), np.int16)
    g1 = np.isfinite(a1)
    y = np.where(g1, a1, 0)
    for dy, dx in shifts:
        x = shifted(P, S, dy, dx, H, W)
        g = g1 & np.isfinite(x)
        xv = np.where(g, x, 0)
        yv = np.where(g, y, 0)
        n = tsum(g.astype(np.float32), nty, ntx)
        sx, sy = tsum(xv, nty, ntx), tsum(yv, nty, ntx)
        sxx, syy, sxy = tsum(xv * xv, nty, ntx), tsum(yv * yv, nty, ntx), tsum(xv * yv, nty, ntx)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
        r = np.where(n >= min_frac * T * T, r, np.nan)
        upd = r > best + 1e-6  # strict: ties keep the smaller shift
        best = np.where(upd, r, best)
        bd[upd] = (dy, dx)
    return bd[..., 0], bd[..., 1], np.isfinite(best)


def run(a):
    _, _, step = cp.SRC["10min"]
    nslot = 15 * 60 // step
    lat, lon, land, ebf = cp.grid()
    H, W = land.shape
    nty, ntx = H // T, W // T
    il = np.flatnonzero(land.ravel())
    C = np.load(os.path.join(cp.OUT, "clim.npz"))
    fs = cp.files("10min", a.month)[: a.max_days or None]
    assert fs, f"no 10-min files for {a.month}"
    M, S = a.motion_slots, a.search
    maxsh = int(np.ceil(S * max(LEADS) / M))
    acc = np.zeros((len(FVARS), len(LEADS), nslot, 2, len(STAT), nty, ntx), np.float64)
    dhist = np.zeros((nslot, 2 * S + 1, 2 * S + 1, nty, ntx), np.int32)
    t0 = time.time()
    for f in fs:
        day = os.path.basename(f)[-13:-3]
        AA = []
        for v in FVARS:
            x = cp.read_day(f, v, nslot, step)
            x[:, ~land] = np.nan
            cl = cp.clim_for_day(C, f"{v}__0.05", day, step)  # (nslot, nland)
            A = np.full_like(x, np.nan)
            A.reshape(nslot, -1)[:, il] = x.reshape(nslot, -1)[:, il] - cl
            AA.append(A)
        mv = cp.read_day(f, a.motion_var, nslot, step)
        mv[:, ~land] = np.nan
        for t in range(M, nslot):
            if not (np.isfinite(mv[t]).any() and np.isfinite(mv[t - M]).any()):
                continue
            dy, dx, ok = motion(mv[t - M], mv[t], S, nty, ntx)
            for iy, ix in zip(*np.nonzero(ok)):
                dhist[t, dy[iy, ix] + S, dx[iy, ix] + S, iy, ix] += 1
            for iv, A in enumerate(AA):
                if not np.isfinite(A[t]).any():
                    continue
                P = np.pad(A[t], maxsh, constant_values=np.nan)
                for il_, L in enumerate(LEADS):
                    if t + L >= nslot or not np.isfinite(A[t + L]).any():
                        continue
                    yv = A[t + L]
                    gy = np.isfinite(yv)
                    for m in range(2):
                        if m == 0:
                            us = {(0, 0): ok}
                        else:
                            ly = np.rint(dy * L / M).astype(int)
                            lx = np.rint(dx * L / M).astype(int)
                            us = {u: ok & (ly == u[0]) & (lx == u[1])
                                  for u in set(zip(ly[ok].tolist(), lx[ok].tolist()))}
                        for (uy, ux), sel in us.items():
                            # m(t)(i) ~ m(t-M)(i + d): forecast for i is a(t) at i + d L / M
                            fv = shifted(P, maxsh, uy, ux, H, W)
                            g = gy & np.isfinite(fv)
                            ff, yy = np.where(g, fv, 0), np.where(g, yv, 0)
                            st = (tsum(g.astype(np.float32), nty, ntx), tsum(ff * ff, nty, ntx),
                                  tsum(ff * yy, nty, ntx), tsum(yy * yy, nty, ntx))
                            for k in range(4):
                                acc[iv, il_, t, m, k][sel] += st[k][sel]
        print(f"  {day} ({time.time() - t0:.0f} s)", flush=True)
    out = os.path.join(cp.OUT, f"advect_{a.month}.npz")
    np.savez_compressed(out + ".part.npz", acc=acc, fvars=np.array(FVARS), motion_var=a.motion_var, dhist=dhist, leads=np.array(LEADS), step=step, M=M, S=S,
                        T=T, days=np.array([os.path.basename(f)[-13:-3] for f in fs]))
    os.replace(out + ".part.npz", out)
    print(f"wrote {out} ({time.time() - t0:.0f} s)", flush=True)


def summary(a):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat, lon, land, ebf = cp.grid()
    H, W = land.shape
    nty, ntx = H // T, W // T
    tlat = lat[: nty * T].reshape(nty, T).mean(1)
    tlon = lon[: ntx * T].reshape(ntx, T).mean(1)
    eb = np.where(land, ebf, np.nan)[: nty * T, : ntx * T].reshape(nty, T, ntx, T)
    with np.errstate(invalid="ignore"):
        teb = np.nanmean(eb, axis=(1, 3))
    rm = cp.region_masks(tlat, tlon, np.nan_to_num(teb))
    rows = []
    fs = sorted(glob.glob(os.path.join(cp.OUT, "advect_????-??.npz")))
    assert fs, "no advect_<month>.npz files"
    spd = []
    for f in fs:
        Z = np.load(f)
        accs, leads, step, M = Z["acc"], Z["leads"], int(Z["step"]), int(Z["M"])
        fvars = [str(v) for v in Z["fvars"]]
        mon = os.path.basename(f)[7:14]
        nslot = accs.shape[2]
        utc = cp.H0 + (np.arange(nslot) * step + 5) / 60.0
        lst = np.floor(utc[:, None] + tlon[None, :] / 15.0).astype(int)  # (slot, tile column)
        for iv, var in enumerate(fvars):
          acc = accs[iv]
          for rg, msk in rm.items():
            msk = msk & np.isfinite(teb)
            for hb in ["all"] + list(range(6, 18)):
                hsel = np.ones((nslot, ntx), bool) if hb == "all" else (lst == hb)
                w = hsel[:, None, :] & msk[None]  # (slot, nty, ntx)
                for il_, L in enumerate(leads):
                    s = [(acc[il_, :, m] * w[:, None]).sum(axis=(0, 2, 3)) for m in range(2)]
                    for m, name in enumerate(["eulerian", "lagrangian"]):
                        n, ff, fy, yy = s[m]
                        rows.append(dict(month=mon, var=var, region=rg, lst=hb, lead_min=int(L) * step, method=name, n=n,
                                         ff=ff, fy=fy, yy=yy))
        dh = Z["dhist"].sum(axis=(0, 3, 4))
        S = (dh.shape[0] - 1) // 2
        dy, dx = np.meshgrid(np.arange(-S, S + 1), np.arange(-S, S + 1), indexing="ij")
        sp = np.hypot(dy * 5.55e3, dx * 5.55e3 * np.cos(np.deg2rad(10))) / (M * step * 60)  # m/s, approx.
        spd.append(dict(month=mon, mean_speed_ms=float((sp * dh).sum() / dh.sum()),
                        frac_zero=float(dh[S, S] / dh.sum())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cp.OUT, "advect_sums.csv"), index=False)
    g = df.groupby(["var", "region", "lst", "lead_min", "method"], as_index=False)[["n", "ff", "fy", "yy"]].sum()
    g["skill"] = g.fy ** 2 / (g.ff * g.yy)
    p = g.pivot_table(index=["var", "region", "lst", "lead_min"], columns="method", values="skill").reset_index()
    p["gain"] = p.lagrangian - p.eulerian
    p.to_csv(os.path.join(cp.OUT, "advect_summary.csv"), index=False)
    pd.DataFrame(spd).to_csv(os.path.join(cp.OUT, "advect_speed.csv"), index=False)
    regs = ["All land", "Forest (EBF>=70%)", "Western Amazon", "Eastern Amazon", "Atlantic Forest", "Cerrado"]
    vl = {"p_qf0_all_c02": "P(QF=0) anomaly", "abi6_clear": "ABI clear fraction anomaly"}
    fv = list(p["var"].unique())
    fig, axs = plt.subplots(len(fv), len(regs), figsize=(3.2 * len(regs), 3.2 * len(fv)), sharey=True, squeeze=False)
    for r, var in enumerate(fv):
        for ax, rg in zip(axs[r], regs):
            q = p[(p["var"] == var) & (p.region == rg) & (p.lst == "all")].sort_values("lead_min")
            ax.plot(q.lead_min, q.eulerian, "-o", ms=3, label="image left in place")
            ax.plot(q.lead_min, q.lagrangian, "-s", ms=3, label="image moved with 30-min cloud motion")
            ax.set_title(f"{rg}\n{vl.get(var, var)}", fontsize=8)
            ax.set_xlabel("lead (min)")
            ax.axhline(0, color="k", lw=0.5)
        axs[r, 0].set_ylabel("skill over climatology (0.05°)")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("10-min ABI sample (2023): does following the clouds help? (motion from the ABI clear-sky mask)")
    fig.tight_layout()
    out = os.path.join(cp.REPO, "plots/clouds/advection_skill_10min.png")
    fig.savefig(out, dpi=130)
    print(out)
    print(p[(p.lst == "all")].round(3).to_string())
    print(pd.DataFrame(spd).round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "summary"])
    ap.add_argument("--month")
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--motion-slots", type=int, default=3)
    ap.add_argument("--search", type=int, default=6)
    ap.add_argument("--motion-var", default="abi6_clear")
    ap.add_argument("--out", default=cp.OUT)
    a = ap.parse_args()
    cp.OUT = a.out
    run(a) if a.step == "run" else summary(a)


if __name__ == "__main__":
    main()
