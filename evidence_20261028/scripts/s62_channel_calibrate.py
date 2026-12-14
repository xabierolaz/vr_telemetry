# -*- coding: utf-8 -*-
"""S62 - Calibrate the continuous-time Gilbert-Elliott channel (p_loss, T_B) on the measured uplink (F-14, agent C).

Method: simulated method of moments (indirect inference). The 1-s ArduPilot counters cannot resolve
sub-second bursts, so the GE is NOT fitted to raw counts. Instead every candidate (p, T_B) is pushed
through the SAME observation operator as the data (same interval edges, same probe-stream rates per
regime, same mask, same episode detector, s69_channel_lib.detect), and the simulated moments
    m1 = p_obs (lost/expected probe packets), m2 = loss episodes per 100 s, m3 = mean lost time per episode (s)
are matched to the observed ones (fixed weights = 1/block-bootstrap variance of the observed moments). Grid 28 x 28 (p in [0.003, 0.5],
T_B in [0.05, 40] s, log-spaced), R = 64 replicates per grid point, refined by log-log interpolation.
CI: moving-block bootstrap of the observed interval series (block 30 intervals, B = 1000) re-fitted on
the same simulated surfaces. Also evaluates the paper's 9 conditions under the observation operator.

Usage: PY s62_channel_calibrate.py [airborne|trajectory]   (default: both). Seeds: 20261028 + grid index;
bootstrap seed 62062; paper-condition seed 62100 + index. 2 worker processes.
Outputs: local_data/.../C/smm_surface_<scope>.npz, tables/t_channel_calibration.json, tables/t_channel_paper_conditions.csv
"""
from __future__ import annotations

import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s69_channel_lib as L  # noqa: E402
from s61_channel_characterize import scope_mask  # noqa: E402

P_GRID = np.geomspace(0.003, 0.5, 28)
TB_GRID = np.geomspace(0.05, 40.0, 28)
R_REP = 64
BLOCK = 30
B_BOOT = 1000
SEED0 = 20261028
PAPER_P = (0.05, 0.15, 0.30)
PAPER_LB = (1, 5, 15)
MOM = ("p_obs", "ep_rate_per_100s", "mean_lost_time_s")


def load_ops(scope):
    ops = {}
    for slug in L.FLIGHTS:
        df = pd.read_csv(L.CDIR / f"series_{slug}.csv")
        mask = scope_mask(df, scope)
        idx = np.where(mask)[0]
        a, b = idx[0], idx[-1]
        sub = df.iloc[a:b + 1].reset_index(drop=True)
        msk = mask[a:b + 1]
        edges = np.r_[sub.t_start_unix.values, sub.t_end_unix.values[-1]]
        rate = sub.rate_hz.values.copy()
        ops[slug] = dict(op=L.GridOperator(edges, rate, msk), df=sub, mask=msk)
    return ops


def sim_moments(ops, p, TB, rng, ge_factory=None):
    out = {}
    for slug, o in ops.items():
        op = o["op"]
        ge = ge_factory(op.t_edges[0], op.t_edges[-1], p, TB, rng) if ge_factory else None
        det, _ = op.simulate(p, TB, rng, ge=ge)
        out[slug] = L.moments(det, op.dt, op.obs)
    return out


def pool(moms):
    ne = sum(m["n_episodes"] for m in moms.values()); T = sum(m["T_obs_s"] for m in moms.values())
    lt = sum(m["lost_time_total_s"] for m in moms.values())
    return dict(p_obs=lt / T, ep_rate_per_100s=100 * ne / T, mean_lost_time_s=lt / ne if ne else 0.0)


_OPS = None


def _init(scope):
    global _OPS
    _OPS = load_ops(scope)


def _grid_job(args):
    gi, p, TB = args
    rng = np.random.default_rng(SEED0 + gi)
    keys = list(_OPS) + ["pooled"]
    res = {k: np.zeros((R_REP, 3)) for k in keys}
    for r in range(R_REP):
        mo = sim_moments(_OPS, p, TB, rng)
        mo["pooled"] = pool(mo)
        for k in keys:
            res[k][r] = [mo[k][m] for m in MOM]
    return gi, {k: (v.mean(0), v.std(0, ddof=1)) for k, v in res.items()}


def surfaces(scope):
    f = L.CDIR / f"smm_surface_{scope}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return z["mean"].item(), z["sd"].item()
    jobs = [(i * len(TB_GRID) + j, p, tb) for i, p in enumerate(P_GRID) for j, tb in enumerate(TB_GRID)]
    keys = list(L.FLIGHTS) + ["pooled"]
    mean = {k: np.zeros((len(P_GRID), len(TB_GRID), 3)) for k in keys}
    sd = {k: np.zeros((len(P_GRID), len(TB_GRID), 3)) for k in keys}
    t0 = time.time()
    with mp.Pool(2, initializer=_init, initargs=(scope,)) as pool_:
        for n, (gi, r) in enumerate(pool_.imap_unordered(_grid_job, jobs, chunksize=4)):
            i, j = divmod(gi, len(TB_GRID))
            for k in keys:
                mean[k][i, j], sd[k][i, j] = r[k]
            if n % 100 == 0:
                print(f"  {scope}: {n}/{len(jobs)} grid points, {time.time() - t0:.0f} s", flush=True)
    np.savez(f, mean=mean, sd=sd, P_GRID=P_GRID, TB_GRID=TB_GRID, R_REP=R_REP)
    return mean, sd


class Fitter:
    """Weighted distance with a FIXED diagonal weight matrix W = diag(1/s_obs^2), s_obs = block-bootstrap SD of
    the observed moments (two-step SMM). Model-dependent weights (1/simulated variance) were rejected because
    they reward parameter regions where the moments are merely noisy (e.g. T_B -> 40 s)."""

    def __init__(self, mean, sd, n_fine=160, w_sd=None):
        lp, lt = np.log(P_GRID), np.log(TB_GRID)
        self.fp = np.geomspace(P_GRID[0], P_GRID[-1], n_fine)
        self.ft = np.geomspace(TB_GRID[0], TB_GRID[-1], n_fine)
        PP, TT = np.meshgrid(np.log(self.fp), np.log(self.ft), indexing="ij")
        pts = np.c_[PP.ravel(), TT.ravel()]
        self.mu = np.stack([RegularGridInterpolator((lp, lt), mean[:, :, c])(pts) for c in range(3)], 1)
        s = np.stack([RegularGridInterpolator((lp, lt), sd[:, :, c])(pts) for c in range(3)], 1)
        floor = np.array([1e-3, 0.05, 0.05])
        self.sd = np.maximum(s, floor) if w_sd is None else np.maximum(np.asarray(w_sd, float), floor)[None, :]
        self.n = n_fine

    def fit(self, obs):
        o = np.array([obs[m] for m in MOM])
        J = (((self.mu - o) / self.sd) ** 2).sum(1)
        k = int(np.argmin(J))
        i, j = divmod(k, self.n)
        return float(self.fp[i]), float(self.ft[j]), float(J[k])


def observed(ops):
    moms = {}
    per_int = {}
    for slug, o in ops.items():
        df, msk = o["df"], o["mask"]
        det = L.detect(df.n_rx.values, df.dt_s.values, np.nan_to_num(df.rate_hz.values), msk)
        moms[slug] = L.moments(det, df.dt_s.values, msk)
        idx = np.where(msk)[0]
        Lk = np.zeros(len(df)); LT = np.zeros(len(df)); st = np.zeros(len(df))
        for e in det["episodes"]:
            Lk[e["k0"]] += e["lost_pkts"]; LT[e["k0"]] += e["lost_time_s"]; st[e["k0"]] += 1
        per_int[slug] = np.c_[det["m"][idx], df.dt_s.values[idx], Lk[idx], LT[idx], st[idx]]
    moms["pooled"] = pool(moms)
    return moms, per_int


def boot_moments(arrs, rng, flights):
    tot = np.zeros(5)
    for s in flights:
        a = arrs[s]
        n = len(a)
        nb = int(np.ceil(n / BLOCK))
        starts = rng.integers(0, max(1, n - BLOCK + 1), nb)
        rows = np.concatenate([a[s0:s0 + BLOCK] for s0 in starts])[:n]
        tot += rows.sum(0)
    M, T, Lp, LT, ne = tot
    return dict(p_obs=LT / T, ep_rate_per_100s=100 * ne / T, mean_lost_time_s=LT / ne if ne else 0.0), ne


def paper_conditions(scope, ops):
    rows = []
    obs, _ = observed(ops)
    for ci, (p, lb) in enumerate([(p, lb) for p in PAPER_P for lb in PAPER_LB]):
        TB = lb * L.T_SLOT_AUTHORS
        rng = np.random.default_rng(62100 + ci)
        sims = np.array([[pool(sim_moments(ops, p, TB, rng))[m] for m in MOM] for _ in range(200)])
        o = np.array([obs["pooled"][m] for m in MOM])
        row = dict(scope=scope, p_loss=p, L_B=lb, T_B_s=TB)
        for c, m in enumerate(MOM):
            row[f"sim_{m}_mean"] = sims[:, c].mean()
            row[f"sim_{m}_q025"] = np.quantile(sims[:, c], 0.025)
            row[f"sim_{m}_q975"] = np.quantile(sims[:, c], 0.975)
            row[f"obs_{m}"] = o[c]
            row[f"mc_frac_sim_le_obs_{m}"] = float((sims[:, c] <= o[c]).mean())
        rows.append(row)
    return rows


def main():
    scopes = sys.argv[1:] or ["airborne", "trajectory"]
    out_path = L.TABLES / "t_channel_calibration.json"
    result = json.loads(out_path.read_text()) if out_path.exists() else {}
    paper_rows = []
    for scope in scopes:
        print("scope", scope, flush=True)
        ops = load_ops(scope)
        mean, sd = surfaces(scope)
        obs, arrs = observed(ops)
        res = {}
        rng = np.random.default_rng(62062)
        for key in list(L.FLIGHTS) + ["pooled"]:
            flights = list(L.FLIGHTS) if key == "pooled" else [key]
            bm = [boot_moments(arrs, rng, flights) for _ in range(B_BOOT)]
            BM = np.array([[b[0][m] for m in MOM] for b in bm])
            has = np.array([b[1] > 0 for b in bm])
            w_sd = [BM[:, 0].std(ddof=1), BM[:, 1].std(ddof=1), BM[has, 2].std(ddof=1) if has.sum() > 2 else 1.0]
            fit = Fitter(mean[key], sd[key], w_sd=w_sd)
            p_hat, tb_hat, J = fit.fit(obs[key])
            boots, zero = [], 0
            for (ob, ne) in bm:
                if ne == 0:
                    zero += 1
                    boots.append((0.0, np.nan))
                    continue
                pb, tbb, _ = fit.fit(ob)
                boots.append((pb, tbb))
            boots = np.array(boots)
            ok = np.isfinite(boots[:, 1])
            naive_tb = obs[key]["mean_lost_time_s"]
            res[key] = dict(
                observed=dict((m, float(obs[key][m])) for m in MOM) | ({"n_episodes": obs[key]["n_episodes"], "T_obs_s": obs[key]["T_obs_s"]} if key != "pooled" else {}),
                naive_moments=dict(p=float(obs[key]["p_obs"]), T_B_s=float(naive_tb),
                                   note="p = lost/expected probe packets; T_B = mean lost-time per detected episode (assumes one burst per episode)"),
                weights_sd_obs=dict(zip(MOM, [float(x) for x in w_sd])),
                smm=dict(p_loss=p_hat, T_B_s=tb_hat, L_B_equiv_packets_0p2057s=tb_hat / L.T_SLOT_AUTHORS, J=J,
                         p_ci95=[float(np.quantile(boots[:, 0], 0.025)), float(np.quantile(boots[:, 0], 0.975))],
                         T_B_ci95=[float(np.quantile(boots[ok, 1], 0.025)), float(np.quantile(boots[ok, 1], 0.975))] if ok.sum() > 10 else None,
                         boot_reps=B_BOOT, boot_reps_without_episodes=zero,
                         grid_edge_hit=bool(p_hat >= P_GRID[-1] * 0.99 or tb_hat >= TB_GRID[-1] * 0.99 or tb_hat <= TB_GRID[0] * 1.01)))
            print(f"  {key:14s} obs={[round(obs[key][m], 4) for m in MOM]} -> p={p_hat:.4f} TB={tb_hat:.3f}s "
                  f"p95CI={res[key]['smm']['p_ci95']} TB95CI={res[key]['smm']['T_B_ci95']} J={J:.2f}", flush=True)
        result[scope] = res
        paper_rows += paper_conditions(scope, ops)
    pooled_air = result.get("airborne", {}).get("pooled", {}).get("smm")
    result["meta"] = dict(
        generated_by="s62_channel_calibrate.py", method="simulated method of moments on the 1-s observation operator (see docstring)",
        moments=MOM, P_GRID=[float(P_GRID[0]), float(P_GRID[-1]), len(P_GRID)], TB_GRID=[float(TB_GRID[0]), float(TB_GRID[-1]), len(TB_GRID)],
        R_REP=R_REP, bootstrap=dict(type="moving block, per flight", block_intervals=BLOCK, B=B_BOOT, seed=62062),
        seeds=dict(grid=f"{SEED0}+grid_index", paper_conditions="62100+condition_index"),
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=__import__("scipy").__version__),
        link=("GCS->UAV uplink of the Mission Planner C2 session (ArduPilot MAVLink chan 1 = SERIAL1/TELEM1, MAVLink2 @115200), "
              "probe = GCS messages counted by the autopilot (rxp); not the cellular video link, not the downlink"),
        inputs_sha256={f"series_{s}.csv": L.sha256(L.CDIR / f"series_{s}.csv") for s in L.FLIGHTS},
        proposed_condition=(dict(name="trace-calibrated (pooled airborne SMM)", p_loss=pooled_air["p_loss"], T_B_s=pooled_air["T_B_s"],
                                 L_B_equiv=pooled_air["L_B_equiv_packets_0p2057s"], p_ci95=pooled_air["p_ci95"], T_B_ci95=pooled_air["T_B_ci95"],
                                 plus="trace-driven replay of link_trace_<flight>.csv (s64) as a non-parametric condition")
                            if pooled_air else None))
    out_path.write_text(json.dumps(result, indent=1, default=float))
    if paper_rows:
        f = L.TABLES / "t_channel_paper_conditions.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        new = pd.DataFrame(paper_rows)
        if len(old):
            old = old[~old.scope.isin(new.scope.unique())]
        pd.concat([old, new]).to_csv(f, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
