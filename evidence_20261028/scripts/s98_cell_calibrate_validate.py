# -*- coding: utf-8 -*-
"""S98 - Calibrate and validate the continuous-time Gilbert-Elliott channel on the DUCC cellular uplink (agent C2).

Same method as agent C (s62/s63): simulated method of moments (indirect inference). Every candidate parameter
vector is pushed through the SAME observation operator as the data and matched on the observed moments with a
fixed diagonal weight matrix (1 / moving-block-bootstrap variance of the observed moments); the GE generator is
s69_channel_lib.fast_ge (same law as common.TimeGE) for the grid, and common.TimeGE itself for validation.

Observation operator (DUCC): for each flight x link, the datagrams of every airborne, observable dataset row r
(sent_r datagrams, evenly spaced over [t_r, t_r + dt_r), i.e. the measured ~86 datagram/s iperf stream) are
lost iff the channel is Bad at the send time (GE) or, in the p_G variant, also with probability p_G when Good.
Lost datagrams are counted per row (the 0.5-s grain of the dataset) and the row series is summarised by
  m1 p                       lost / sent
  m2 q                       share of rows with >= 1 lost datagram
  m3 lost_per_lossy_row      mean lost datagrams per lossy row
  m4 dense_share             share of lost datagrams in rows with >= 5 lost (>= ~12 % of the row)
  m5 period_rows             mean length (rows) of runs of consecutive lossy rows
Models: GE (p, T_B), Bad = loss, Good = no loss (common.TimeGE); GE+p_G (pi_B, T_B, p_G), total p = pi_B + (1-pi_B) p_G.
Scopes: site A, B, C and pooled. CI: moving-block bootstrap of the observed row series (60 rows ~ 30 s, B = 500,
seed 98062), re-fitted on the same simulated surfaces.

Validation (R = 500 replicates through the same operator, seeds 98500 + r): common.TimeGE at the fitted GE
parameters, and TimeGE + independent Good-state residual loss at the GE+p_G parameters. Tests: number of loss
periods, p, q (two-sided MC p); loss-period length, complete loss-free run length and lost-per-lossy-row
distributions (two-sample KS and k-sample Anderson-Darling, asymptotic p AND parametric-bootstrap MC p for both
statistics); ACF of the per-row loss fraction (lags 1, 2, 3, 5, 10, 60 rows) against the 95 % simulation band;
dispersion index of lossy rows in 30-s windows. ALL results are written, including rejections.

C2 comparison: the same MC Anderson-Darling procedure is applied to agent C's own C2 uplink validation
(s63 functions, pooled parameters p = 0.058, T_B = 2.39 s, R = 500, seeds 63000 + r as in s63) so that the
asymptotic AD p-values (0.021 / 0.031 reported by agent C) can be set beside MC p-values.

Usage: PY s98_cell_calibrate_validate.py [calibrate] [validate] [c2]   (default: all). 4 worker processes.
Grid seeds: 98000 + grid index. Outputs: local_data/evidence_20261028/C2/smm_cell_<model>.npz (cache),
tables/t_cell_calibration.json, tables/t_cell_validation.csv/.json, tables/t_cell_c2_ad_mc.csv
"""
from __future__ import annotations

import json
import multiprocessing as mp
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s69_channel_lib as L  # noqa: E402
from s97_cell_characterize import load_index, load_series, segments, acf_lags  # noqa: E402

C2DIR = L.PAPER / "local_data" / "evidence_20261028" / "C2"
NPROC = 4
MOM = ("p", "q", "lost_per_lossy_row", "dense_share", "period_rows")
DENSE = 5
SCOPES = ("A", "B", "C", "pooled")
GE_P = np.geomspace(2e-4, 0.05, 30)
GE_TB = np.geomspace(0.002, 30.0, 30)
PG_PI = np.geomspace(1e-5, 0.02, 18)
PG_TB = np.geomspace(0.01, 30.0, 18)
PG_PG = np.r_[0.0, np.geomspace(1e-4, 0.005, 11)]
R_GE, R_PG = 8, 4
BLOCK, B_BOOT = 60, 500
R_VAL = 500
LAGS_V = (1, 2, 3, 5, 10, 60)
WIN_S = 30.0


# ----------------------------------------------------------------------------------------------
# Observation operator
# ----------------------------------------------------------------------------------------------
class CellOperator:
    """Row grid + datagram send times of one flight x link (airborne & observable rows only)."""

    def __init__(self, flight, link, site):
        s, m = load_series(flight, link)
        self.flight, self.link, self.site = flight, link, site
        idx = np.where(m)[0]
        self.t = s.t_unix.values[idx]
        self.dt = s.dt_s.values[idx]
        self.sent = s.sent.values[idx].astype(int)
        self.lost_obs = s.lost.values[idx].astype(int)
        # contiguity: rows i and i+1 (in idx) are adjacent in the original series
        self.contig = np.r_[False, np.diff(idx) == 1]
        n = self.sent
        self.row_of_pkt = np.repeat(np.arange(len(n)), n)
        j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        self.times = self.t[self.row_of_pkt] + (j + 0.5) * (self.dt / np.maximum(n, 1))[self.row_of_pkt]
        self.t0, self.t1 = float(self.t[0]), float(self.t[-1] + self.dt[-1])

    def count(self, lost_pkt):
        return np.bincount(self.row_of_pkt[lost_pkt], minlength=len(self.sent))

    def simulate(self, p, TB, rng, pG=0.0, ge=None):
        if ge is None:
            edges, bad = L.fast_ge(self.t0, self.t1, p, TB, rng)
        else:
            edges, bad = ge
        lp = L.lost_at(edges, bad, self.times) if (p > 0 or ge is not None) else np.zeros(len(self.times), bool)
        if pG > 0:
            lp = lp | (rng.random(len(self.times)) < pG)
        return self.count(lp)


def row_sums(lost, sent, contig):
    """Additive sufficient statistics of one row series: sent, lost, lossy rows, dense lost, period starts, rows."""
    lossy = lost > 0
    start = lossy & ~(np.r_[False, lossy[:-1]] & contig)
    return np.array([sent.sum(), lost.sum(), lossy.sum(), lost[lost >= DENSE].sum(), start.sum(), len(lost)], float)


def row_arrays(lost, sent, contig):
    lossy = lost > 0
    start = lossy & ~(np.r_[False, lossy[:-1]] & contig)
    return np.c_[sent, lost, lossy, np.where(lost >= DENSE, lost, 0), start, np.ones(len(lost))].astype(float)


def moments_from_sums(S):
    sent, lost, lossy, dense, starts, rows = S
    return np.array([lost / sent if sent else np.nan, lossy / rows if rows else np.nan,
                     lost / lossy if lossy else 0.0, dense / lost if lost else 0.0,
                     lossy / starts if starts else 0.0])


# ----------------------------------------------------------------------------------------------
# Grid (surfaces)
# ----------------------------------------------------------------------------------------------
_OPS = None


def _init():
    global _OPS
    idx = load_index()
    _OPS = [CellOperator(r.flight, r.link, r.site) for _, r in idx.iterrows()]


def _scope_sums(per_op):
    out = {}
    for sc in SCOPES:
        out[sc] = sum(s for o, s in zip(_OPS, per_op) if sc == "pooled" or o.site == sc)
    return out


def _grid_job(args):
    gi, model, pars, R = args
    rng = np.random.default_rng(98000 + gi)
    acc = {sc: np.zeros(len(MOM)) for sc in SCOPES}
    for _ in range(R):
        per_op = []
        for o in _OPS:
            if model == "ge":
                lost = o.simulate(pars[0], pars[1], rng)
            else:
                lost = o.simulate(pars[0], pars[1], rng, pG=pars[2])
            per_op.append(row_sums(lost, o.sent, o.contig))
        ss = _scope_sums(per_op)
        for sc in SCOPES:
            acc[sc] += moments_from_sums(ss[sc]) / R
    return gi, acc


def surfaces(model):
    f = C2DIR / f"smm_cell_{model}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return z["mean"].item()
    if model == "ge":
        axes = (GE_P, GE_TB); R = R_GE
    else:
        axes = (PG_PI, PG_TB, PG_PG); R = R_PG
    shape = tuple(len(a) for a in axes)
    grid = list(np.ndindex(*shape))
    jobs = [(gi, model, tuple(float(axes[d][ix[d]]) for d in range(len(axes))), R) for gi, ix in enumerate(grid)]
    mean = {sc: np.zeros(shape + (len(MOM),)) for sc in SCOPES}
    t0 = time.time()
    with mp.Pool(NPROC, initializer=_init) as pool:
        for n, (gi, acc) in enumerate(pool.imap_unordered(_grid_job, jobs, chunksize=2)):
            for sc in SCOPES:
                mean[sc][grid[gi]] = acc[sc]
            if n % 100 == 0:
                print(f"  {model}: {n}/{len(jobs)} grid points, {time.time() - t0:.0f} s", flush=True)
    np.savez(f, mean=mean)
    return mean


def _ax(a):
    return np.log(a + 5e-5) if a[0] == 0 else np.log(a)


class Fitter:
    """Weighted distance with fixed diagonal weights 1/s_obs^2 (s_obs = block-bootstrap SD), as in s62."""

    def __init__(self, mean, axes, w_sd, n_fine):
        la = [_ax(a) for a in axes]
        fine = [np.linspace(x[0], x[-1], n) for x, n in zip(la, n_fine)]
        G = np.meshgrid(*fine, indexing="ij")
        pts = np.stack([g.ravel() for g in G], 1)
        self.mu = np.stack([RegularGridInterpolator(la, mean[..., c])(pts) for c in range(len(MOM))], 1)
        self.vals = [np.exp(f) - (5e-5 if a[0] == 0 else 0.0) for f, a in zip(fine, axes)]
        self.shape = tuple(n_fine)
        self.sd = np.maximum(np.asarray(w_sd, float), np.array([2e-5, 1e-3, 0.02, 0.01, 0.02]))[None, :]

    def fit(self, obs):
        J = (((self.mu - np.asarray(obs)[None, :]) / self.sd) ** 2).sum(1)
        k = int(np.nanargmin(J))
        ix = np.unravel_index(k, self.shape)
        return tuple(float(max(0.0, v[i])) for v, i in zip(self.vals, ix)), float(J[k])


def observed_arrays(ops):
    return {id(o): row_arrays(o.lost_obs, o.sent, o.contig) for o in ops}


def boot(arrs, sel, rng):
    tot = np.zeros(6)
    for o in sel:
        a = arrs[id(o)]
        n = len(a)
        nb = int(np.ceil(n / BLOCK))
        st = rng.integers(0, max(1, n - BLOCK + 1), nb)
        tot += np.concatenate([a[s:s + BLOCK] for s in st])[:n].sum(0)
    return moments_from_sums(tot)


def calibrate():
    _init()
    ops = _OPS
    arrs = observed_arrays(ops)
    res = {}
    for model in ("ge", "ge_pg"):
        print("surface", model, flush=True)
        mean = surfaces(model)
        axes = (GE_P, GE_TB) if model == "ge" else (PG_PI, PG_TB, PG_PG)
        n_fine = (160, 160) if model == "ge" else (60, 60, 40)
        res[model] = {}
        for sc in SCOPES:
            sel = [o for o in ops if sc == "pooled" or o.site == sc]
            obs = moments_from_sums(sum(arrs[id(o)].sum(0) for o in sel))
            rng = np.random.default_rng(98062)
            BM = np.array([boot(arrs, sel, rng) for _ in range(B_BOOT)])
            w_sd = BM.std(0, ddof=1)
            fit = Fitter(mean[sc], axes, w_sd, n_fine)
            par, J = fit.fit(obs)
            bp = np.array([fit.fit(b)[0] for b in BM])
            names = ("p_loss", "T_B_s") if model == "ge" else ("pi_B", "T_B_s", "p_G")
            mu_fit = fit.mu[np.argmin((((fit.mu - obs[None, :]) / fit.sd) ** 2).sum(1))]
            d = dict(observed=dict(zip(MOM, map(float, obs))), weights_sd_obs=dict(zip(MOM, map(float, w_sd))),
                     fitted_moments=dict(zip(MOM, map(float, mu_fit))), J=J, df_overid=len(MOM) - len(names),
                     J_chi2_p_indicative=float(stats.chi2.sf(J, len(MOM) - len(names))),
                     n_flight_links=len(sel), T_obs_s=float(sum(o.dt.sum() for o in sel)))
            for i, nm in enumerate(names):
                d[nm] = par[i]
                d[nm + "_ci95"] = [float(np.quantile(bp[:, i], 0.025)), float(np.quantile(bp[:, i], 0.975))]
            if model == "ge_pg":
                d["p_total"] = par[0] + (1 - par[0]) * par[2]
                d["share_loss_good_residual"] = (1 - par[0]) * par[2] / d["p_total"] if d["p_total"] > 0 else np.nan
                d["T_G_s"] = par[1] * (1 - par[0]) / par[0] if par[0] > 0 else np.inf
            else:
                d["T_G_s"] = par[1] * (1 - par[0]) / par[0]
            edge = [bool(par[i] <= ax[0] * 1.01 or par[i] >= ax[-1] * 0.99) for i, ax in enumerate(axes) if ax[0] > 0]
            d["grid_edge_hit"] = any(edge)
            res[model][sc] = d
            print(f"  {model:6s} {sc:6s} obs={np.round(obs, 4)} fit={np.round(mu_fit, 4)} par={[round(x, 5) for x in par]} J={J:.1f}", flush=True)
    res["meta"] = dict(generated_by="s98_cell_calibrate_validate.py", moments=MOM, dense_threshold=DENSE,
                       grids=dict(ge=dict(p=[GE_P[0], GE_P[-1], len(GE_P)], T_B=[GE_TB[0], GE_TB[-1], len(GE_TB)], R=R_GE),
                                  ge_pg=dict(pi_B=[PG_PI[0], PG_PI[-1], len(PG_PI)], T_B=[PG_TB[0], PG_TB[-1], len(PG_TB)],
                                             p_G=[0.0] + [PG_PG[1], PG_PG[-1], len(PG_PG) - 1], R=R_PG)),
                       bootstrap=dict(block_rows=BLOCK, B=B_BOOT, seed=98062), grid_seed="98000 + grid index",
                       note="J_chi2_p_indicative assumes optimal weights and ignores simulation noise: indicative only",
                       versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=__import__("scipy").__version__))
    (L.TABLES / "t_cell_calibration.json").write_text(json.dumps(res, indent=1, default=float))
    return res


# ----------------------------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------------------------
def summarize_rows(o, lost):
    lossy = lost > 0
    per, good = [], []
    # contiguous stretches by o.contig
    brk = np.where(~o.contig)[0].tolist() + [len(lost)]
    f = lost / np.maximum(o.sent, 1)
    fs = []
    for a, b in zip(brk[:-1], brk[1:]):
        l = lossy[a:b]
        fs.append(f[a:b])
        k, n, last_end = 0, b - a, None
        while k < n:
            if l[k]:
                s = k
                while k + 1 < n and l[k + 1]:
                    k += 1
                per.append(k - s + 1)
                if last_end is not None:
                    good.append(float(o.dt[a + last_end + 1:a + s].sum()))
                last_end = k
            k += 1
    edges = np.arange(o.t0, o.t1 + WIN_S, WIN_S)
    cnt = np.histogram(o.t[lossy], edges)[0]
    return dict(per=per, good=good, lpr=list(lost[lossy]), fs=fs, cnt=cnt,
                sums=row_sums(lost, o.sent, o.contig))


def pooled_acf(fs_list):
    fs = [x for x in fs_list if len(x) > 130]
    lens = np.array([len(x) for x in fs], float)
    return np.nansum([acf_lags(x, LAGS_V) * len(x) for x in fs], 0) / lens.sum()


def ad_stat(a, b):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = stats.anderson_ksamp([np.asarray(a, float), np.asarray(b, float)])
        return float(r.statistic), float(r.pvalue)
    except Exception:
        return np.nan, np.nan


def mc_tests(emp, sims, ref_n=40):
    """KS and AD: asymptotic p (emp vs pooled reference) and MC p (each replicate vs the same reference)."""
    emp = np.asarray(emp, float)
    ref = np.concatenate([np.asarray(s, float) for s in sims[:ref_n] if len(s)]) if any(len(s) for s in sims[:ref_n]) else np.array([])
    rest = [np.asarray(s, float) for s in sims[ref_n:] if len(s)]
    if len(emp) == 0 or len(ref) == 0 or not rest:
        return dict(n_emp=len(emp), ks_D=np.nan, ks_p_asym=np.nan, ks_p_mc=np.nan, ad_stat=np.nan, ad_p_asym_capped=np.nan, ad_p_mc=np.nan)
    ks = stats.ks_2samp(emp, ref)
    ad, adp = ad_stat(emp, ref)
    Ds = np.array([stats.ks_2samp(s, ref).statistic for s in rest])
    As = np.array([ad_stat(s, ref)[0] for s in rest])
    return dict(n_emp=len(emp), n_ref=len(ref), ks_D=float(ks.statistic), ks_p_asym=float(ks.pvalue), ks_p_mc=float((Ds >= ks.statistic).mean()),
                ad_stat=ad, ad_p_asym_capped=adp, ad_p_mc=float((As >= ad).mean()), mc_reps=len(rest))


def two_sided(obs, sims):
    sims = np.asarray(sims, float); sims = sims[np.isfinite(sims)]
    return float(min(1.0, 2 * min((sims <= obs).mean(), (sims >= obs).mean()))) if len(sims) else np.nan


def _val_job_full(args):
    r, model, par_by_site = args
    rng = np.random.default_rng(98500 + r)
    from common import TimeGE
    out = []
    for o in _OPS:
        par = par_by_site[o.site]
        ge = TimeGE(o.t0, o.t1, par[0], par[1], rng)
        lost = o.simulate(par[0], par[1], rng, pG=(par[2] if model == "ge_pg" else 0.0), ge=(ge.edges, ge.bad))
        s = summarize_rows(o, lost)
        s["acf_w"] = (pooled_acf(s["fs"]) if any(len(x) > 130 for x in s["fs"]) else np.full(len(LAGS_V), np.nan),
                      sum(len(x) for x in s["fs"] if len(x) > 130))
        s.pop("fs")
        out.append(s)
    return r, out


def validate(cal):
    _init()
    ops = _OPS
    emp = []
    for o in ops:
        s = summarize_rows(o, o.lost_obs)
        s["acf_w"] = (pooled_acf(s["fs"]) if any(len(x) > 130 for x in s["fs"]) else np.full(len(LAGS_V), np.nan),
                      sum(len(x) for x in s["fs"] if len(x) > 130))
        s.pop("fs")
        emp.append(s)
    rows = []
    figdata = {}
    for model in ("ge", "ge_pg"):
        for parscope in ("pooled", "site"):
            if parscope == "pooled":
                p = cal[model]["pooled"]
                pb = {sc: ((p["p_loss"], p["T_B_s"]) if model == "ge" else (p["pi_B"], p["T_B_s"], p["p_G"])) for sc in ("A", "B", "C")}
            else:
                pb = {sc: ((cal[model][sc]["p_loss"], cal[model][sc]["T_B_s"]) if model == "ge"
                           else (cal[model][sc]["pi_B"], cal[model][sc]["T_B_s"], cal[model][sc]["p_G"])) for sc in ("A", "B", "C")}
            t0 = time.time()
            with mp.Pool(NPROC, initializer=_init) as pool:
                sims = dict(pool.imap_unordered(_val_job_full, [(r, model, pb) for r in range(R_VAL)], chunksize=5))
            sims = [sims[r] for r in range(R_VAL)]
            print(f"  validation {model}/{parscope}: {time.time() - t0:.0f} s", flush=True)
            for sc in SCOPES:
                ii = [i for i, o in enumerate(ops) if sc == "pooled" or o.site == sc]
                cat = lambda S, k: np.concatenate([np.asarray(S[i][k], float) for i in ii])  # noqa: E731
                e_per, e_good, e_lpr = cat(emp, "per"), cat(emp, "good"), cat(emp, "lpr")
                s_per = [cat(S, "per") for S in sims]; s_good = [cat(S, "good") for S in sims]; s_lpr = [cat(S, "lpr") for S in sims]
                e_m = moments_from_sums(sum(emp[i]["sums"] for i in ii))
                s_m = np.array([moments_from_sums(sum(S[i]["sums"] for i in ii)) for S in sims])
                e_np = sum(emp[i]["sums"][4] for i in ii)
                s_np = np.array([sum(S[i]["sums"][4] for i in ii) for S in sims])

                def acfw(S):
                    w = np.array([S[i]["acf_w"][1] for i in ii], float)
                    a = np.array([np.nan_to_num(S[i]["acf_w"][0]) for i in ii])
                    return (a * w[:, None]).sum(0) / w.sum()
                e_acf = acfw(emp); s_acf = np.array([acfw(S) for S in sims])
                ce = np.concatenate([emp[i]["cnt"] for i in ii])
                disp_e = ce.var(ddof=1) / ce.mean() if ce.mean() > 0 else np.nan
                disp_s = []
                for S in sims:
                    c = np.concatenate([S[i]["cnt"] for i in ii])
                    disp_s.append(c.var(ddof=1) / c.mean() if c.mean() > 0 else np.nan)
                pr = pb["A"] if sc == "pooled" else pb[sc]
                row = dict(model=model, params_from=parscope, scope=sc, R=R_VAL,
                           pi_or_p=pr[0], T_B_s=pr[1], p_G=(pr[2] if model == "ge_pg" else 0.0))
                for c, m in enumerate(MOM):
                    row[f"{m}_obs"] = float(e_m[c]); row[f"{m}_sim_med"] = float(np.nanmedian(s_m[:, c]))
                    row[f"{m}_sim_q025"] = float(np.nanquantile(s_m[:, c], .025)); row[f"{m}_sim_q975"] = float(np.nanquantile(s_m[:, c], .975))
                    row[f"{m}_p_mc"] = two_sided(e_m[c], s_m[:, c])
                row.update(n_periods_obs=float(e_np), n_periods_sim_med=float(np.median(s_np)), n_periods_p_mc=two_sided(e_np, s_np),
                           dispersion30s_obs=float(disp_e), dispersion30s_sim_med=float(np.nanmedian(disp_s)),
                           dispersion30s_p_mc=two_sided(disp_e, disp_s))
                for nm, e, s in (("period_rows", e_per, s_per), ("good_run_s", e_good, s_good), ("lost_per_lossy_row", e_lpr, s_lpr)):
                    for k, v in mc_tests(e, s).items():
                        row[f"dist_{nm}_{k}"] = v
                for j, lag in enumerate(LAGS_V):
                    row[f"acf{lag}_obs"] = float(e_acf[j])
                    row[f"acf{lag}_sim_q025"] = float(np.nanquantile(s_acf[:, j], .025))
                    row[f"acf{lag}_sim_q975"] = float(np.nanquantile(s_acf[:, j], .975))
                    row[f"acf{lag}_inside_band"] = bool(row[f"acf{lag}_sim_q025"] <= e_acf[j] <= row[f"acf{lag}_sim_q975"])
                rows.append(row)
                if sc == "pooled" and parscope == "pooled":
                    figdata[model] = dict(e_per=e_per, s_per=s_per, e_good=e_good, s_good=s_good, e_lpr=e_lpr, s_lpr=s_lpr,
                                          e_acf=e_acf, s_acf=s_acf)
                print(f"   {model}/{parscope}/{sc}: " + ", ".join(f"{k}={v:.3g}" for k, v in row.items()
                      if isinstance(v, float) and (k.endswith("_p_mc") or k.endswith("p_asym") or k.endswith("p_asym_capped"))), flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(L.TABLES / "t_cell_validation.csv", index=False, float_format="%.6g")
    (L.TABLES / "t_cell_validation.json").write_text(json.dumps(dict(
        generated_by="s98_cell_calibrate_validate.py", R=R_VAL, channel_class="common.TimeGE (+ independent Good-state loss p_G for ge_pg)",
        seeds="98500 + replicate", mc_reference="first 40 replicates pooled = reference sample; MC p from the remaining 460",
        note="asymptotic KS/AD p are reported but are not exact for discrete (row-count) data; MC p uses the same statistic "
             "under the fitted model and the same observation operator", rows=rows), indent=1, default=float))
    np.savez_compressed(C2DIR / "validation_figdata.npz", **{f"{m}__{k}": (np.array(v, dtype=object) if isinstance(v, list) else v)
                                                              for m, d in figdata.items() for k, v in d.items()})
    return tab


# ----------------------------------------------------------------------------------------------
# C2 (agent C) Anderson-Darling: asymptotic vs Monte Carlo
# ----------------------------------------------------------------------------------------------
def c2_ad():
    import s63_channel_validate as V  # read-only reuse of agent C's functions
    from s62_channel_calibrate import load_ops
    cal = json.loads((L.TABLES / "t_channel_calibration.json").read_text())["airborne"]["pooled"]["smm"]
    ops = load_ops("airborne")
    emp = {}
    for slug, o in ops.items():
        df = o["df"]
        det = L.detect(df.n_rx.values, df.dt_s.values, np.nan_to_num(df.rate_hz.values), o["mask"])
        emp[slug] = V.summarize(det, o)
    sims = {s: [] for s in L.FLIGHTS}
    for r in range(R_VAL):
        rng = np.random.default_rng(63000 + r)  # identical seeds to s63 (pooled parameters)
        for s in L.FLIGHTS:
            sims[s].append(V.summarize(V.realize(ops[s]["op"], cal["p_loss"], cal["T_B_s"], rng), ops[s]))
    rows = []
    for nm, key in (("lost_time", "lost_time"), ("span", "span"), ("good_run", "good"), ("loss_frac_interval", "f")):
        e = np.concatenate([np.asarray(emp[s][key], float) for s in L.FLIGHTS])
        S = [np.concatenate([np.asarray(sims[s][r][key], float) for s in L.FLIGHTS]) for r in range(R_VAL)]
        # agent C's convention: emp vs ALL replicates pooled (asymptotic), MC KS against the same pool
        pool = np.concatenate([x for x in S if len(x)])
        ks = stats.ks_2samp(e, pool)
        ad, adp = ad_stat(e, pool)
        res = mc_tests(e, S)
        rows.append(dict(source="C2 uplink (agent C, s63 pooled params)", p_loss=cal["p_loss"], T_B_s=cal["T_B_s"], statistic=nm,
                         n_emp=len(e), ks_D_vs_allpool=float(ks.statistic), ks_p_asym_vs_allpool=float(ks.pvalue),
                         ad_stat_vs_allpool=ad, ad_p_asym_capped_vs_allpool=adp,
                         **{k: v for k, v in res.items() if k != "n_emp"}))
        print("  C2", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(L.TABLES / "t_cell_c2_ad_mc.csv", index=False, float_format="%.6g")


def main():
    warnings.filterwarnings("ignore", message=".*p-value capped.*")
    warnings.filterwarnings("ignore", message=".*p-value floored.*")
    steps = sys.argv[1:] or ["calibrate", "validate", "c2"]
    cal = None
    if "calibrate" in steps:
        cal = calibrate()
    if "validate" in steps:
        cal = cal or json.loads((L.TABLES / "t_cell_calibration.json").read_text())
        validate(cal)
    if "c2" in steps:
        c2_ad()


if __name__ == "__main__":
    main()
