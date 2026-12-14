# -*- coding: utf-8 -*-
"""S63 - Validate the calibrated Gilbert-Elliott channel against the measured uplink (F-14, agent C).

At the SMM estimate of s62 (scope 'airborne'; pooled parameters and per-flight parameters), R = 500
replicates of common.TimeGE (the very class used by the twin / video scripts) are pushed through the
same 1-s observation operator as the data (s69_channel_lib). Compared:
  * number of loss episodes (per flight, pooled)                      -> two-sided Monte Carlo p
  * lost time per episode, episode span, completed good-run durations -> KS / Anderson-Darling (asymptotic,
    reported for completeness) and Monte Carlo KS p (parametric bootstrap of the KS statistic)
  * per-interval loss fraction f_k                                      -> Monte Carlo KS p
  * ACF of f_k, lags 1..10                                              -> 95 % simulation band
  * stationarity: dispersion index of episode counts in 30-s windows, share of episodes at >= 200 m from Home
Seeds: 63000 + replicate (pooled), 63500 + 1000*flight_index + replicate (per flight).
Outputs: tables/t_channel_validation.csv/.json, figures/fig_channel_validation.pdf/.png, figures/fig_channel_conditions.pdf/.png
"""
from __future__ import annotations

import json
import warnings
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s69_channel_lib as L  # noqa: E402
from common import TimeGE  # noqa: E402  (read-only import of the twin/video channel)
from s62_channel_calibrate import load_ops, PAPER_P, PAPER_LB  # noqa: E402

R = 500
SCOPE = "airborne"
WIN = 30.0
DIST_THR = 200.0
BLUE, ORANGE, GREY, AQUA = "#2a78d6", "#eb6834", "#8a8984", "#1baf7a"


def realize(op, p, TB, rng):
    ge = TimeGE(op.t_edges[0], op.t_edges[-1], p, TB, rng)
    det, _ = op.simulate(p, TB, rng, ge=(ge.edges, ge.bad))
    return det


def summarize(det, o):
    op, df = o["op"], o["df"]
    eps = det["episodes"]
    gr, _ = L.good_runs(det, op.dt, op.obs)
    f = det["f"][op.obs]
    tmid = 0.5 * (op.t_edges[:-1] + op.t_edges[1:])
    st = np.array([tmid[e["k0"]] for e in eps])
    # dispersion index of episode starts in 30-s windows over observable span
    edges = np.arange(op.t_edges[0], op.t_edges[-1] + WIN, WIN)
    cnt = np.histogram(st, edges)[0] if len(st) else np.zeros(len(edges) - 1)
    disp = cnt.var(ddof=1) / cnt.mean() if cnt.mean() > 0 else np.nan
    dist = df.dist_home_2d_m.values
    far = np.array([dist[e["k0"]] >= DIST_THR for e in eps], bool)
    return dict(n_ep=len(eps), lost_time=[e["lost_time_s"] for e in eps], span=[e["span_s"] for e in eps],
                good=list(gr), f=f, acf=L.acf(f, 10), cnt=cnt, disp=disp, n_far=int(far.sum()),
                share_time_far=float(op.dt[op.obs & (dist >= DIST_THR)].sum() / op.dt[op.obs].sum()))


def mc_ks(emp, sims):
    """KS distance of the empirical sample to the pooled simulated sample, and the parametric-bootstrap p."""
    nonempty = [np.asarray(s, float) for s in sims if len(s)]
    pool = np.concatenate(nonempty) if nonempty else np.array([])
    if len(emp) == 0 or len(pool) == 0:
        return dict(n_emp=len(emp), D=np.nan, p_asym=np.nan, p_mc=np.nan, ad_stat=np.nan, ad_p=np.nan)
    D = stats.ks_2samp(emp, pool).statistic
    p_as = stats.ks_2samp(emp, pool).pvalue
    Ds = np.array([stats.ks_2samp(s, pool).statistic for s in sims if len(s)])
    try:
        ad = stats.anderson_ksamp([np.asarray(emp, float), pool])
        ad_s, ad_p = float(ad.statistic), float(ad.pvalue)
    except Exception:
        ad_s, ad_p = np.nan, np.nan
    return dict(n_emp=len(emp), D=float(D), p_asym=float(p_as), p_mc=float((Ds >= D).mean()), ad_stat=ad_s, ad_p_capped=ad_p)


def two_sided(obs, sims):
    sims = np.asarray(sims, float)
    sims = sims[np.isfinite(sims)]
    if not np.isfinite(obs) or len(sims) == 0:
        return np.nan
    return float(min(1.0, 2 * min((sims <= obs).mean(), (sims >= obs).mean())))


def ecdf_band(samples, grid):
    E = []
    for s in samples:
        s = np.sort(np.asarray(s, float))
        if len(s):
            E.append(np.searchsorted(s, grid, side="right") / len(s))
    E = np.array(E)
    return np.quantile(E, 0.025, 0), np.quantile(E, 0.975, 0)


def main():
    warnings.filterwarnings("ignore", message=".*p-value capped.*")
    warnings.filterwarnings("ignore", message=".*p-value floored.*")
    cal = json.loads((L.TABLES / "t_channel_calibration.json").read_text())[SCOPE]
    ops = load_ops(SCOPE)
    emp = {}
    for slug, o in ops.items():
        df = o["df"]
        det = L.detect(df.n_rx.values, df.dt_s.values, np.nan_to_num(df.rate_hz.values), o["mask"])
        emp[slug] = summarize(det, o)
    rows, sims_store = [], {}
    configs = [("pooled_params", None)] + [(f"own_params_{s}", s) for s in L.FLIGHTS]
    for cname, own in configs:
        flights = list(L.FLIGHTS) if own is None else [own]
        par = cal["pooled"]["smm"] if own is None else cal[own]["smm"]
        p, TB = par["p_loss"], par["T_B_s"]
        sims = {s: [] for s in flights}
        for r in range(R):
            seed = 63000 + r if own is None else 63500 + 1000 * list(L.FLIGHTS).index(own) + r
            rng = np.random.default_rng(seed)
            for s in flights:
                sims[s].append(summarize(realize(ops[s]["op"], p, TB, rng), ops[s]))
        sims_store[cname] = sims
        # pooled-over-flights quantities per replicate
        emp_lt = np.concatenate([emp[s]["lost_time"] for s in flights])
        emp_sp = np.concatenate([emp[s]["span"] for s in flights])
        emp_gr = np.concatenate([emp[s]["good"] for s in flights])
        emp_f = np.concatenate([emp[s]["f"] for s in flights])
        sim_lt = [np.concatenate([sims[s][r]["lost_time"] for s in flights]) for r in range(R)]
        sim_sp = [np.concatenate([sims[s][r]["span"] for s in flights]) for r in range(R)]
        sim_gr = [np.concatenate([sims[s][r]["good"] for s in flights]) for r in range(R)]
        sim_f = [np.concatenate([sims[s][r]["f"] for s in flights]) for r in range(R)]
        n_emp = sum(emp[s]["n_ep"] for s in flights)
        n_sim = np.array([sum(sims[s][r]["n_ep"] for s in flights) for r in range(R)])
        far_emp = sum(emp[s]["n_far"] for s in flights)
        far_sim = np.array([sum(sims[s][r]["n_far"] for s in flights) / max(1, sum(sims[s][r]["n_ep"] for s in flights)) for r in range(R)])
        lens = np.array([len(emp[s]["f"]) for s in flights], float)
        acf_emp = np.nansum([emp[s]["acf"] * len(emp[s]["f"]) for s in flights], 0) / lens.sum()
        acf_sim = np.array([np.nansum([np.nan_to_num(sims[s][r]["acf"]) * len(sims[s][r]["f"]) for s in flights], 0) / lens.sum() for r in range(R)])
        cnt_emp = np.concatenate([emp[s]["cnt"] for s in flights])
        disp_emp = cnt_emp.var(ddof=1) / cnt_emp.mean() if cnt_emp.mean() > 0 else np.nan
        disp_sim = []
        for r in range(R):
            c = np.concatenate([sims[s][r]["cnt"] for s in flights])
            disp_sim.append(c.var(ddof=1) / c.mean() if c.mean() > 0 else np.nan)
        row = dict(config=cname, p_loss=p, T_B_s=TB, R=R,
                   n_episodes_obs=n_emp, n_episodes_sim_median=float(np.median(n_sim)),
                   n_episodes_sim_q025=float(np.quantile(n_sim, 0.025)), n_episodes_sim_q975=float(np.quantile(n_sim, 0.975)),
                   n_episodes_p_mc=two_sided(n_emp, n_sim),
                   share_far_obs=far_emp / max(1, n_emp), share_far_sim_median=float(np.nanmedian(far_sim)),
                   share_far_p_mc_one_sided=float((far_sim >= far_emp / max(1, n_emp)).mean()),
                   dispersion_obs=float(disp_emp), dispersion_sim_median=float(np.nanmedian(disp_sim)),
                   dispersion_p_mc=two_sided(disp_emp, disp_sim))
        for name, e, s in (("lost_time", emp_lt, sim_lt), ("span", emp_sp, sim_sp), ("good_run", emp_gr, sim_gr), ("loss_frac_interval", emp_f, sim_f)):
            for k, v in mc_ks(e, s).items():
                row[f"{name}_{k}"] = v
        for lag in (1, 2, 3, 5, 10):
            row[f"acf{lag}_obs"] = float(acf_emp[lag - 1])
            row[f"acf{lag}_sim_q025"] = float(np.nanquantile(acf_sim[:, lag - 1], 0.025))
            row[f"acf{lag}_sim_q975"] = float(np.nanquantile(acf_sim[:, lag - 1], 0.975))
        rows.append(row)
        if own is None:
            fig_data = dict(emp_lt=emp_lt, sim_lt=sim_lt, emp_gr=emp_gr, sim_gr=sim_gr, acf_emp=acf_emp, acf_sim=acf_sim)
        print(cname, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if any(t in k for t in ("n_episodes", "p_mc", "share_far", "dispersion", "acf1"))}, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(L.TABLES / "t_channel_validation.csv", index=False, float_format="%.6g")
    (L.TABLES / "t_channel_validation.json").write_text(json.dumps(dict(
        generated_by="s63_channel_validate.py", scope=SCOPE, R=R, channel_class="common.TimeGE",
        seeds="63000+r (pooled params); 63500+1000*flight_index+r (own params)",
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=__import__("scipy").__version__),
        note=("asymptotic KS/AD p-values are not valid for discrete, grain-limited data and for small samples; "
              "p_mc (parametric bootstrap of the statistic through the same observation operator) is the reference"),
        rows=rows), indent=1, default=float))

    # ---------------- figure: validation (pooled params) ----------------
    fd = fig_data
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3))
    for a, (e, s, lab) in zip(ax[:2], ((fd["emp_lt"], fd["sim_lt"], "lost time per episode (s)"), (fd["emp_gr"], fd["sim_gr"], "loss-free run between episodes (s)"))):
        grid = np.geomspace(0.05, max(200, np.max(e) * 1.2 if len(e) else 200), 200)
        lo, hi = ecdf_band(s, grid)
        a.fill_between(grid, lo, hi, step="post", color=BLUE, alpha=0.2, lw=0, label="TimeGE 95 % band")
        es = np.sort(e)
        a.step(np.r_[grid[0], es], np.r_[0, np.arange(1, len(es) + 1) / len(es)], where="post", color=ORANGE, lw=2, label=f"measured (n={len(es)})")
        a.set_xscale("log"); a.set_xlabel(lab, fontsize=8); a.set_ylabel("ECDF", fontsize=8); a.grid(alpha=0.25, lw=0.5)
    ax[0].legend(fontsize=7, frameon=False, loc="lower right")
    lags = np.arange(1, 11)
    ax[2].fill_between(lags, np.nanquantile(fd["acf_sim"], 0.025, 0), np.nanquantile(fd["acf_sim"], 0.975, 0), color=BLUE, alpha=0.2, lw=0, label="TimeGE 95 % band")
    ax[2].plot(lags, fd["acf_emp"], "o-", color=ORANGE, ms=4, lw=2, label="measured")
    ax[2].set_xlabel("lag (intervals of ~1 s)", fontsize=8); ax[2].set_ylabel("ACF of per-interval loss fraction", fontsize=8); ax[2].grid(alpha=0.25, lw=0.5)
    ax[2].legend(fontsize=7, frameon=False)
    # distance: share of episodes at >= d
    allep = pd.read_csv(L.TABLES / "t_channel_episodes.csv")
    allep = allep[allep.scope == SCOPE]
    dgrid = np.linspace(0, 800, 161)
    emp_share = [(allep.dist_2d_m >= d).mean() for d in dgrid]
    time_share = []
    for d in dgrid:
        num = sum(ops[s]["op"].dt[ops[s]["op"].obs & (ops[s]["df"].dist_home_2d_m.values >= d)].sum() for s in L.FLIGHTS)
        den = sum(ops[s]["op"].dt[ops[s]["op"].obs].sum() for s in L.FLIGHTS)
        time_share.append(num / den)
    ax[3].plot(dgrid, time_share, color=BLUE, lw=2, label="stationary GE (share of observed time)")
    ax[3].step(dgrid, emp_share, where="post", color=ORANGE, lw=2, label="measured episodes")
    ax[3].set_xlabel("horizontal distance to Home d (m)", fontsize=8); ax[3].set_ylabel("share at distance >= d", fontsize=8)
    ax[3].grid(alpha=0.25, lw=0.5); ax[3].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(f"Validation of the calibrated GE (p={rows[0]['p_loss']:.3f}, T_B={rows[0]['T_B_s']:.2f} s, R={R} TimeGE replicates, 1-s observation operator)", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(L.FIGS / f"fig_channel_validation.{ext}", dpi=200)

    # ---------------- figure: paper conditions vs calibrated ----------------
    fig, a = plt.subplots(figsize=(5.6, 4.2))
    for p in PAPER_P:
        for lb in PAPER_LB:
            a.plot(lb * L.T_SLOT_AUTHORS, p, "s", color=GREY, ms=7, mfc="none", mew=1.5)
    a.plot([], [], "s", color=GREY, mfc="none", mew=1.5, label="paper conditions (p, T_B = L_B x 0.2057 s)")
    marks = dict(m20_1rr="o", m20_1r="^", m20_1="D", m1_lidar_rgb="v")
    for s in L.FLIGHTS:
        sm = cal[s]["smm"]
        a.plot(sm["T_B_s"], sm["p_loss"], marks[s], color=AQUA, ms=6, label=f"{L.FLIGHTS[s]} (SMM)" + (" - T_B not identified" if s == "m1_lidar_rgb" else ""))
    sm = cal["pooled"]["smm"]
    xerr = np.array([[sm["T_B_s"] - sm["T_B_ci95"][0]], [sm["T_B_ci95"][1] - sm["T_B_s"]]]) if sm["T_B_ci95"] else None
    yerr = np.array([[sm["p_loss"] - sm["p_ci95"][0]], [sm["p_ci95"][1] - sm["p_loss"]]])
    a.errorbar(sm["T_B_s"], sm["p_loss"], xerr=xerr, yerr=yerr, fmt="*", color=ORANGE, ms=13, capsize=3, lw=1.5, label="pooled airborne (SMM, 95 % block-bootstrap CI)")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("mean Bad-state duration T_B (s)"); a.set_ylabel("stationary loss probability p")
    a.grid(alpha=0.25, lw=0.5, which="both")
    a.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(L.FIGS / f"fig_channel_conditions.{ext}", dpi=200)


if __name__ == "__main__":
    main()
