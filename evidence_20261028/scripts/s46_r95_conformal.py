# -*- coding: utf-8 -*-
"""S46 (agent G) - F-12 / F-23: out-of-sample R95(d) envelope and coverage (leave-one-flight-out).

Data: rows of G/geo_obs.csv with config C2_heldout, geom A4_full, horizon/range gate passed,
no geofence, unique-frame primary observation, identity by reprojection (tau = 3 deg; also 8 deg).
Errors are to the reprojection-associated support (never the nearest GT).

Envelopes (all evaluated leave-one-flight-out: calibrate on the other flights, test on the held-out one):
  E0 published  : min(42, 15 + 0.13 d)  (fixed; fitted by the authors on the same flights, so not independent)
  E1 scaled CP  : q * (15 + 0.13 d), q = split-conformal quantile ceil((n+1)0.95)/n of e/(15+0.13d)
  E2 Mondrian CP: range-conditional conformal quantile of e per range bin [18,60) [60,120) [120,215] m;
                  bins with < 19 calibration points fall back to E1 (declared).
Coverage: k/n per held-out flight and pooled, Wilson 95% CI and a pass-cluster bootstrap CI
(clusters = flight x support pass; seed 20261028). Final envelopes for deployment are refitted on
all data; their honest coverage is the LOFO one. Halo: r_halo,max = kappa_vis * max_d R95(d), kappa = 0.10.

Output: tables/t_geo_r95_oos.csv/.tex, G/r95_envelopes.json,
        figures/fig_geo_error_vs_range.pdf/.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s40_geo_core import FIGS, G, SEED, TABLES, cluster_boot_ci, wilson  # noqa: E402

BINS = [18.0, 60.0, 120.0, 215.0001]
ALPHA = 0.05
KAPPA = 0.10


def cp_quantile(s):
    s = np.sort(np.asarray(s, float)); n = len(s)
    if n == 0:
        return np.nan
    k = int(math.ceil((n + 1) * (1 - ALPHA)))
    return float(s[k - 1]) if k <= n else float(np.inf)  # n < 19: no finite 95% conformal bound


def base(d):
    return 15.0 + 0.13 * np.asarray(d, float)


def e0(d):
    return np.minimum(42.0, base(d))


def fit_e1(cal):
    return {"q": cp_quantile(cal.err / base(cal.d))}


def env_e1(par, d):
    return par["q"] * base(d)


def fit_e2(cal):
    par = {"bins": BINS, "q": [], "fallback": fit_e1(cal)["q"], "n": []}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        c = cal[(cal.d >= lo) & (cal.d < hi)]
        par["n"].append(int(len(c)))
        par["q"].append(cp_quantile(c.err) if len(c) >= 19 else None)
    return par


def env_e2(par, d):
    d = np.asarray(d, float); out = np.empty_like(d)
    for i, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
        m = (d >= lo) & (d < hi)
        out[m] = par["q"][i] if par["q"][i] is not None else par["fallback"] * base(d[m])
    return out


def load(frameset, tau_col="id_C2", err_col="err_id"):
    d = pd.read_csv(G / "geo_obs.csv", low_memory=False)
    x = d[(d.frameset == frameset) & (d.config == "C2_heldout") & (d.geom == "A4_full") & d.hr_gate & d.is_primary_frame].copy()
    x = x[x[tau_col].notna() & (x[tau_col] != "")]
    return pd.DataFrame({"flight": x.flight_id, "corridor": x.corridor, "err": pd.to_numeric(x[err_col]), "d": x.d_h,
                         "pass": x.flight_id + ":" + x[tau_col].astype(str), "detector": x.detector}).reset_index(drop=True)


def lofo(df, label):
    rows = []
    tests = []
    for f in sorted(df.flight.unique()):
        cal, te = df[df.flight != f], df[df.flight == f]
        if len(cal) < 19 or len(te) == 0:
            rows.append({"set": label, "heldout_flight": f, "n_test": len(te), "n_cal": len(cal), "note": "calibration < 19 points: skipped"})
            continue
        p1, p2 = fit_e1(cal), fit_e2(cal)
        cov = {"E0": te.err <= e0(te.d), "E1": te.err <= env_e1(p1, te.d), "E2": te.err <= env_e2(p2, te.d)}
        r = {"set": label, "heldout_flight": f, "n_test": len(te), "n_cal": len(cal), "q_E1": round(p1["q"], 3),
             "q_E2_bins": json.dumps([None if q is None else round(q, 2) for q in p2["q"]]), "n_E2_bins": json.dumps(p2["n"])}
        for k, v in cov.items():
            r[f"cov_{k}"] = round(float(v.mean()), 4); r[f"k_{k}"] = int(v.sum())
        rows.append(r)
        tests.append(te.assign(E0=cov["E0"].values, E1=cov["E1"].values, E2=cov["E2"].values))
    if tests:
        T = pd.concat(tests)
        r = {"set": label, "heldout_flight": "POOLED (LOFO)", "n_test": len(T), "n_eff_passes": int(T["pass"].nunique())}
        for k in ("E0", "E1", "E2"):
            v = T[k].astype(float).values
            lo, hi = wilson(int(v.sum()), len(v))
            blo, bhi = cluster_boot_ci(v, T["pass"].values, stat=np.mean, seed=SEED)
            r.update({f"cov_{k}": round(v.mean(), 4), f"k_{k}": int(v.sum()), f"wilson95_{k}": f"[{lo:.3f}, {hi:.3f}]",
                      f"passboot95_{k}": f"[{blo:.3f}, {bhi:.3f}]"})
        rows.append(r)
    return rows, (pd.concat(tests) if tests else None)


def main():
    out_rows, final = [], {}
    figdata = {}
    for fs in ("dense5hz", "authors619"):
        for tau_col, err_col, tag in (("id_C2", "err_id", "tau3"), ("id_C2_tau8", "err_id_tau8", "tau8")):
            df = load(fs, tau_col, err_col)
            label = f"{fs}/{tag}"
            rows, T = lofo(df, label)
            # in-sample coverage of the published envelope on the same data (for contrast)
            ins = df.err <= e0(df.d)
            rows.append({"set": label, "heldout_flight": "IN-SAMPLE, published E0 on all", "n_test": len(df), "cov_E0": round(float(ins.mean()), 4), "k_E0": int(ins.sum())})
            out_rows += rows
            p1, p2 = fit_e1(df), fit_e2(df)
            dmax = 215.0
            final[label] = {"n": int(len(df)), "n_eff_passes": int(df["pass"].nunique()), "flights": sorted(df.flight.unique()),
                            "E1_q": p1["q"], "E1_R95_at_215": float(env_e1(p1, dmax)), "E2": p2,
                            "E2_R95_max": float(np.nanmax(env_e2(p2, np.linspace(18, 215, 400)))),
                            "E0_cap": 42.0, "paper_45m_is_10_x_r_halo_max": "45 = 10 x 4.5 m (kappa_vis=0.1 -> r_halo,max=4.5 m)"}
            final[label]["r_halo_max_new_E1"] = KAPPA * final[label]["E1_R95_at_215"]
            final[label]["r_halo_max_new_E2"] = KAPPA * final[label]["E2_R95_max"]
            figdata[label] = (df, p1, p2, T)
    res = pd.DataFrame(out_rows)
    TABLES.mkdir(exist_ok=True)
    res.to_csv(TABLES / "t_geo_r95_oos.csv", index=False)
    (G / "r95_envelopes.json").write_text(json.dumps(final, indent=2, default=float), encoding="utf-8")
    # LaTeX (pooled rows only)
    pr = res[res.heldout_flight.astype(str).str.startswith("POOLED")]
    tex = [r"% generated by evidence_20261028/scripts/s46_r95_conformal.py", r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
           r"Frame set / assoc. & Envelope & $n$ (passes) & covered & coverage & 95\% CI (pass bootstrap) \\", r"\midrule"]
    names = {"E0": r"published $\min(42,15+0.13d)$", "E1": r"scaled split-conformal", "E2": r"range-conditional (Mondrian)"}
    for _, r in pr.iterrows():
        for k in ("E0", "E1", "E2"):
            tex.append(f"{r['set'].replace('_', chr(92) + '_')} & {names[k]} & {int(r['n_test'])} ({int(r['n_eff_passes'])}) & {int(r['k_' + k])} & "
                       f"{100 * r['cov_' + k]:.1f}\\% & {r['passboot95_' + k].replace('[', '$[').replace(']', ']$')} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "t_geo_r95_oos.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(res.to_string())
    print(json.dumps({k: {kk: v[kk] for kk in ("n", "n_eff_passes", "E1_q", "E1_R95_at_215", "E2_R95_max", "r_halo_max_new_E1", "r_halo_max_new_E2")} for k, v in final.items()}, indent=1, default=float))
    figure(figdata["dense5hz/tau3"], res[res.set == "dense5hz/tau3"])


def figure(fd, cov):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df, p1, p2, T = fd
    BLUE, ORANGE = "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                         "axes.labelcolor": "#222222", "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for corr, col, mk in (("A", BLUE, "o"), ("B", ORANGE, "s")):
        s = df[df.corridor == corr]
        a.scatter(s.d, s.err, s=10, c=col, marker=mk, edgecolors="white", linewidths=0.4,
                  label=f"Corridor {corr} (n={len(s)}, {s['pass'].nunique()} passes)", zorder=3)
    dd = np.linspace(18, 215, 400)
    a.plot(dd, e0(dd), color="#555555", lw=1.4, ls="--", label=r"published $R_{95}=\min(42,15+0.13d)$", zorder=2)
    a.plot(dd, env_e1(p1, dd), color="#222222", lw=1.6, ls="-", label=f"scaled conformal (q={p1['q']:.2f}, all data)", zorder=2)
    a.plot(dd, env_e2(p2, dd), color="#222222", lw=1.2, ls=":", label="range-conditional conformal (all data)", zorder=2)
    a.set_xlabel("horizontal range $d$ to the geolocated base (m)")
    a.set_ylabel("2D error to reprojection-associated support (m)")
    a.set_xlim(15, 220); a.set_ylim(0, 115)
    a.grid(axis="y", color="#e5e5e5", lw=0.6)
    a.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, fontsize=6.2, loc="upper left", ncol=2)
    a.set_title("(a) Error vs range, dense 5 Hz stream, held-out mount", fontsize=8, loc="left")
    # (b) LOFO coverage per held-out flight with Wilson CI
    rows = cov[cov.heldout_flight.astype(str).str.match(r"^(M_|POOLED)") & cov.n_test.gt(0) & cov.get("cov_E1").notna()]
    labels = [str(r.heldout_flight).replace("POOLED (LOFO)", "pooled").replace("M_1_LiDAR+RGB", "M_1") + f"\n(n={int(r.n_test)})" for r in rows.itertuples()]
    x = np.arange(len(rows))
    for j, (k, mk, col) in enumerate((("E0", "D", "#888888"), ("E1", "o", "#222222"), ("E2", "^", "#555555"))):
        vals = rows[f"cov_{k}"].values; ks = rows[f"k_{k}"].values; ns = rows["n_test"].values
        ci = np.array([wilson(int(kk), int(nn)) for kk, nn in zip(ks, ns)])
        b.errorbar(x + (j - 1) * 0.2, 100 * vals, yerr=[100 * (vals - ci[:, 0]), 100 * (ci[:, 1] - vals)], fmt=mk, ms=4,
                   color=col, mfc=col if k != "E0" else "white", capsize=2, lw=0.9, label={"E0": "published", "E1": "scaled conformal", "E2": "range-cond. conformal"}[k])
    b.axhline(95, color="#bbbbbb", lw=0.8, ls="--")
    b.set_xticks(x); b.set_xticklabels(labels, fontsize=6.5)
    b.set_ylabel("out-of-sample coverage (%)"); b.set_ylim(0, 105)
    b.set_title("(b) Held-out-flight coverage (95% CI)", fontsize=8, loc="left")
    b.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "fig_geo_error_vs_range.pdf"); fig.savefig(FIGS / "fig_geo_error_vs_range.png", dpi=300)


if __name__ == "__main__":
    main()
