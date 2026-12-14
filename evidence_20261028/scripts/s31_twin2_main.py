# -*- coding: utf-8 -*-
"""S31 - Main conditions, GT-referenced metrics, Epistemic-PD, Pareto front and output analysis
(F-02 / M08, F-14; author priorities 1 and 6).

Configuration (fixed before running): feed 'dense' (real detectors on every 5 Hz tick, S1/S2),
channel T (physical-time GE shared by pose, datagrams and the R=2 copy; s2/common.TimeGE), 50 CRN
rollouts per condition with S2's seeds (77001 + 1000 p * 100 + round(1000 T_B)), so every number that
also exists in S2 is reproduced exactly (checked at run time).

Conditions: C0 lossless; C1 p=0.15, T_B=1.03 s (L_B=5 slots); C2 p=0.15, T_B=3.09 s; C3 p=0.30,
T_B=3.09 s; plus 'Ccal' if tables/t_channel_calibration.json exists (agent C) or if --calib P TB is
given on the command line.

Usage: PY s31_twin2_main.py [--calib P_LOSS T_B_SECONDS]
Outputs (tables/ prefix t_twin2_, figures/ prefix fig_twin2_, intermediates in local_data/.../T/).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402

KEY = ["live_F_post", "live_F_all", "warn_F_post", "FF", "UNW_all", "UNW_loss", "NUIS_F", "JUST_F", "OOFA", "DEL",
       "AOII", "ep_warned_pct", "TTW_mean_s", "ep_loss_warned_pct", "TTW_loss_mean_s"]


def by_construction(pol, metric, cond_p, cfg):
    """Which (policy, metric) values hold by design rather than being a measured outcome."""
    lossless = cond_p <= 0
    same_margin = cfg.get("margin", 4.0) == 4.0 and cfg.get("sync", "synced") == "synced"
    if metric == "FF":
        return "by construction (0 for every policy with tau_s<=tau_ref; Hold-last shows every stale tick as LIVE)"
    if metric in ("live_F_post", "live_F_all"):
        return "policy-independent (depends on detector and link only)" if pol != "EpiR2" else ""
    if pol == "HoldLast" and metric in ("NUIS_F", "JUST_F", "OOFA", "DEL", "WARN_F", "warn_F_post", "ep_warned_pct", "ep_loss_warned_pct"):
        return "by construction (never warns, never deletes)"
    if pol in ("EpiR1", "EpiR2", "EpiPD") and metric == "DEL":
        return "by construction (600 s retention > any gap)"
    if pol in ("EpiR1", "EpiR2") and lossless and same_margin and metric in ("UNW_all", "UNW_loss", "OOFA", "TTW_mean_s"):
        return "by construction (lossless: ground frustum == reference frustum)"
    if pol in ("EpiPD",) and lossless and same_margin and metric == "OOFA":
        return "by construction (lossless: ground frustum == reference frustum)"
    if lossless and metric in ("UNW_loss", "JUST_F", "ep_loss_warned_pct", "TTW_loss_mean_s"):
        return "trivial (no loss)"
    return ""


def pareto_flags(vals, objs):
    """vals: {pol: {obj: mean}} -> {pol: bool non-dominated} (minimise all objectives)."""
    out = {}
    for p, v in vals.items():
        dom = False
        for q, w in vals.items():
            if q == p:
                continue
            if all(w[o] <= v[o] + 1e-9 for o in objs) and any(w[o] < v[o] - 1e-9 for o in objs):
                dom = True; break
        out[p] = not dom
    return out


def load_calibration(args, log):
    if args.calib:
        return {"label": "Ccal (CLI)", "p": float(args.calib[0]), "TB": float(args.calib[1]), "source": "command line"}
    f = C.TABLES / "t_channel_calibration.json"
    if not f.exists():
        log("no tables/t_channel_calibration.json: calibrated condition skipped (use --calib P TB)")
        return None
    js = json.loads(f.read_text(encoding="utf-8"))

    def find(d, names):
        if isinstance(d, dict):
            for k, v in d.items():
                if k in names and isinstance(v, (int, float)):
                    return float(v)
            for v in d.values():
                r = find(v, names)
                if r is not None:
                    return r
        return None
    def find_block(d):
        if isinstance(d, dict):
            for k in ("proposed_condition", "proposed"):
                if k in d and isinstance(d[k], dict):
                    return d[k]
            for v in d.values():
                b = find_block(v)
                if b is not None:
                    return b
        return None
    blk = find_block(js)
    if blk is None:
        log(f"t_channel_calibration.json found but no 'proposed_condition' block: keys={list(js)}")
        return None
    p = find(blk, ("p_loss", "p")); TB = find(blk, ("T_B_s", "T_B", "TB_s"))
    if p is None or TB is None:
        log(f"t_channel_calibration.json found but (p, T_B) not recognised: keys={list(js)}")
        return None
    out = {"label": "Ccal", "p": p, "TB": TB, "name": blk.get("name"), "p_ci95": blk.get("p_ci95"), "T_B_ci95": blk.get("T_B_ci95"),
           "source": f"tables/t_channel_calibration.json sha256={C.sha256(f)}"}
    try:   # measured stress condition: worst flight (M_20_1, trajectory window, SMM)
        sm = js["trajectory"]["m20_1"]["smm"]
        out["stress"] = {"label": "Cstress", "p": float(sm["p_loss"]), "TB": float(sm["T_B_s"]), "p_ci95": sm.get("p_ci95"),
                         "T_B_ci95": sm.get("T_B_ci95"), "name": "measured stress: M_20_1 trajectory window (SMM)"}
    except (KeyError, TypeError):
        log("no trajectory.m20_1.smm block in t_channel_calibration.json: stress condition skipped")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", nargs=2, metavar=("P_LOSS", "T_B_S"))
    args = ap.parse_args()
    C.TDIR.mkdir(parents=True, exist_ok=True)
    logf = (C.TDIR / "s31.log").open("w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); logf.write(s + "\n"); logf.flush()
    t_start = time.time()
    TL = C.build_timelines(log=log)
    pdp = C.pd_params(TL, "dense"); PDg = C.pd_global(TL, "dense")
    log("P_D logistic params (a, b per 100 m):", json.dumps(pdp), "global P_D (filters):", round(PDg, 4))
    conds = [("C0", 0.0, 1.0), ("C1", 0.15, C.TB_L5), ("C2", 0.15, C.TB_L15), ("C3", 0.30, C.TB_L15)]
    cal = load_calibration(args, log)
    trace_masks = {}
    if cal:
        conds.append((cal["label"], cal["p"], cal["TB"]))
        if "stress" in cal:
            conds.append((cal["stress"]["label"], cal["stress"]["p"], cal["stress"]["TB"]))
    if (C.SCRIPTS / "s64_channel_traces.py").exists():
        for mode, lab in (("aligned", "Ctrace"), ("shifted", "Ctrace_shift")):
            mk, _, pe = C.channel_trace(TL, C.N_MC, mode, keep_bursts=True)
            trace_masks[lab] = mk
            conds.append((lab, pe, float("nan")))
            log(f"{lab}: trace-driven C2-uplink replay ({mode}), effective datagram loss share {pe:.4f}")
    cfg = dict(C.BASE_CFG)
    cache = {}
    results = {}
    for lab, p, TB in conds:
        m, sim, sim0 = C.run_condition(TL, p, TB, cfg, pdp, PDg, n_mc=(1 if p <= 0 else C.N_MC), cf_cache=cache,
                                       masks=trace_masks.get(lab))
        results[lab] = (p, TB, m)
        log(f"{lab} p={p} T_B={TB:.4f}s done ({time.time() - t_start:.0f} s)")
    # --- consistency with S2 (same CRN): pooled in-FoV live share and warn share of EpiR1
    s2rows = list(csv.DictReader((C.TABLES / "t_twin_all_results.csv").open(encoding="utf-8")))
    checks = []
    for lab, p, TB in conds[:4]:
        for pol in ("EpiR1", "EpiR2", "HoldLast", "Bernoulli"):
            r = [x for x in s2rows if x["channel"] == "T" and abs(float(x["p_loss"]) - p) < 1e-9 and x["feed"] == "dense"
                 and x["policy"] == pol and (p == 0 or abs(float(x["burst"]) - round(TB, 4)) < 1e-3)]
            if r:
                mine = results[lab][2][pol]["_pooled"]
                checks.append({"condition": lab, "policy": pol, "s2_live_in_fov": float(r[0]["live_in_fov"]),
                               "s31_live_pooled": round(mine["live_F_post"], 2), "s2_warn_in_fov": float(r[0]["warn_in_fov"]),
                               "s31_warn_pooled": round(mine["warn_F_post"], 2)})
    for c in checks:
        ok = abs(c["s2_live_in_fov"] - c["s31_live_pooled"]) < 0.011 and abs(c["s2_warn_in_fov"] - c["s31_warn_pooled"]) < 0.011
        c["match"] = ok
        log("S2 check", c)
    # --- long table
    long_rows = []
    per_roll = []
    for lab, (p, TB, m) in results.items():
        for pol in C.policy_names():
            for k in C.METRICS:
                x = np.asarray(m[pol][k], float)
                ci = C.ci_mean(x)
                pr = np.nanpercentile(x, [2.5, 97.5]) if np.isfinite(x).any() else [np.nan, np.nan]
                long_rows.append({"condition": lab, "p_loss": p, "T_B_s": round(TB, 4), "policy": pol, "metric": k,
                                  "mean": round(ci["mean"], 4), "ci95_lo": round(ci["lo"], 4), "ci95_hi": round(ci["hi"], 4),
                                  "sd": round(ci["sd"], 4), "n_rollouts": ci["n"],
                                  "rel_halfwidth": round(ci["hw"] / abs(ci["mean"]), 4) if ci["mean"] not in (0, np.nan) and abs(ci["mean"]) > 1e-12 else "",
                                  "p2.5": round(float(pr[0]), 4), "p97.5": round(float(pr[1]), 4),
                                  "by_construction": by_construction(pol, k, p, cfg)})
                for r_, v in enumerate(x):
                    per_roll.append((lab, pol, k, r_, v))
    with (C.TABLES / "t_twin2_metrics_long.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0])); w.writeheader(); w.writerows(long_rows)
    with (C.TDIR / "twin2_per_rollout.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["condition", "policy", "metric", "rollout", "value"]); w.writerows(per_roll)
    dens = {lab: m["EpiR1"]["_den"] for lab, (p, TB, m) in results.items()}
    # --- Pareto
    pareto_rows = []
    pols10 = C.POLICIES
    for lab, (p, TB, m) in results.items():
        means = {pol: {k: float(np.nanmean(m[pol][k])) for k in C.METRICS} for pol in pols10}
        fl_a = pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL"])
        fl_b = pareto_flags(means, ["UNW_loss", "NUIS_F", "OOFA", "DEL"])
        for pol in pols10:
            row = {"condition": lab, "p_loss": p, "T_B_s": round(TB, 4), "policy": pol, "label": C.POL_LABEL[pol]}
            for k in KEY:
                row[k] = C.fmt_ci(m[pol][k], 2)
                row[k + "_mean"] = round(means[pol][k], 3)
            row["pareto_UNWall_NUIS_OOFA_DEL"] = fl_a[pol]; row["pareto_UNWloss_NUIS_OOFA_DEL"] = fl_b[pol]
            pareto_rows.append(row)
    with (C.TABLES / "t_twin2_pareto.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pareto_rows[0])); w.writeheader(); w.writerows(pareto_rows)
    # compact LaTeX table (C0 and C1)
    L = [r"% generated by evidence_20261028/scripts/s31_twin2_main.py",
         r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
         r"Link & Policy & UNW & UNW$_\mathrm{loss}$ & NUIS & OOFA & DEL & AoII & Warned ep. & TTW (s) \\",
         r" & & (\% $U_F$) & (\% $U_F$) & (\% $U_F$) & (\% $U_O$) & (\% $U$) & (\% $U$) & (\%) & \\", r"\midrule"]
    tex_conds = [("C0", "lossless"), ("C1", r"$p{=}0.15$, $T_B{=}1.03$ s")]
    if "Ccal" in results:
        tex_conds.append(("Ccal", rf"GE calibrated, $p{{=}}{results['Ccal'][0]:.3f}$, $T_B{{=}}{results['Ccal'][1]:.2f}$ s"))
    if "Cstress" in results:
        tex_conds.append(("Cstress", rf"measured stress (M\_20\_1), $p{{=}}{results['Cstress'][0]:.3f}$, $T_B{{=}}{results['Cstress'][1]:.2f}$ s"))
    if "Ctrace" in results:
        tex_conds.append(("Ctrace", "trace replay (C2 uplink, 1 s)"))
    for lab, nm in tex_conds:
        for r in [x for x in pareto_rows if x["condition"] == lab]:
            star = r"$^\star$" if r["pareto_UNWall_NUIS_OOFA_DEL"] else ""
            cells = [r[k] for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "ep_warned_pct", "TTW_mean_s")]
            L.append(f"{nm} & {r['label']}{star} & " + " & ".join(cells) + r" \\")
            nm = ""
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (C.TABLES / "t_twin2_pareto.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    # --- Epistemic-PD alpha sweep and in-sample vs LOFO P_D
    alpha_rows = []
    for lab in ("C0", "C1"):
        p, TB, m = results[lab]
        for pol in ["EpiR1"] + [f"EpiPD_a{a:g}" for a in C.EPIPD_ALPHAS]:
            alpha_rows.append({"condition": lab, "policy": pol, **{k: C.fmt_ci(m[pol][k], 2) for k in KEY}})
    for lab, p, TB in (("C0", 0.0, 1.0), ("C1", 0.15, C.TB_L5)):
        m_is, _, _ = C.run_condition(TL, p, TB, {**cfg, "pd_mode": "insample"}, pdp, PDg, n_mc=(1 if p <= 0 else C.N_MC))
        alpha_rows.append({"condition": lab, "policy": "EpiPD (alpha=0.05, IN-SAMPLE P_D, reference only)",
                           **{k: C.fmt_ci(m_is["EpiPD"][k], 2) for k in KEY}})
    with (C.TABLES / "t_twin2_epipd_alpha.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(alpha_rows[0])); w.writeheader(); w.writerows(alpha_rows)
    # --- P_D LOFO table with held-out predictive check
    pd_rows = []
    S = {tl["fid"]: C.pd_samples(tl, "dense") for tl in TL}
    for fold in ["_all"] + C.FLIGHT_ORDER:
        par = pdp[fold]
        row = {"fit": "in-sample (all flights)" if fold == "_all" else f"LOFO, held-out {fold}", "a": round(par[0], 4),
               "b_per_100m": round(par[1], 4),
               "n_train": int(sum(len(S[f][0]) for f in S if f != fold)), "hits_train": int(sum(S[f][1].sum() for f in S if f != fold))}
        for d in (25, 50, 100, 150, 200):
            row[f"P_D({d} m)"] = round(float(C.pd_curve(par, d)), 3)
        if fold != "_all":
            d, y = S[fold]
            row["n_heldout"] = len(d); row["hits_heldout"] = int(y.sum())
            if len(d):
                pr = C.pd_curve(par, d)
                p0 = np.clip(sum(S[f][1].sum() for f in S if f != fold) / max(1, sum(len(S[f][0]) for f in S if f != fold)), 0.02, 0.98)
                row["heldout_logloss_logistic"] = round(float(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr))), 4)
                row["heldout_logloss_constant"] = round(float(-np.mean(y * np.log(p0) + (1 - y) * np.log(1 - p0))), 4)
                row["heldout_empirical_P_D"] = round(float(y.mean()), 3)
        pd_rows.append(row)
    keys = []
    for r in pd_rows:
        keys += [k for k in r if k not in keys]
    with (C.TABLES / "t_twin2_pd_lofo.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(pd_rows)
    # --- Output analysis: relative half-width, replications needed; CRN variance reduction
    oa_rows = []
    for lab in [c[0] for c in conds if c[1] > 0]:
        p, TB, m = results[lab]
        for pol in ("EpiR1", "EpiR2", "EpiPD", "Bernoulli", "Persistence", "AoI5", "AoI30", "HoldLast"):
            for k in ("live_F_post", "UNW_all", "UNW_loss", "NUIS_F", "JUST_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct"):
                ci = C.ci_mean(m[pol][k])
                if not np.isfinite(ci["mean"]) or abs(ci["mean"]) < 1e-9:
                    continue
                rel = ci["hw"] / abs(ci["mean"])
                oa_rows.append({"condition": lab, "policy": pol, "metric": k, "mean": round(ci["mean"], 3),
                                "ci95_halfwidth": round(ci["hw"], 3), "rel_halfwidth": round(rel, 4),
                                "n_needed_rel5pct": int(math.ceil(ci["n"] * (rel / 0.05) ** 2)),
                                "n_needed_rel10pct": int(math.ceil(ci["n"] * (rel / 0.10) ** 2)), "n": ci["n"]})
    with (C.TABLES / "t_twin2_output_analysis.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(oa_rows[0])); w.writeheader(); w.writerows(oa_rows)
    crn_rows = []
    pairs = [("EpiR1", "EpiPD"), ("EpiR1", "EpiR2"), ("EpiR1", "Bernoulli"), ("EpiR1", "Persistence"), ("EpiR1", "AoI30"),
             ("Bernoulli", "Persistence"), ("EpiR1", "HoldLast")]
    from scipy import stats as st
    for lab in [c[0] for c in conds if c[1] > 0]:
        p, TB, m = results[lab]
        for a, b in pairs:
            for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "live_F_post"):
                xa = np.asarray(m[a][k], float); xb = np.asarray(m[b][k], float)
                d = xa - xb; n = len(d)
                hw_p = st.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
                se_u = math.sqrt(xa.var(ddof=1) / n + xb.var(ddof=1) / n)
                if se_u == 0 and d.std() == 0:
                    continue
                df_u = (se_u ** 4) / ((xa.var(ddof=1) / n) ** 2 / (n - 1) + (xb.var(ddof=1) / n) ** 2 / (n - 1)) if se_u > 0 else n - 1
                hw_u = st.t.ppf(0.975, df_u) * se_u
                crn_rows.append({"condition": lab, "policy_a": a, "policy_b": b, "metric": k, "mean_diff": round(float(d.mean()), 4),
                                 "paired_ci95": f"[{d.mean() - hw_p:.4f}, {d.mean() + hw_p:.4f}]",
                                 "unpaired_welch_ci95": f"[{d.mean() - hw_u:.4f}, {d.mean() + hw_u:.4f}]",
                                 "halfwidth_paired": round(float(hw_p), 4), "halfwidth_unpaired": round(float(hw_u), 4),
                                 "variance_ratio_unpaired_over_paired": round(float(se_u ** 2 * n / max(1e-18, d.var(ddof=1))), 2)
                                 if d.var(ddof=1) > 0 else "inf (zero paired variance)",
                                 "corr_ab": round(float(np.corrcoef(xa, xb)[0, 1]), 3) if xa.std() > 0 and xb.std() > 0 else ""})
    with (C.TABLES / "t_twin2_crn_variance.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(crn_rows[0])); w.writeheader(); w.writerows(crn_rows)
    # --- figure
    fig_pareto(results)
    meta = {"script": "s31_twin2_main.py", "conditions": [{"label": c[0], "p_loss": c[1], "T_B_s": c[2],
                                                          "seed": (C.TRACE_SEEDS["aligned" if c[0] == "Ctrace" else "shifted"] if c[0].startswith("Ctrace")
                                                                   else (C.channel_seed(c[1], c[2]) if c[1] > 0 else None))} for c in conds],
            "calibrated": cal, "cfg": cfg, "P_D_params": pdp, "P_D_global_filters": PDg, "denominators": dens,
            "s2_consistency": checks, "versions": C.env_versions(), "inputs_sha256": C.input_hashes(),
            "runtime_s": round(time.time() - t_start, 1), "metric_doc": C.METRIC_DOC}
    (C.TABLES / "t_twin2_meta_main.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log(json.dumps({k: meta[k] for k in ("denominators", "runtime_s")}, default=str))
    logf.close()


FAM = {"HoldLast": ("#52514e", "s"), "AoI2": ("#eb6834", "v"), "AoI5": ("#eb6834", "<"), "AoI10": ("#eb6834", ">"),
       "AoI30": ("#eb6834", "^"), "EpiR1": ("#2a78d6", "o"), "EpiR2": ("#2a78d6", "D"), "Bernoulli": ("#1baf7a", "P"),
       "Persistence": ("#1baf7a", "X"), "EpiPD": ("#6250d6", "h")}
SHORT = {"HoldLast": "Hold-last", "AoI2": "AoI 2 s", "AoI5": "AoI 5 s", "AoI10": "AoI 10 s", "AoI30": "AoI 30 s",
         "EpiR1": "Contract R=1", "EpiR2": "Contract R=2", "Bernoulli": "Bernoulli", "Persistence": "Persistence", "EpiPD": "Epistemic-PD"}


def fig_pareto(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5})
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0))
    panels = [("NUIS_F", "warnings in FoV a perfect link\nwould also raise (% of in-FoV)"),
              ("DEL", "deleted real supports\n(% of support-ticks within 215 m)"),
              ("OOFA", "alarms on out-of-FoV supports\n(% of out-of-FoV support-ticks)")]
    for ax, (ym, ylab) in zip(axs, panels):
        for lab, filled in (("C0", False), ("C1", True)):
            p, TB, m = results[lab]
            means = {pol: {k: float(np.nanmean(m[pol][k])) for k in C.METRICS} for pol in C.POLICIES}
            fl = pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL"])
            for pol in C.POLICIES:
                col, mk = FAM[pol]
                cx = C.ci_mean(m[pol]["UNW_all"]); cy = C.ci_mean(m[pol][ym])
                ax.errorbar(cx["mean"], cy["mean"], xerr=cx["hw"], yerr=cy["hw"], fmt="none", ecolor=col, elinewidth=0.6, capsize=1.5)
                ax.scatter(cx["mean"], cy["mean"], s=28, marker=mk, facecolors=(col if filled else "white"),
                           edgecolors=col, linewidths=0.9, zorder=3)
                if not fl[pol]:
                    ax.scatter(cx["mean"], cy["mean"], s=8, marker="x", color="#0b0b0b", linewidths=0.6, zorder=4)
            if lab == "C1" and ym == "NUIS_F":
                xs = [float(np.nanmean(m["EpiR1"]["UNW_all"]))] + [float(np.nanmean(m[f"EpiPD_a{a:g}"]["UNW_all"])) for a in C.EPIPD_ALPHAS]
                ys = [float(np.nanmean(m["EpiR1"]["NUIS_F"]))] + [float(np.nanmean(m[f"EpiPD_a{a:g}"]["NUIS_F"])) for a in C.EPIPD_ALPHAS]
                ax.plot(xs, ys, color="#6250d6", lw=0.8, ls="--", zorder=2)
                ax.annotate(r"$\alpha$: 0.2$\rightarrow$0.001", (xs[-1], ys[-1]), fontsize=5.8,
                            color="#52514e", xytext=(4, -5), textcoords="offset points")
        ax.set_xlabel("stale in-FoV support-ticks without warning\n(% of in-FoV; incl. false freshness)")
        ax.set_ylabel(ylab)
    # direct labels on panel (a), p = 0.15 points
    p, TB, m = results["C1"]
    offs = {"HoldLast": (-14, 8), "AoI2": (6, -3), "AoI5": (6, -2), "AoI10": (6, -2), "AoI30": (6, -10), "EpiR1": (5, 2),
            "EpiR2": (5, -9), "Bernoulli": (4, 4), "Persistence": (4, -9), "EpiPD": (9, 1)}
    for pol in C.POLICIES:
        x = float(np.nanmean(m[pol]["UNW_all"])); y = float(np.nanmean(m[pol]["NUIS_F"]))
        axs[0].annotate(SHORT[pol], (x, y), xytext=offs[pol], textcoords="offset points", fontsize=5.8, color="#0b0b0b")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker=FAM[p][1], mfc=FAM[p][0], mec=FAM[p][0], label=SHORT[p]) for p in C.POLICIES]
    h += [Line2D([], [], ls="", marker="o", mfc="white", mec="#52514e", label="lossless"),
          Line2D([], [], ls="", marker="o", mfc="#52514e", mec="#52514e", label=r"$p=0.15$, $T_B=1.03$ s"),
          Line2D([], [], ls="", marker="x", color="#0b0b0b", label="Pareto-dominated (4 objectives)")]
    fig.legend(handles=h, loc="lower center", ncol=7, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(C.FIGS / f"fig_twin2_pareto.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


if __name__ == "__main__":
    main()
