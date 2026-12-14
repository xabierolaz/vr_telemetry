# -*- coding: utf-8 -*-
"""S36 - Rebase of the central twin outputs to the trace-calibrated headline condition (agent T2).

Author decision (28-10-2026): headline link = Ccal, the Gilbert-Elliott channel calibrated by agent C on the
measured C2-uplink outages (pooled airborne SMM, tables/t_channel_calibration.json -> meta.proposed_condition:
p = 0.058 [0.029, 0.103], T_B = 2.39 s [1.12, 4.31]) and Ctrace_shift (replay of the measured outage timeline
of each flight with a uniform circular shift per rollout and flight, s64.TraceChannel, seed 64200).
Stress / sensitivity: C1 (p = 0.15, T_B = 1.03 s), C2, C3 and Cstress (M_20_1 trajectory window, p = 0.246,
T_B = 3.96 s). The traces are 1-s outage cuts of the GCS->UAV C2 uplink (Mission Planner -> TELEM1); applying
them to the twin's downlink (pose, datagrams and the R = 2 copy) is a declared ASSUMPTION.

Same simulator, metrics, seeds and policy set as s31 (s30 core; CRN seeds 77001 + 100*int(1000 p) +
round(1000 T_B); traces 64100 / 64200), so every Ccal / Ctrace_shift number equals the corresponding row of
tables/t_twin2_metrics_long.csv (checked at run time and logged).
Nothing written by s31 is overwritten: every output carries the suffix _cal.

Usage: PY s36_twin2_cal_main.py      (from evidence_20261028/scripts/)
Outputs: tables/t_twin2_metrics_long_cal.csv, t_twin2_pareto_cal.csv/.tex, t_twin2_pareto_cal_stress.tex,
  t_twin2_epipd_alpha_cal.csv, t_twin2_crn_variance_cal.csv, t_twin2_output_analysis_cal.csv,
  t_twin2_live_confirmation_cal.csv/.tex, t_twin2_cal_vs_c1.csv, t_twin2_meta_main_cal.json,
  figures/fig_twin2_pareto_cal.pdf/.png, local_data/.../T/twin2_cal_per_rollout.csv, T/s36.log
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s31_twin2_main as S31  # noqa: E402

KEY = S31.KEY + ["ep_loss_n"]
ROLE = {"Ccal": "headline (GE calibrated on measured outages)", "Ctrace_shift": "headline (trace replay, circular shift)",
        "C0": "lossless reference", "Ctrace": "trace replay, measured alignment (single alignment)",
        "C1": "stress (reference grid of the submitted paper)", "C2": "stress grid", "C3": "stress grid",
        "Cstress": "stress (measured worst flight M_20_1)"}
TEX_LABEL = {"Ccal": r"Ccal: GE calibrated, $p{=}%.3f$, $T_B{=}%.2f$\,s",
             "Ctrace_shift": r"Ctrace\_shift: measured outage trace, circular shift (loss share %.3f)",
             "C0": r"Lossless", "C1": r"C1: $p{=}0.15$, $T_B{=}1.03$\,s (stress)",
             "Cstress": r"Cstress: M\_20\_1, $p{=}%.3f$, $T_B{=}%.2f$\,s (stress)"}
EPIPD_COL = "#c03f8f"   # Epistemic-PD: re-stepped from #6250d6, which failed the CVD check against the contract blue


def pooled_warned(m, pol, B=2000, seed=36036):
    """Pooled share of loss-caused stale episodes warned before they end (warned / all, over rollouts) with a
    rollout-cluster bootstrap percentile 95 % CI (episodes within a rollout are not independent; the t-CI of the
    per-rollout percentages can leave [0, 100] when a rollout has only one or two loss episodes)."""
    n = np.asarray(m[pol]["ep_loss_n"], float); pct = np.nan_to_num(np.asarray(m[pol]["ep_loss_warned_pct"], float))
    w = n * pct / 100.0
    if n.sum() == 0:
        return dict(share=np.nan, lo=np.nan, hi=np.nan, n_ep=0, n_roll=int((n > 0).sum()))
    share = 100.0 * w.sum() / n.sum()
    if len(n) < 2:
        return dict(share=share, lo=share, hi=share, n_ep=int(n.sum()), n_roll=int((n > 0).sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), (B, len(n)))
    bs = 100.0 * w[idx].sum(1) / np.maximum(1e-12, n[idx].sum(1))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(share=share, lo=float(lo), hi=float(hi), n_ep=int(n.sum()), n_roll=int((n > 0).sum()))


def cell(m, pol, k, lab, p, cfg, nd=2):
    bc = S31.by_construction(pol, k, p, cfg)
    if bc.startswith("trivial"):
        return "--"
    if k == "ep_loss_warned_pct":
        pw = pooled_warned(m, pol)
        if not np.isfinite(pw["share"]):
            return "--"
        s = f"{pw['share']:.1f}" if pw["hi"] - pw["lo"] < 0.05 else f"{pw['share']:.1f} [{pw['lo']:.1f}, {pw['hi']:.1f}]"
        return s + (r"$^{\dagger}$" if bc.startswith("by construction") else "")
    x = np.asarray(m[pol][k], float)
    if not np.isfinite(x).any():
        return "--"
    s = C.fmt_ci(x, nd)
    if bc.startswith("by construction"):
        s += r"$^{\dagger}$"
    return s


def main():
    C.TDIR.mkdir(parents=True, exist_ok=True)
    logf = (C.TDIR / "s36.log").open("w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); logf.write(s + "\n"); logf.flush()
    t_start = time.time()
    TL = C.build_timelines(log=log)
    pdp = C.pd_params(TL, "dense"); PDg = C.pd_global(TL, "dense")
    cal = S31.load_calibration(SimpleNamespace(calib=None), log)
    if cal is None or "stress" not in cal:
        raise SystemExit("t_channel_calibration.json with proposed_condition and trajectory.m20_1.smm is required")
    log("Ccal:", cal["p"], cal["TB"], "CI", cal.get("p_ci95"), cal.get("T_B_ci95"), "| Cstress:", cal["stress"]["p"], cal["stress"]["TB"])
    conds = [("C0", 0.0, 1.0), ("Ccal", cal["p"], cal["TB"])]
    trace_masks = {}
    for mode, lab in (("aligned", "Ctrace"), ("shifted", "Ctrace_shift")):
        mk, _, pe = C.channel_trace(TL, C.N_MC, mode, keep_bursts=True)     # identical rng use to s31
        trace_masks[lab] = mk
        conds.append((lab, pe, float("nan")))
        log(f"{lab}: trace-driven C2-uplink replay ({mode}), effective datagram loss share {pe:.4f}")
    conds += [("C1", 0.15, C.TB_L5), ("Cstress", cal["stress"]["p"], cal["stress"]["TB"]),
              ("C2", 0.15, C.TB_L15), ("C3", 0.30, C.TB_L15)]
    cfg = dict(C.BASE_CFG)
    cache, results = {}, {}
    for lab, p, TB in conds:
        m, _, _ = C.run_condition(TL, p, TB, cfg, pdp, PDg, n_mc=(1 if p <= 0 else C.N_MC), cf_cache=cache,
                                  masks=trace_masks.get(lab))
        results[lab] = (p, TB, m)
        log(f"{lab} p={p:.4f} T_B={TB:.4f}s done ({time.time() - t_start:.0f} s)")

    # --- consistency with the s31 run (same seeds -> identical means)
    old = {}
    f_old = C.TABLES / "t_twin2_metrics_long.csv"
    if f_old.exists():
        for r in csv.DictReader(f_old.open(encoding="utf-8")):
            old[(r["condition"], r["policy"], r["metric"])] = float(r["mean"]) if r["mean"] not in ("", "nan") else float("nan")
    maxdiff = {}
    for lab, (p, TB, m) in results.items():
        d = []
        for pol in C.policy_names():
            for k in C.METRICS:
                o = old.get((lab, pol, k))
                if o is None or not np.isfinite(o):
                    continue
                d.append(abs(round(float(np.nanmean(np.asarray(m[pol][k], float))), 4) - o))
        maxdiff[lab] = max(d) if d else None
    log("max |mean(s36) - mean(s31 t_twin2_metrics_long.csv)| per condition:", maxdiff)

    # --- long table + per-rollout intermediates
    long_rows, per_roll = [], []
    for lab, (p, TB, m) in results.items():
        for pol in C.policy_names():
            for k in C.METRICS:
                x = np.asarray(m[pol][k], float)
                ci = C.ci_mean(x)
                pr = np.nanpercentile(x, [2.5, 97.5]) if np.isfinite(x).any() else [np.nan, np.nan]
                long_rows.append({"condition": lab, "role": ROLE[lab], "p_loss": p, "T_B_s": round(TB, 4), "policy": pol, "metric": k,
                                  "mean": round(ci["mean"], 4), "ci95_lo": round(ci["lo"], 4), "ci95_hi": round(ci["hi"], 4),
                                  "sd": round(ci["sd"], 4), "n_rollouts": ci["n"],
                                  "rel_halfwidth": round(ci["hw"] / abs(ci["mean"]), 4) if np.isfinite(ci["mean"]) and abs(ci["mean"]) > 1e-12 else "",
                                  "p2.5": round(float(pr[0]), 4), "p97.5": round(float(pr[1]), 4),
                                  "by_construction": S31.by_construction(pol, k, p, cfg)})
                for r_, v in enumerate(x):
                    per_roll.append((lab, pol, k, r_, v))
    with (C.TABLES / "t_twin2_metrics_long_cal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0])); w.writeheader(); w.writerows(long_rows)
    with (C.TDIR / "twin2_cal_per_rollout.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["condition", "policy", "metric", "rollout", "value"]); w.writerows(per_roll)

    # --- Pareto (compact csv + tex)
    pareto_rows = []
    flags = {}
    for lab, (p, TB, m) in results.items():
        means = {pol: {k: float(np.nanmean(m[pol][k])) for k in C.METRICS} for pol in C.POLICIES}
        fl_a = S31.pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL"])
        fl_b = S31.pareto_flags(means, ["UNW_loss", "NUIS_F", "OOFA", "DEL"])
        flags[lab] = (fl_a, fl_b)
        for pol in C.POLICIES:
            row = {"condition": lab, "role": ROLE[lab], "p_loss": round(p, 4), "T_B_s": round(TB, 4), "policy": pol, "label": C.POL_LABEL[pol]}
            for k in KEY:
                row[k] = C.fmt_ci(m[pol][k], 2)
                row[k + "_mean"] = round(float(np.nanmean(m[pol][k])), 3) if np.isfinite(np.asarray(m[pol][k], float)).any() else ""
            pw = pooled_warned(m, pol)
            row["ep_loss_total"] = pw["n_ep"]; row["rollouts_with_loss_ep"] = pw["n_roll"]
            row["ep_loss_warned_pooled_pct"] = round(pw["share"], 2) if np.isfinite(pw["share"]) else ""
            row["ep_loss_warned_pooled_boot_ci95"] = f"[{pw['lo']:.2f}, {pw['hi']:.2f}]" if np.isfinite(pw["share"]) else ""
            row["pareto_UNWall_NUIS_OOFA_DEL"] = fl_a[pol]; row["pareto_UNWloss_NUIS_OOFA_DEL"] = fl_b[pol]
            row["by_construction"] = "; ".join(f"{k}: {S31.by_construction(pol, k, p, cfg)}" for k in
                                               ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "ep_loss_warned_pct")
                                               if S31.by_construction(pol, k, p, cfg).startswith("by construction"))
            pareto_rows.append(row)
    with (C.TABLES / "t_twin2_pareto_cal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pareto_rows[0])); w.writeheader(); w.writerows(pareto_rows)

    def tex_block(labs, fname, note):
        cols = ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct", "TTW_loss_mean_s")
        L = [f"% generated by evidence_20261028/scripts/s36_twin2_cal_main.py ({note})",
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r"Policy & UNW & UNW$_\mathrm{loss}$ & NUIS & OOFA & DEL & AoII & Warned loss ep. & TTW$_\mathrm{loss}$ \\",
             r" & (\% $U_F$) & (\% $U_F$) & (\% $U_F$) & (\% $U_O$) & (\% $U$) & (\% $U$) & (\%, pooled) & (s) \\"]
        for lab in labs:
            p, TB, m = results[lab]
            hdr = TEX_LABEL[lab]
            if lab == "Ccal":
                hdr = hdr % (p, TB)
            elif lab == "Cstress":
                hdr = hdr % (p, TB)
            elif lab == "Ctrace_shift":
                hdr = hdr % p
            L += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{hdr}}}}} \\"]
            fl_a, fl_b = flags[lab]
            for pol in C.POLICIES:
                star = (r"$^\star$" if fl_a[pol] else "") + (r"$^\circ$" if (fl_b[pol] != fl_a[pol] and p > 0) else "")
                L.append(f"{C.POL_LABEL[pol]}{star} & " + " & ".join(cell(m, pol, k, lab, p, cfg) for k in cols) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (C.TABLES / fname).write_text("\n".join(L) + "\n", encoding="utf-8")
    tex_block(["Ccal", "Ctrace_shift", "C0"], "t_twin2_pareto_cal.tex", "headline: Ccal, Ctrace_shift, lossless")
    tex_block(["C1", "Cstress"], "t_twin2_pareto_cal_stress.tex", "stress: C1, Cstress")

    # --- live confirmation (task 4): post-discovery and over all supports, R=1 (policy-free) and R=2
    live_rows = []
    for lab, (p, TB, m) in results.items():
        for pol, rl in (("EpiR1", "R=1 (any policy)"), ("EpiR2", "R=2 (k_int=3)")):
            cp = C.ci_mean(m[pol]["live_F_post"]); ca = C.ci_mean(m[pol]["live_F_all"])
            live_rows.append({"condition": lab, "role": ROLE[lab], "p_loss": round(p, 4), "T_B_s": round(TB, 4), "copies": rl,
                              "post_discovery_mean": round(cp["mean"], 2), "post_discovery_ci95": f"[{cp['lo']:.2f}, {cp['hi']:.2f}]",
                              "post_discovery_pooled": round(m[pol]["_pooled"]["live_F_post"], 2),
                              "all_supports_mean": round(ca["mean"], 2), "all_supports_ci95": f"[{ca['lo']:.2f}, {ca['hi']:.2f}]",
                              "n_rollouts": cp["n"], "n_F": m[pol]["_den"]["n_F"], "n_Fpost_mean": round(m[pol]["_den"]["n_Fpost_mean"], 2)})
    with (C.TABLES / "t_twin2_live_confirmation_cal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(live_rows[0])); w.writeheader(); w.writerows(live_rows)
    L = [r"% generated by evidence_20261028/scripts/s36_twin2_cal_main.py", r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
         r"Link & Copies & Live in FoV after discovery (\%) & Live in FoV, all supports (\%) \\", r"\midrule"]
    for lab in ("C0", "Ccal", "Ctrace_shift", "C1", "Cstress"):
        for r in [x for x in live_rows if x["condition"] == lab]:
            if lab == "C0" and r["copies"].startswith("R=2"):
                continue
            ci = lambda a, b: f"{a:.2f}" if lab == "C0" else f"{a:.2f} {b}"  # noqa: E731
            L.append(f"{lab.replace('_', chr(92) + '_')} & {r['copies'].split(' ')[0]} & {ci(r['post_discovery_mean'], r['post_discovery_ci95'])} & "
                     f"{ci(r['all_supports_mean'], r['all_supports_ci95'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (C.TABLES / "t_twin2_live_confirmation_cal.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # --- Epistemic-PD alpha sweep (Ccal, Ctrace_shift; C0 reference)
    alpha_rows = []
    for lab in ("C0", "Ccal", "Ctrace_shift"):
        p, TB, m = results[lab]
        for pol in ["EpiR1"] + [f"EpiPD_a{a:g}" for a in C.EPIPD_ALPHAS]:
            alpha_rows.append({"condition": lab, "policy": pol, **{k: C.fmt_ci(m[pol][k], 2) for k in KEY}})
    m_is, _, _ = C.run_condition(TL, cal["p"], cal["TB"], {**cfg, "pd_mode": "insample"}, pdp, PDg, n_mc=C.N_MC)
    alpha_rows.append({"condition": "Ccal", "policy": "EpiPD (alpha=0.05, IN-SAMPLE P_D, reference only)",
                       **{k: C.fmt_ci(m_is["EpiPD"][k], 2) for k in KEY}})
    with (C.TABLES / "t_twin2_epipd_alpha_cal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(alpha_rows[0])); w.writeheader(); w.writerows(alpha_rows)

    # --- output analysis and CRN paired differences
    lossy = [c[0] for c in conds if c[1] > 0]
    oa_rows = []
    for lab in lossy:
        p, TB, m = results[lab]
        for pol in ("EpiR1", "EpiR2", "EpiPD", "Bernoulli", "Persistence", "AoI5", "AoI30", "HoldLast"):
            for k in ("live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "JUST_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct"):
                ci = C.ci_mean(m[pol][k])
                if not np.isfinite(ci["mean"]) or abs(ci["mean"]) < 1e-9:
                    continue
                rel = ci["hw"] / abs(ci["mean"])
                oa_rows.append({"condition": lab, "policy": pol, "metric": k, "mean": round(ci["mean"], 3),
                                "ci95_halfwidth": round(ci["hw"], 3), "rel_halfwidth": round(rel, 4),
                                "n_needed_rel5pct": int(math.ceil(ci["n"] * (rel / 0.05) ** 2)),
                                "n_needed_rel10pct": int(math.ceil(ci["n"] * (rel / 0.10) ** 2)), "n": ci["n"]})
    with (C.TABLES / "t_twin2_output_analysis_cal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(oa_rows[0])); w.writeheader(); w.writerows(oa_rows)
    crn_rows = []
    pairs = [("EpiPD", "EpiR1"), ("EpiR2", "EpiR1"), ("Bernoulli", "EpiR1"), ("Persistence", "EpiR1"), ("AoI30", "EpiR1"),
             ("Persistence", "Bernoulli"), ("HoldLast", "EpiR1")]
    for lab in lossy:
        p, TB, m = results[lab]
        for a, b in pairs:
            for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "live_F_post", "ep_loss_warned_pct", "TTW_loss_mean_s"):
                xa = np.asarray(m[a][k], float); xb = np.asarray(m[b][k], float)
                ok = np.isfinite(xa) & np.isfinite(xb); xa, xb = xa[ok], xb[ok]
                n = len(xa)
                if n < 2:
                    continue
                d = xa - xb
                hw_p = st.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
                se_u = math.sqrt(xa.var(ddof=1) / n + xb.var(ddof=1) / n)
                if se_u == 0 and d.std() == 0:
                    crn_rows.append({"condition": lab, "policy_a": a, "policy_b": b, "metric": k, "n": n, "mean_diff": round(float(d.mean()), 4),
                                     "paired_ci95": "(constant)", "unpaired_welch_ci95": "(constant)", "halfwidth_paired": 0.0,
                                     "halfwidth_unpaired": 0.0, "variance_ratio_unpaired_over_paired": "", "corr_ab": ""})
                    continue
                df_u = (se_u ** 4) / ((xa.var(ddof=1) / n) ** 2 / (n - 1) + (xb.var(ddof=1) / n) ** 2 / (n - 1)) if se_u > 0 else n - 1
                hw_u = st.t.ppf(0.975, df_u) * se_u
                crn_rows.append({"condition": lab, "policy_a": a, "policy_b": b, "metric": k, "n": n, "mean_diff": round(float(d.mean()), 4),
                                 "paired_ci95": f"[{d.mean() - hw_p:.4f}, {d.mean() + hw_p:.4f}]",
                                 "unpaired_welch_ci95": f"[{d.mean() - hw_u:.4f}, {d.mean() + hw_u:.4f}]",
                                 "halfwidth_paired": round(float(hw_p), 4), "halfwidth_unpaired": round(float(hw_u), 4),
                                 "variance_ratio_unpaired_over_paired": round(float(se_u ** 2 * n / max(1e-18, d.var(ddof=1))), 2)
                                 if d.var(ddof=1) > 0 else "inf (zero paired variance)",
                                 "corr_ab": round(float(np.corrcoef(xa, xb)[0, 1]), 3) if xa.std() > 0 and xb.std() > 0 else ""})
    with (C.TABLES / "t_twin2_crn_variance_cal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(crn_rows[0])); w.writeheader(); w.writerows(crn_rows)

    # --- Ccal / Ctrace_shift vs C1 (independent channels: Welch CI of the difference)
    cmp_rows = []
    for other in ("Ccal", "Ctrace_shift", "Cstress"):
        for pol in C.POLICIES:
            for k in ("live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct", "TTW_loss_mean_s"):
                xa = np.asarray(results[other][2][pol][k], float); xb = np.asarray(results["C1"][2][pol][k], float)
                xa, xb = xa[np.isfinite(xa)], xb[np.isfinite(xb)]
                if len(xa) < 2 or len(xb) < 2:
                    continue
                d = xa.mean() - xb.mean()
                va, vb = xa.var(ddof=1) / len(xa), xb.var(ddof=1) / len(xb)
                se = math.sqrt(va + vb)
                df = (se ** 4) / (va ** 2 / (len(xa) - 1) + vb ** 2 / (len(xb) - 1)) if se > 0 else 1
                hw = st.t.ppf(0.975, df) * se if se > 0 else 0.0
                cmp_rows.append({"condition": other, "vs": "C1", "policy": pol, "metric": k, "mean_condition": round(float(xa.mean()), 3),
                                 "mean_C1": round(float(xb.mean()), 3), "diff": round(float(d), 3),
                                 "welch_ci95": f"[{d - hw:.3f}, {d + hw:.3f}]", "significant_95": bool(se > 0 and abs(d) > hw)})
    with (C.TABLES / "t_twin2_cal_vs_c1.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cmp_rows[0])); w.writeheader(); w.writerows(cmp_rows)

    fig_pareto_cal(results, cal)
    meta = {"script": "s36_twin2_cal_main.py", "agent": "T2", "headline": ["Ccal", "Ctrace_shift"],
            "conditions": [{"label": c[0], "role": ROLE[c[0]], "p_loss": c[1], "T_B_s": c[2],
                            "seed": (C.TRACE_SEEDS["aligned" if c[0] == "Ctrace" else "shifted"] if c[0].startswith("Ctrace")
                                     else (C.channel_seed(c[1], c[2]) if c[1] > 0 else None))} for c in conds],
            "calibrated": cal, "cfg": cfg, "P_D_params": pdp, "P_D_global_filters": PDg,
            "consistency_max_abs_diff_vs_s31": maxdiff,
            "assumption": "trace = 1-s outage cuts of the GCS->UAV C2 uplink (Mission Planner -> TELEM1); applied to the twin downlink",
            "versions": C.env_versions(), "inputs_sha256": {**C.input_hashes(),
                                                            "tables/t_channel_calibration.json": C.sha256(C.TABLES / "t_channel_calibration.json")},
            "runtime_s": round(time.time() - t_start, 1)}
    (C.TABLES / "t_twin2_meta_main_cal.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", meta["runtime_s"], "s")
    logf.close()


FAM = dict(S31.FAM); FAM["EpiPD"] = (EPIPD_COL, "h")
SHORT = S31.SHORT
DRAW_ORDER = ["EpiR2"] + [p for p in C.POLICIES if p != "EpiR2"]


def fig_pareto_cal(results, cal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5})
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0))
    panels = [("NUIS_F", "warnings in FoV a perfect link\nwould also raise (% of in-FoV)"),
              ("DEL", "deleted real supports\n(% of support-ticks within 215 m)"),
              ("OOFA", "alarms on out-of-FoV supports\n(% of out-of-FoV support-ticks)")]
    mean = lambda lab, pol, k: float(np.nanmean(results[lab][2][pol][k]))  # noqa: E731
    for ax, (ym, ylab) in zip(axs, panels):
        # secondary stress conditions: small, translucent, linked to the Ccal point of the same policy
        for lab, ls in (("C1", ":"), ("Cstress", "-")):
            for pol in C.POLICIES:
                col, mk = FAM[pol]
                x0, y0 = mean("Ccal", pol, "UNW_all"), mean("Ccal", pol, ym)
                x1, y1 = mean(lab, pol, "UNW_all"), mean(lab, pol, ym)
                ax.plot([x0, x1], [y0, y1], color=col, lw=0.5, ls=ls, alpha=0.7, zorder=1)
                ax.plot([x1], [y1], marker=mk, ms=3.2, mfc=col, mec=col, alpha=0.45, ls="", zorder=2)
        # lossless (open) and Ccal (filled, 95 % CI)
        p0 = results["C0"][2]; pc = results["Ccal"][2]
        means = {pol: {k: float(np.nanmean(pc[pol][k])) for k in C.METRICS} for pol in C.POLICIES}
        fl = S31.pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL"])
        for pol in DRAW_ORDER:
            col, mk = FAM[pol]
            sz = 46 if pol == "EpiR2" else 28      # R=2 drawn first and larger so that R=1 stays visible on top
            ax.scatter(mean("C0", pol, "UNW_all"), mean("C0", pol, ym), s=sz, marker=mk, facecolors="white", edgecolors=col,
                       linewidths=0.9, zorder=3)
            cx = C.ci_mean(pc[pol]["UNW_all"]); cy = C.ci_mean(pc[pol][ym])
            ax.errorbar(cx["mean"], cy["mean"], xerr=cx["hw"], yerr=cy["hw"], fmt="none", ecolor=col, elinewidth=0.6, capsize=1.5, zorder=3)
            ax.scatter(cx["mean"], cy["mean"], s=sz + 2, marker=mk, facecolors=col, edgecolors="white", linewidths=0.5, zorder=4)
            if not fl[pol]:
                ax.scatter(cx["mean"], cy["mean"], s=8, marker="x", color="#0b0b0b", linewidths=0.6, zorder=5)
        if ym == "NUIS_F":
            xs = [mean("Ccal", "EpiR1", "UNW_all")] + [mean("Ccal", f"EpiPD_a{a:g}", "UNW_all") for a in C.EPIPD_ALPHAS]
            ys = [mean("Ccal", "EpiR1", "NUIS_F")] + [mean("Ccal", f"EpiPD_a{a:g}", "NUIS_F") for a in C.EPIPD_ALPHAS]
            ax.plot(xs, ys, color=EPIPD_COL, lw=0.8, ls="--", zorder=2)
            ax.annotate(r"$\alpha$: 0.2$\rightarrow$0.001", (xs[-1], ys[-1]), fontsize=5.8, color="#52514e",
                        xytext=(4, -5), textcoords="offset points")
        ax.set_xlabel("stale in-FoV support-ticks without warning\n(% of in-FoV; incl. false freshness)")
        ax.set_ylabel(ylab)
    offs = {"HoldLast": (-14, 8), "AoI2": (6, -3), "AoI5": (6, -2), "AoI10": (6, -2), "AoI30": (6, -10), "EpiR1": (6, 1),
            "EpiR2": (6, -9), "Bernoulli": (4, 5), "Persistence": (4, -10), "EpiPD": (8, 2)}
    for pol in C.POLICIES:
        axs[0].annotate(SHORT[pol], (mean("Ccal", pol, "UNW_all"), mean("Ccal", pol, "NUIS_F")), xytext=offs[pol],
                        textcoords="offset points", fontsize=5.8, color="#0b0b0b")
    h = [Line2D([], [], ls="", marker=FAM[p][1], mfc=FAM[p][0], mec=FAM[p][0], label=SHORT[p]) for p in C.POLICIES]
    h += [Line2D([], [], ls="", marker="o", mfc="white", mec="#52514e", label="lossless"),
          Line2D([], [], ls="", marker="o", mfc="#52514e", mec="white",
                 label=rf"calibrated GE, $p={cal['p']:.3f}$, $T_B={cal['TB']:.2f}$ s (95 % CI)"),
          Line2D([], [], ls=":", lw=0.6, marker="o", ms=3.2, color="#52514e", alpha=0.6, label=r"stress $p=0.15$, $T_B=1.03$ s"),
          Line2D([], [], ls="-", lw=0.6, marker="o", ms=3.2, color="#52514e", alpha=0.6,
                 label=rf"stress, worst flight $p={cal['stress']['p']:.3f}$, $T_B={cal['stress']['TB']:.2f}$ s"),
          Line2D([], [], ls="", marker="x", color="#0b0b0b", label="Pareto-dominated (4 objectives)")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(C.FIGS / f"fig_twin2_pareto_cal.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


if __name__ == "__main__":
    main()
