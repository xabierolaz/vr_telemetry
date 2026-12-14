# -*- coding: utf-8 -*-
"""S84 (agent T4) - Main twin outputs with BLIND TRACK IDENTITY (s83), headline Ccal.

Identity, scoring and metrics: see s83_twinB_core docstring (blind on-board 35 m consolidation of every gated primary
detection, no geofence; one entity per track; ground frustum on the held track position with the held pose; ground
truth only to score, by a fixed two-stage Hungarian assignment within 35 m; duplicates = extra tracks within 35 m of a
support; phantoms = tracks farther than 35 m from every support).
Conditions and seeds: identical to s74/s36 (CRN with T3's dense_G run: same clock, same seeds): C0 (lossless), Ccal
(GE calibrated on the measured outages, seed 77001 + 100*int(1000 p) + round(1000 T_B)), Ctrace_shift (s64 TraceChannel,
seed 64200), C1 (p = 0.15, T_B = 1.03 s), Cstress (M_20_1 window, p = 0.246, T_B = 3.96 s); 50 rollouts each.
Uncertainty (REVB-05, REVC-02):
  * channel CI  : t-based 95 % CI of the mean over the 50 CRN rollouts (conditional on the 4 flights and the detector);
  * between-pass CI: two-stage percentile bootstrap (B = 2000, seed 84084): resample flight x support clusters with
    replacement and one channel rollout per draw (ratio of pooled sums); clusters = supports with >= 1 tick in the
    denominator of the metric;
  * between-flight CI: the same with whole flights as clusters (4 clusters: indicative only).
Paired dense_G comparison: dense_G (reprojection identity) is re-simulated here with the unmodified s30 simulator on
the same channel realisations (s83.verify_against_s30 shows it equals T3's run), so blind - dense_G differences are
paired by rollout.
Usage: PY s84_twinB_main.py      (from evidence_20261028/scripts/)
Outputs: tables/t_twinB_metrics_long.csv, t_twinB_pareto.csv/.tex, t_twinB_pareto_stress.tex, t_twinB_live_confirmation.csv/.tex,
  t_twinB_ci_between.csv/.tex, t_twinB_per_flight.csv/.tex, t_twinB_display_classes.csv/.tex, t_twinB_vs_denseG.csv/.tex,
  t_twinB_crn_pairs.csv, t_twinB_epipd_alpha.csv, t_twinB_meta_main.json; T4/s84_acc.pkl, T4/s84.log
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402

ALPHAS = C.EPIPD_ALPHAS
KEYM = ["live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "JUST_F", "OOFA", "DEL", "AOII", "FF", "UNDISC",
        "ep_warned_pct", "TTW_mean_s", "ep_loss_warned_pct", "TTW_loss_mean_s", "ep_loss_n"]
HEAD = ["live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct"]
MAINPOL = ["EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence", "AoI5", "AoI30"]


def by_construction(pol, k):
    """Values that hold by design under blind identity (the lossless contract is NOT exact any more: the ground frustum
    is evaluated on the track position, not on the surveyed one)."""
    if k == "FF" and pol != "HoldLast":
        return "by construction"
    if pol == "HoldLast" and k in ("NUIS_F", "JUST_F", "OOFA", "DEL", "WARN_F", "ep_warned_pct", "ep_loss_warned_pct"):
        return "by construction"
    if pol in ("EpiR1", "EpiR2", "EpiPD") and k == "DEL":
        return "by construction"
    return ""


def pooled_warned(acc, B_=2000, seed=36036):
    n = acc["epl_n"].sum(1); w = acc["epl_w"].sum(1)
    if n.sum() == 0:
        return dict(share=np.nan, lo=np.nan, hi=np.nan, n_ep=0)
    share = 100.0 * w.sum() / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), (B_, len(n)))
    bs = 100.0 * w[idx].sum(1) / np.maximum(1e-12, n[idx].sum(1))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(share=share, lo=float(lo), hi=float(hi), n_ep=int(n.sum()))


def pareto_flags(vals, objs):
    out = {}
    for p, v in vals.items():
        out[p] = not any(all(w[o] <= v[o] + 1e-9 for o in objs) and any(w[o] < v[o] - 1e-9 for o in objs)
                         for q, w in vals.items() if q != p)
    return out


def pareto_flags_sig(pr, pols, objs):
    """Dominated only if another policy is no worse on every objective and better on at least one with a paired
    (CRN) 95 % CI that excludes 0 (REVD-08)."""
    out = {}
    for p in pols:
        dom = False
        for q in pols:
            if q == p:
                continue
            ok_all, strict = True, False
            for o in objs:
                d = np.asarray(pr[q][o], float) - np.asarray(pr[p][o], float)
                d = d[np.isfinite(d)]
                if len(d) < 2:
                    m, hw = (float(d.mean()) if len(d) else 0.0), 0.0
                else:
                    m = float(d.mean()); hw = float(st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
                if m > 1e-9 and m - hw > 0:            # q significantly worse on o
                    ok_all = False; break
                if m > 1e-9:                             # q worse but not significantly: not a strict domination either
                    ok_all = False; break
                if m < -1e-9 and m + hw < 0:
                    strict = True
            if ok_all and strict:
                dom = True; break
        out[p] = not dom
    return out


def run_all(TL, conds, cfg, pdp, PDg, log, alphas=ALPHAS):
    m0 = B.lossless(TL)
    sim0 = B.sim_blind(TL, m0, cfg, pdp, PDg, alphas=alphas)
    res = {}
    for lab, p, TB, masks in conds:
        t0 = time.time()
        sim = sim0 if lab == "C0" else B.sim_blind(TL, masks, cfg, pdp, PDg, alphas=alphas)
        acc = B.score(TL, sim, sim0)
        disp = B.display_tracks(TL, sim, MAINPOL + ["EpiR2", "AoI2", "AoI10"])
        res[lab] = dict(p=p, TB=TB, acc=acc, disp=disp, pr={pol: B.per_rollout(acc[pol]) for pol in acc}, masks=masks)
        log(f"{lab}: done in {time.time() - t0:.0f} s")
    return res, sim0


def main():
    B.T4.mkdir(parents=True, exist_ok=True)
    log, fh = B.logger(B.T4 / "s84.log")
    t_start = time.time()
    TL, track_rows = B.load_blind("dt0", log=log)
    TLs = B.support_feed_TL(TL)
    pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
    log("P_D (blind support feed): global", PDg, "LOFO", pdp)
    cal = B.calibration(log)
    conds = B.conditions(TL, cal, ("C0", "Ccal", "Ctrace_shift", "C1", "Cstress"))
    cfg = dict(C.BASE_CFG)
    res, sim0 = run_all(TL, conds, cfg, pdp, PDg, log)
    CL = B.clusters(TL)
    lab_pass = np.array([f"{a}|{b}" for a, b in CL]); lab_fl = np.array([a for a, _ in CL])

    # ---------------- long table: channel CI + between-pass and between-flight bootstrap CIs
    long_rows = []
    for lab, R_ in res.items():
        for pol in C.policy_names(ALPHAS):
            pr = R_["pr"][pol]; acc = R_["acc"][pol]
            for k in KEYM:
                x = np.asarray(pr[k], float)
                c = C.ci_mean(x)
                row = {"condition": lab, "p_loss": R_["p"], "T_B_s": R_["TB"], "policy": pol, "metric": k,
                       "mean": round(c["mean"], 4) if np.isfinite(c["mean"]) else "", "ci95_lo": round(c["lo"], 4) if c["n"] > 1 else "",
                       "ci95_hi": round(c["hi"], 4) if c["n"] > 1 else "", "n_rollouts": c["n"], "by_construction": by_construction(pol, k)}
                if k in B.RATIO or k in B.MEANS:
                    pt, lo, hi, K = B.cluster_boot(acc, k, lab_pass)
                    row.update(pooled=round(pt, 4) if np.isfinite(pt) else "", pass_boot_lo=round(lo, 4) if np.isfinite(lo) else "",
                               pass_boot_hi=round(hi, 4) if np.isfinite(hi) else "", n_pass_clusters=K)
                    pt, lo, hi, K = B.cluster_boot(acc, k, lab_fl)
                    row.update(flight_boot_lo=round(lo, 4) if np.isfinite(lo) else "", flight_boot_hi=round(hi, 4) if np.isfinite(hi) else "",
                               n_flight_clusters=K)
                long_rows.append(row)
    fields = list(dict.fromkeys(k for r in long_rows for k in r))
    with (B.TABLES / "t_twinB_metrics_long.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(long_rows)

    # ---------------- Pareto + compact tables
    flags = {}
    prow = []
    for lab, R_ in res.items():
        means = {pol: {k: float(np.nanmean(R_["pr"][pol][k])) for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL")} for pol in C.POLICIES}
        fa = pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL"]); fb = pareto_flags(means, ["UNW_loss", "NUIS_F", "OOFA", "DEL"])
        fs = pareto_flags_sig(R_["pr"], C.POLICIES, ["UNW_all", "NUIS_F", "OOFA", "DEL"]) if lab != "C0" else fa
        flags[lab] = (fa, fb, fs)
        for pol in C.POLICIES:
            row = {"condition": lab, "policy": pol, "label": C.POL_LABEL[pol]}
            for k in KEYM:
                row[k] = C.fmt_ci(R_["pr"][pol][k], 2)
                xx = np.asarray(R_["pr"][pol][k], float)
                row[k + "_mean"] = round(float(np.nanmean(xx)), 3) if np.isfinite(xx).any() else ""
            pw = pooled_warned(R_["acc"][pol])
            row["ep_loss_total"] = pw["n_ep"]
            row["ep_loss_warned_pooled_pct"] = round(pw["share"], 2) if np.isfinite(pw["share"]) else ""
            row["ep_loss_warned_pooled_boot_ci95"] = f"[{pw['lo']:.2f}, {pw['hi']:.2f}]" if np.isfinite(pw["share"]) else ""
            row["pareto_UNW"] = fa[pol]; row["pareto_UNWloss"] = fb[pol]; row["pareto_UNW_paired_sig"] = fs[pol]
            prow.append(row)
    with (B.TABLES / "t_twinB_pareto.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prow[0])); w.writeheader(); w.writerows(prow)

    def cell(lab, pol, k):
        R_ = res[lab]
        bc = by_construction(pol, k)
        if k == "ep_loss_warned_pct":
            if R_["p"] <= 0:
                return "--"
            pw = pooled_warned(R_["acc"][pol])
            if not np.isfinite(pw["share"]):
                return "--"
            s = f"{pw['share']:.1f}" if pw["hi"] - pw["lo"] < 0.05 else f"{pw['share']:.1f} [{pw['lo']:.1f}, {pw['hi']:.1f}]"
            return s + (r"$^{\dagger}$" if bc else "")
        if R_["p"] <= 0 and k in ("UNW_loss", "TTW_loss_mean_s"):
            return "--"
        x = np.asarray(R_["pr"][pol][k], float)
        if not np.isfinite(x).any():
            return "--"
        return C.fmt_ci(x, 2) + (r"$^{\dagger}$" if bc else "")

    TEXL = {"Ccal": r"Ccal: GE calibrated, $p{=}%.3f$, $T_B{=}%.2f$\,s" % (cal["p"], cal["TB"]),
            "Ctrace_shift": r"Ctrace\_shift: measured outage trace, circular shift (loss share %.3f)" % res["Ctrace_shift"]["p"],
            "C0": "Lossless", "C1": r"C1: $p{=}0.15$, $T_B{=}1.03$\,s (stress)",
            "Cstress": r"Cstress: M\_20\_1, $p{=}%.3f$, $T_B{=}%.2f$\,s (stress)" % (cal["stress"]["p"], cal["stress"]["TB"])}

    def tex_block(labs, fname, note):
        cols = ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct", "TTW_loss_mean_s")
        L = [f"% generated by evidence_20261028/scripts/s84_twinB_main.py ({note}; blind track identity)",
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r"Policy & UNW & UNW$_\mathrm{loss}$ & NUIS & OOFA & DEL & AoII & Warned loss ep. & TTW$_\mathrm{loss}$ \\",
             r" & (\% $U_F$) & (\% $U_F$) & (\% $U_F$) & (\% $U_O$) & (\% $U$) & (\% $U$) & (\%, pooled) & (s) \\"]
        for lab in labs:
            L += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{TEXL[lab]}}}}} \\"]
            fa, fb, fs = flags[lab]
            for pol in C.POLICIES:
                star = (r"$^\star$" if fa[pol] else "") + (r"$^\circ$" if (fb[pol] != fa[pol] and res[lab]["p"] > 0) else "")
                L.append(f"{C.POL_LABEL[pol]}{star} & " + " & ".join(cell(lab, pol, k) for k in cols) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        (B.TABLES / fname).write_text("\n".join(L) + "\n", encoding="utf-8")
    tex_block(["Ccal", "Ctrace_shift", "C0"], "t_twinB_pareto.tex", "headline: Ccal, Ctrace_shift, lossless")
    tex_block(["C1", "Cstress"], "t_twinB_pareto_stress.tex", "stress: C1, Cstress")

    # ---------------- live confirmation
    lrows = []
    for lab, R_ in res.items():
        for pol, rl in (("EpiR1", "R=1"), ("EpiR2", "R=2")):
            cp = C.ci_mean(R_["pr"][pol]["live_F_post"]); ca = C.ci_mean(R_["pr"][pol]["live_F_all"])
            bp = B.cluster_boot(R_["acc"][pol], "live_F_post", lab_pass); ba = B.cluster_boot(R_["acc"][pol], "live_F_all", lab_pass)
            lrows.append({"condition": lab, "copies": rl, "post_discovery_mean": round(cp["mean"], 2),
                          "post_discovery_ci95": f"[{cp['lo']:.2f}, {cp['hi']:.2f}]",
                          "post_discovery_pass_boot_ci95": f"[{bp[1]:.1f}, {bp[2]:.1f}]",
                          "all_supports_mean": round(ca["mean"], 2), "all_supports_ci95": f"[{ca['lo']:.2f}, {ca['hi']:.2f}]",
                          "all_supports_pass_boot_ci95": f"[{ba[1]:.1f}, {ba[2]:.1f}]", "n_F": int(R_["acc"][pol]["n_F"][0].sum())})
    with (B.TABLES / "t_twinB_live_confirmation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lrows[0])); w.writeheader(); w.writerows(lrows)
    L = [r"% generated by evidence_20261028/scripts/s84_twinB_main.py (blind track identity)", r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"Link & Copies & \multicolumn{2}{c}{Live in FoV after discovery (\%)} & \multicolumn{2}{c}{Live in FoV, all supports (\%)} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6} & & mean [channel CI] & [pass CI] & mean [channel CI] & [pass CI] \\", r"\midrule"]
    for lab in ("C0", "Ccal", "Ctrace_shift", "C1", "Cstress"):
        for r in [x for x in lrows if x["condition"] == lab]:
            if lab == "C0" and r["copies"] == "R=2":
                continue
            c1 = f"{r['post_discovery_mean']:.2f}" + ("" if lab == "C0" else f" {r['post_discovery_ci95']}")
            c2 = f"{r['all_supports_mean']:.2f}" + ("" if lab == "C0" else f" {r['all_supports_ci95']}")
            L.append(f"{TEXL[lab].split(':')[0]} & {r['copies']} & {c1} & {r['post_discovery_pass_boot_ci95']} & {c2} & {r['all_supports_pass_boot_ci95']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (B.TABLES / "t_twinB_live_confirmation.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- CI between passes / flights (headline metrics, Ccal and Ctrace_shift)
    crow = []
    for lab in ("Ccal", "Ctrace_shift", "C0"):
        R_ = res[lab]
        for pol in MAINPOL:
            for k in HEAD:
                c = C.ci_mean(R_["pr"][pol][k])
                pt, lo, hi, K = B.cluster_boot(R_["acc"][pol], k, lab_pass)
                ptf, lof, hif, Kf = B.cluster_boot(R_["acc"][pol], k, lab_fl)
                crow.append({"condition": lab, "policy": pol, "metric": k, "mean_rollouts": round(c["mean"], 3) if np.isfinite(c["mean"]) else "",
                             "channel_ci95": f"[{c['lo']:.3f}, {c['hi']:.3f}]" if c["n"] > 1 else "",
                             "pooled": round(pt, 3) if np.isfinite(pt) else "", "pass_boot_ci95": f"[{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else "",
                             "n_pass_clusters": K, "flight_boot_ci95": f"[{lof:.3f}, {hif:.3f}]" if np.isfinite(lof) else "",
                             "n_flight_clusters": Kf, "by_construction": by_construction(pol, k)})
    with (B.TABLES / "t_twinB_ci_between.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(crow[0])); w.writeheader(); w.writerows(crow)
    L = [r"% generated by evidence_20261028/scripts/s84_twinB_main.py (Ccal; three 95 % intervals)", r"\begin{tabular}{@{}llrlll@{}}", r"\toprule",
         r"Policy & Measure & Mean & Channel CI & Between-pass CI & Between-flight CI \\", r"\midrule"]
    MLAB = {"live_F_post": r"Live, after discovery", "live_F_all": "Live, all supports", "UNW_all": "UNW", "UNW_loss": r"UNW$_\mathrm{loss}$",
            "NUIS_F": "NUIS", "OOFA": "OOFA", "DEL": "DEL", "AOII": "AoII", "ep_loss_warned_pct": "Warned loss ep."}
    for pol in ("EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence"):
        for k in ("live_F_post", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "ep_loss_warned_pct"):
            r = next(x for x in crow if x["condition"] == "Ccal" and x["policy"] == pol and x["metric"] == k)
            if r["by_construction"] or (k == "live_F_post" and pol != "EpiR1"):
                continue
            mval = r["pooled"] if k == "ep_loss_warned_pct" else r["mean_rollouts"]
            L.append(f"{C.POL_LABEL[pol]} & {MLAB[k]} & {float(mval):.2f} & {r['channel_ci95'] if k != 'ep_loss_warned_pct' else '(rollout boot.)'} & "
                     f"{r['pass_boot_ci95']} ({r['n_pass_clusters']}) & {r['flight_boot_ci95']} ({r['n_flight_clusters']}) \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (B.TABLES / "t_twinB_ci_between.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- per flight
    frow = []
    for lab in ("Ccal", "C0"):
        R_ = res[lab]
        for fi, tl in enumerate(TL):
            cols = np.where(lab_fl == tl["fid"])[0]
            for pol in MAINPOL:
                pr = B.per_rollout(R_["acc"][pol], cols)
                row = {"condition": lab, "flight_id": tl["fid"], "policy": pol,
                       "n_F": int(R_["acc"][pol]["n_F"][0, cols].sum()), "n_O": int(R_["acc"][pol]["n_O"][0, cols].sum()),
                       "supports_with_track": ",".join(tl["pids"][k] for k in range(len(tl["pids"])) if tl["sup_set"][k])}
                for k in HEAD + ["ep_loss_n"]:
                    x = np.asarray(pr[k], float)
                    row[k] = C.fmt_ci(x, 2) if np.isfinite(x).any() else ""
                frow.append(row)
    with (B.TABLES / "t_twinB_per_flight.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(frow[0])); w.writeheader(); w.writerows(frow)
    L = [r"% generated by evidence_20261028/scripts/s84_twinB_main.py (Ccal, per flight, mean [channel CI] over 50 rollouts)",
         r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
         r"Flight & Policy & $U_F$ & $U_O$ & Live after disc. & UNW & NUIS & OOFA & DEL \\", r"\midrule"]
    for tl in TL:
        first = True
        for pol in ("EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence"):
            r = next(x for x in frow if x["condition"] == "Ccal" and x["flight_id"] == tl["fid"] and x["policy"] == pol)
            L.append(f"{tl['fid'].replace('_', chr(92) + '_') if first else ''} & {C.POL_LABEL[pol]} & {r['n_F'] if first else ''} & "
                     f"{r['n_O'] if first else ''} & {r['live_F_post'] if pol == 'EpiR1' else ''} & {r['UNW_all']} & {r['NUIS_F']} & {r['OOFA']} & {r['DEL']} \\\\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (B.TABLES / "t_twinB_per_flight.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- display classes: proxies of real supports, duplicates, phantoms
    drow = []
    for lab in ("C0", "Ccal", "Ctrace_shift", "C1", "Cstress"):
        for pol, d in res[lab]["disp"].items():
            for cls, a in d.items():
                row = {"condition": lab, "policy": pol, "class": cls}
                for k in ("n_tracks", "n_shown", "proxy_s", "proxy_s_215", "share_LIVE", "share_WARN", "share_RET", "share_PEND", "DROP_s",
                          "share_of_displayed_215"):
                    c = C.ci_mean(a[k])
                    row[k] = round(c["mean"], 3)
                    row[k + "_ci95"] = f"[{c['lo']:.3f}, {c['hi']:.3f}]" if c["n"] > 1 and c["hw"] > 0 else ""
                drow.append(row)
    with (B.TABLES / "t_twinB_display_classes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(drow[0])); w.writeheader(); w.writerows(drow)
    CLS = {"assigned": "Surveyed support", "duplicate": "Duplicate", "phantom": "Phantom"}
    L = [r"% generated by evidence_20261028/scripts/s84_twinB_main.py (displayed proxies by class; blind track identity)",
         r"\begin{tabular}{@{}lllrrrrrr@{}}", r"\toprule",
         r"Link & Policy & Class & Tracks & Proxy-s shown & LIVE (\%) & Warning (\%) & Retained/pending (\%) & Share of proxy-s $\le$215\,m (\%) \\", r"\midrule"]
    for lab in ("Ccal", "C0"):
        firstl = True
        for pol in ("EpiR1", "HoldLast", "Bernoulli", "Persistence", "AoI5"):
            firstp = True
            for cls in ("assigned", "duplicate", "phantom"):
                a = res[lab]["disp"][pol][cls]
                f_ = (lambda x, nd=1: C.fmt_ci(x, nd)) if lab != "C0" else (lambda x, nd=1: f"{np.mean(x):.{nd}f}")
                L.append(f"{('Ccal' if lab == 'Ccal' else 'Lossless') if firstl else ''} & {C.POL_LABEL[pol] if firstp else ''} & {CLS[cls]} & "
                         f"{int(np.mean(a['n_tracks']))} & {f_(a['proxy_s'], 0)} & {f_(a['share_LIVE'])} & {f_(a['share_WARN'])} & "
                         f"{f_(a['share_RET'] + a['share_PEND'])} & {f_(a['share_of_displayed_215'])} \\\\")
                firstl = firstp = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (B.TABLES / "t_twinB_display_classes.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- Epistemic-PD alpha sweep
    arow = []
    for lab in ("C0", "Ccal", "Ctrace_shift"):
        for pol in ["EpiR1"] + [f"EpiPD_a{a:g}" for a in ALPHAS]:
            arow.append({"condition": lab, "policy": pol, **{k: C.fmt_ci(res[lab]["pr"][pol][k], 2) for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "AOII")},
                         "ep_loss_warned_pooled": round(pooled_warned(res[lab]["acc"][pol])["share"], 2) if lab != "C0" else ""})
    with (B.TABLES / "t_twinB_epipd_alpha.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(arow[0])); w.writeheader(); w.writerows(arow)

    # ---------------- CRN paired differences between policies
    pairs = [("EpiPD", "EpiR1"), ("EpiR2", "EpiR1"), ("Bernoulli", "EpiR1"), ("Persistence", "EpiR1"), ("Persistence", "Bernoulli"), ("HoldLast", "EpiR1")]
    prw = []
    for lab in ("Ccal", "Ctrace_shift", "C1", "Cstress"):
        for a_, b_ in pairs:
            for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "live_F_post"):
                xa = np.asarray(res[lab]["pr"][a_][k], float); xb = np.asarray(res[lab]["pr"][b_][k], float)
                ok = np.isfinite(xa) & np.isfinite(xb); d = xa[ok] - xb[ok]
                if len(d) < 2:
                    continue
                hw = st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
                prw.append({"condition": lab, "policy_a": a_, "policy_b": b_, "metric": k, "mean_diff": round(float(d.mean()), 4),
                            "paired_ci95": f"[{d.mean() - hw:.4f}, {d.mean() + hw:.4f}]"})
    with (B.TABLES / "t_twinB_crn_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prw[0])); w.writeheader(); w.writerows(prw)

    # ---------------- blind vs dense_G (reprojection), paired on the same channel realisations
    pdpG = C.pd_params(TL, "dense"); PDgG = C.pd_global(TL, "dense")
    vrow = []
    for lab in ("C0", "Ccal", "Ctrace_shift"):
        masks = res[lab]["masks"]
        simG0 = C.simulate(TL, B.lossless(TL), cfg, pdpG, PDgG, alphas=(0.05,))
        simG = simG0 if lab == "C0" else C.simulate(TL, masks, cfg, pdpG, PDgG, alphas=(0.05,))
        mG = C.metrics(simG, simG0)
        for pol in C.POLICIES:
            for k in HEAD:
                xb = np.asarray(res[lab]["pr"][pol][k], float); xg = np.asarray(mG[pol][k], float)
                if k == "ep_loss_warned_pct":
                    if lab == "C0":
                        continue
                    ab = res[lab]["acc"][pol]
                    vb = 100 * ab["epl_w"].sum() / max(1, ab["epl_n"].sum())
                    ng = np.asarray(mG[pol]["ep_loss_n"], float); wg = ng * np.nan_to_num(xg) / 100
                    vg = 100 * wg.sum() / max(1, ng.sum())
                    vrow.append({"condition": lab, "policy": pol, "metric": k, "dense_G_reprojection": round(vg, 2), "blind_tracks": round(vb, 2),
                                 "diff_blind_minus_G": round(vb - vg, 2), "paired_ci95": "(pooled episodes)",
                                 "n_loss_episodes_G": int(ng.sum()), "n_loss_episodes_blind": int(ab["epl_n"].sum())})
                    continue
                ok = np.isfinite(xb) & np.isfinite(xg)
                d = xb[ok] - xg[ok]
                hw = st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
                vrow.append({"condition": lab, "policy": pol, "metric": k, "dense_G_reprojection": round(float(np.nanmean(xg)), 3),
                             "blind_tracks": round(float(np.nanmean(xb)), 3), "diff_blind_minus_G": round(float(d.mean()), 3) if len(d) else "",
                             "paired_ci95": f"[{d.mean() - hw:.3f}, {d.mean() + hw:.3f}]" if len(d) > 1 else ""})
    with (B.TABLES / "t_twinB_vs_denseG.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in vrow for k in r))); w.writeheader(); w.writerows(vrow)
    L = [r"% generated by evidence_20261028/scripts/s84_twinB_main.py (Ccal; same channel realisations, differences paired by rollout)",
         r"\begin{tabular}{@{}llrrr@{}}", r"\toprule", r"Policy & Measure & Reprojection identity & Blind tracks & Difference [paired CI] \\", r"\midrule"]
    for pol in ("EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence"):
        for k in ("live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "ep_loss_warned_pct"):
            if by_construction(pol, k) or (k.startswith("live") and pol != "EpiR1"):
                continue
            r = next(x for x in vrow if x["condition"] == "Ccal" and x["policy"] == pol and x["metric"] == k)
            dd = f"{r['diff_blind_minus_G']:+.2f} {r['paired_ci95']}" if k != "ep_loss_warned_pct" else f"{r['diff_blind_minus_G']:+.1f}"
            L.append(f"{C.POL_LABEL[pol]} & {MLAB[k]} & {r['dense_G_reprojection']:.2f} & {r['blind_tracks']:.2f} & {dd} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (B.TABLES / "t_twinB_vs_denseG.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- intermediates + meta
    with (B.T4 / "s84_acc.pkl").open("wb") as f:
        pickle.dump({lab: {"p": R_["p"], "TB": R_["TB"], "acc": R_["acc"], "disp": R_["disp"]} for lab, R_ in res.items()} | {"_clusters": CL}, f)
    meta = {"script": "s84_twinB_main.py", "agent": "T4", "identity": "blind on-board 35 m consolidation (s40.consolidate_tracks, min_obs=1), "
            "online medoid transmitted; GT only for scoring (two-stage Hungarian, 35 m, fixed lossless)",
            "tracks": {tl["fid"]: {"n": tl["n_tr"], "roles": tl["role"], "sup_set": {tl["pids"][k]: v for k, v in enumerate(tl["sup_set"]) if v}} for tl in TL},
            "calibration": cal, "cfg": cfg, "P_D_params_blind": pdp, "P_D_global_blind": PDg,
            "seeds": {"GE": "77001 + 100*int(1000 p) + round(1000 T_B) (s30.channel_T, as s74)", "trace_shift": C.TRACE_SEEDS["shifted"],
                      "cluster_bootstrap": 84084, "pooled_warned_bootstrap": 36036},
            "denominators": {"U_F": int(res["Ccal"]["acc"]["EpiR1"]["n_F"][0].sum()), "U_O": int(res["Ccal"]["acc"]["EpiR1"]["n_O"][0].sum()),
                             "U": int(res["Ccal"]["acc"]["EpiR1"]["n_U"][0].sum())},
            "inputs_sha256": {"T4/tracks_dt0.pkl": B.sha(B.T4 / "tracks_dt0.pkl"), "T3/timelines_G.pkl": B.sha(B.T3F.CACHE),
                              "tables/t_channel_calibration.json": B.sha(B.TABLES / "t_channel_calibration.json"),
                              "scripts/s83_twinB_core.py": B.sha(B.SCRIPTS / "s83_twinB_core.py")},
            "versions": C.env_versions(), "runtime_s": round(time.time() - t_start, 1)}
    (B.TABLES / "t_twinB_meta_main.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", meta["runtime_s"], "s")
    fh.close()


if __name__ == "__main__":
    main()
