# -*- coding: utf-8 -*-
"""S120 - Tables of the SIMPAT manuscript and of its supplementary material, generated from the evidence CSVs
(no manual transcription).

Revision round 4 (agent W3). Main-text tables come from the matched video/twin task (agent V4, s130-s137:
tables/t_v4_*) and from the policy-uncertainty, phantom-cost and retirement analyses (agent T5, s140-s147:
tables/t_t5_*), plus the policy table of agent T4 (t_twinB_pareto.csv) and the cellular runs of agent R.
Supplementary tables (supp_tab_*.tex) are read by supplementary.tex; main tables (paper_tab_*.tex) by
pipeline_b_concept.tex. Every file carries a header comment naming its source CSV.

Conventions
  * Policies: eight. The persistence filter is reported as one policy with the Bernoulli existence filter
    (equivalence in t_t5_bern_pers_summary.json) and the second copy (R = 2) as a model check, not as a policy.
  * Channel intervals: Student t over the 50 CRN replications, in brackets. Clip-bootstrap intervals (two-stage,
    clips x replications) and between-pass intervals (two-stage, flight-support passes x replications): also in
    brackets, the column header says which. Lower limits of non-negative measures are truncated at 0;
    differences are never truncated.
  * Aggregates of the matched task are pooled over pairs (recall) or instants (false items, staleness), summed
    over the clips (weighting declared in the captions).
Also writes tables/paper_cost_analysis.json (weighted cost from the policy means; kept for the claims registry).

Run:  python s120_paper_tables.py      (standard library only)
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

EVID = Path(__file__).resolve().parents[1]
T = EVID / "tables"
OUT = EVID.parent / "tables"

NAMES = {"HoldLast": "Hold-last", "AoI2": r"AoI-timeout, $\tau=2$~s", "AoI5": r"AoI-timeout, $\tau=5$~s",
         "AoI10": r"AoI-timeout, $\tau=10$~s", "AoI30": r"AoI-timeout, $\tau=30$~s",
         "EpiR1": r"Three-state rule", "EpiR2": r"Three-state rule, $R=2$",
         "EpiPD": r"Epistemic-PD ($\alpha=0.05$)", "Bernoulli": "Existence filter",
         "Persistence": "Persistence filter"}
SHORT = {"HoldLast": "Hold-last", "AoI2": r"AoI $2$~s", "AoI5": r"AoI $5$~s", "AoI10": r"AoI $10$~s",
         "AoI30": r"AoI $30$~s", "EpiR1": "Rule", "EpiPD": "Epistemic-PD", "Bernoulli": "Existence filter",
         "Persistence": "Persistence filter", "EpiR2": r"Rule, $R=2$"}
ORDER = ["HoldLast", "AoI2", "AoI5", "AoI10", "AoI30", "EpiR1", "EpiPD", "Bernoulli"]
ORDER10 = ["HoldLast", "AoI2", "AoI5", "AoI10", "AoI30", "EpiR1", "EpiR2", "EpiPD", "Bernoulli", "Persistence"]
DEN = {"UNW_all": 1185, "NUIS_F": 1185, "OOFA": 4267, "DEL": 5452}
STREAM = {"twin": "Twin (on board)", "h264_500": "H.264, $500$~kbps", "h265_500": "H.265, $500$~kbps",
          "src4k": r"$4$K frames at the video's instants", "raw720": r"$720$p, uncompressed",
          "ref720": r"$720$p reference (crf $12$)", "h264_250": "H.264, $250$~kbps", "h265_250": "H.265, $250$~kbps",
          "h264_1000": "H.264, $1000$~kbps", "h265_1000": "H.265, $1000$~kbps"}
COND = {"lossless": "Lossless", "Ccal": "C2 GE (stress)", "Ccell": "LTE trace", "C1": r"Stress grid",
        "Ctrace_shift": "C2 trace, shifted", "C0": "Lossless", "Ctrace": "C2 trace, aligned", "CGEd": "Range-dependent GE",
        "Ccell_contig": "LTE trace, contiguous losses"}
MODE = {("B", "W1"): r"Tracks, $1$~s", ("B", "W0"): "Tracks, latest", ("R3", "W1"): r"Gate $3^\circ$, $1$~s",
        ("R3", "W0"): r"Gate $3^\circ$, latest", ("R8", "W1"): r"Gate $8^\circ$, $1$~s",
        ("R8", "W0"): r"Gate $8^\circ$, latest"}

NUM = re.compile(r"^\s*(-?[\d.]+)\s*(?:\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\])?")
GEN = []


def rd(path):
    with (T / path).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def fmt(m, lo=None, hi=None, nd=2, ci=True, signed=False, trunc=True):
    """Number with an optional interval in brackets; lower limit truncated at 0 unless trunc=False."""
    m = num(m)
    if m is None:
        return "--"
    sg = "+" if signed else ""

    def one(x):
        t = f"{x:{sg}.{nd}f}"
        return "0." + "0" * nd if t.lstrip("+-") == "0." + "0" * nd else t
    s = f"${one(m)}$"
    lo, hi = num(lo), num(hi)
    if ci and lo is not None and hi is not None:
        if trunc:
            lo = max(0.0, lo)
        if abs(hi - lo) >= 0.5 * 10 ** (-nd):
            s += f" {{\\scriptsize [${one(lo)}$,~${one(hi)}$]}}"
    return s


def br(lo, hi, nd=1, signed=False, curly=False):
    """Second interval (clip bootstrap) in math mode, in braces if curly."""
    sg = "+" if signed else ""
    a, b = (r"\{", r"\}") if curly else ("[", "]")
    return f" {{\\scriptsize {a}${float(lo):{sg}.{nd}f}$,~${float(hi):{sg}.{nd}f}${b}}}"


def cellstr(s, nd=2, ci=True):
    s = (s or "").strip()
    if s in ("", "n/a", "nan"):
        return "--"
    mm = NUM.match(s)
    if not mm:
        return s
    return fmt(mm.group(1), mm.group(2), mm.group(3), nd, ci)


def ivl(s):
    a, b = s.strip().strip("[]").split(",")
    return float(a), float(b)


def write(name, lines, src):
    # the header names the source tables only (no internal team or review identifiers)
    src = re.sub(r"\s*\((?:agents?)\b[^)]*\)", "", src)
    txt = [f"% generated by evidence_20261028/scripts/s120_paper_tables.py from {src}"] + lines
    (OUT / name).write_text("\n".join(txt) + "\n", encoding="utf-8")
    GEN.append(name)
    print(f"wrote tables/{name}")


# ================================================================================================
# Main text: matched video/twin task (agent V4)
# ================================================================================================
def v4_index(path, keycols):
    return {tuple(r[k] for k in keycols): r for r in rd(path)}


# ------------------------------------------------------------------------------------------------
# One inferential criterion (tables/t_v5a_*): hierarchical bootstrap flight -> clip -> replication, TOST at +-5/+-10
# ------------------------------------------------------------------------------------------------
DEC = {"sin diferencia detectada": "no difference detected", "diferencia detectada": "difference detected",
       "equivalente dentro de ±10": r"equivalent within $\pm 10$", "equivalente dentro de ±5": r"equivalent within $\pm 5$"}
CMP = {"h264_500": "gemelo − H.264 500", "h265_500": "gemelo − H.265 500", "h264_250": "gemelo − H.264 250",
       "h265_250": "gemelo − H.265 250", "h264_1000": "gemelo − H.264 1000", "h265_1000": "gemelo − H.265 1000"}


def summ():
    return {(r["family"], r["metric"], r["cond"], r["ident"], r["mem"], r["comparison"]): r
            for r in rd("t_v5a_summary.csv")}


def dcell(point, lo, hi, nd=1):
    """Signed difference with its 95 % hierarchical interval (never truncated)."""
    return fmt(point, lo, hi, nd, signed=True, trunc=False)


def ivl90(lo, hi, nd=1):
    if num(lo) is None or num(hi) is None:
        return "--"
    return f"[${float(lo):+.{nd}f}$,~${float(hi):+.{nd}f}$]"


def tab_v4_task():
    """Levels of recall, precision, F1 and false items; twin minus video with the hierarchical interval and the
    decision of the single criterion. LTE first, then the C2 GE stress link."""
    tk = v4_index("t_v4_task_main.csv", ("clipset", "cond", "stream", "ident", "mem", "metric"))
    sm = summ()
    out = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.5cm}lllllll@{}}", r"\toprule",
           r"Link; identity, memory & Stream & Recall (\%) & Precision (\%) & F1 (\%) & False-item instants (\%) & "
           r"Twin $-$ stream, recall (pp) & Decision \\",
           r"\midrule"]
    blocks = [("LTE", "Ccell", "B", "W1"), ("central", "Ccal", "B", "W1"), ("settings", "Ccal", "R3", "W0")]
    for bi, (fam, c, i, m) in enumerate(blocks):
        for j, s in enumerate(("twin", "h264_500", "h265_500")):
            g = lambda met: fmt(tk[("neutral", c, s, i, m, met)]["mean"], None, None, 1, ci=False)
            if s == "twin":
                d, dec = "--", ""
            else:
                r = sm[(fam, "recall", c, i, m, CMP[s])]
                d, dec = dcell(r["point"], r["hier_lo95"], r["hier_hi95"]), DEC[r["decision"]]
            lab = f"{COND[c]}; {MODE[(i, m)]}" if j == 0 else ""
            out.append(" & ".join([lab, STREAM[s], g("recall"), g("precision"), g("F1"), g("fa_inst"), d, dec]) + r" \\")
        if bi < len(blocks) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_v4_task.tex", out, "tables/t_v4_task_main.csv (levels) and t_v5a_summary.csv (differences)")


def tab_criterion():
    """Single criterion applied to the other comparisons of the matched task (C2 GE stress link unless stated)."""
    sm = summ()
    rad = {(r["kind"], r["cond"], r["mem"], r["variant"], r["stream"], r["metric"]): r for r in rd("t_v5a_radius.csv")}
    ub = {(r["cond"], r["stream"], r["measure"]): r for r in rd("t_v5a_upper_bound.csv")}
    out = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
           r"Comparison (twin $-$ video unless stated) & Difference (pp) & $90\,\%$ interval & $\delta^\ast$ & Decision \\",
           r"\midrule"]

    def row(lab, point, lo, hi, lo9, hi9, dstar, dec):
        ds = "--" if dec == "diferencia detectada" or num(dstar) is None else f"${float(dstar):.1f}$"
        out.append(" & ".join([lab, dcell(point, lo, hi), ivl90(lo9, hi9), ds, DEC[dec]]) + r" \\")

    def srow(lab, key):
        r = sm[key]
        row(lab, r["point"], r["hier_lo95"], r["hier_hi95"], r["hier_lo90"], r["hier_hi90"], r["delta_star"], r["decision"])

    def head(t):
        out.append(r"\multicolumn{5}{@{}l}{\emph{" + t + r"}} \\")

    head(r"Precision and F1 ($500$~kbps; tracks, $1$~s)")
    for met, ml in (("precision", "Precision"), ("F1", "F1")):
        for v, vl in (("h264_500", "H.264"), ("h265_500", "H.265")):
            srow(f"\\quad {ml}, {vl}", ("central", met, "Ccal", "B", "W1", CMP[v]))
    head(r"Video rate (recall; tracks, $1$~s)")
    for k in ("250", "1000"):
        for v, vl in (("h264", "H.264"), ("h265", "H.265")):
            srow(f"\\quad {vl}, ${k}$~kbps", ("rate", "recall", "Ccal", "B", "W1", CMP[f"{v}_{k}"]))
    head(r"Source resolution: $4$K $-$ uncompressed $720$p (lossless, recall)")
    for i, m in (("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0")):
        srow(f"\\quad {MODE[(i, m)]}", ("resolution", "recall", "lossless", i, m, "4K − 720p sin comprimir"))
    head(r"Identity radius and graded recall ($500$~kbps; tracks, $1$~s)")
    for var, vl in (("rad25", r"$25$~m"), ("rad50", r"$50$~m"), ("rad75", r"$75$~m")):
        for v, nm in (("h264_500", "H.264"), ("h265_500", "H.265")):
            r = rad[("diff", "Ccal", "W1", var, v, "recall")]
            row(f"\\quad Radius {vl}, {nm}", r["value"], r["hier_lo95"], r["hier_hi95"], r["hier_lo90"], r["hier_hi90"],
                r["delta_star"], r["decision"])
    for v, nm in (("h264_500", "H.264"), ("h265_500", "H.265")):
        srow(f"\\quad Graded recall, {nm}", ("graded", "recall_g:c35a75", "Ccal", "B", "W1", CMP[v]))
    head(r"Link-caused staleness (\% of instants; tracks)")
    for fam_key, lab in ((("Ccal", "h264_500", "Q_ref, por el enlace"), r"Geometric instants, H.264"),
                         (("Ccal", "h265_500", "Q_ref, por el enlace"), r"Geometric instants, H.265"),
                         (("Ccal", "h265_500", "Q_any, por el enlace"), r"Discovered by either, H.265"),
                         (("C1", "h265_500", "Q_ref, por el enlace"), r"Geometric instants, H.265, stress grid"),
                         (("Ccell", "h265_500", "Q_ref, por el enlace"), r"Geometric instants, H.265, LTE trace")):
        c, v, meas = fam_key
        srow(f"\\quad {lab}", ("stale", meas, c, "B", "W1", CMP[v]))
    head(r"Detector-independent bound: twin $-$ video (\% of pairs)")
    for v, nm in (("h264_500", r"H.264, $500$~kbps"), ("h265_500", r"H.265, $500$~kbps"),
                  ("h264_1000", r"H.264, $1000$~kbps"), ("h265_1000", r"H.265, $1000$~kbps")):
        r = ub[("Ccal", v, "tw_N16 − cur_N16_P30")]
        row(f"\\quad Local PSNR $\\ge 30$~dB, {nm}", r["value"], r["hier_lo95"], r["hier_hi95"], r["hier_lo90"],
            r["hier_hi90"], r["delta_star"], r["decision"])
    for v, nm in (("h264_500", "H.264"), ("h265_500", "H.265")):
        r = ub[("Ccal", v, "tw_N0 − cur_N0_P0")]
        row(f"\\quad Fresh view only, {nm}", r["value"], r["hier_lo95"], r["hier_hi95"], r["hier_lo90"], r["hier_hi90"],
            r["delta_star"], r["decision"])
    out += [r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_criterion.tex", out, "tables/t_v5a_summary.csv, t_v5a_radius.csv and t_v5a_upper_bound.csv")


SHAP_F = [("identidad", "Identity rule (gate on the current picture $\\to$ blind tracks)"),
          ("memoria", "Memory (latest observation $\\to$ $1$~s)"),
          ("detector", "Detector configuration of the video"),
          ("historia", "Twin's track history (whole flight $\\to$ clip)"),
          ("tasa", "Detection rate of the video ($10 \\to 5$~Hz)"),
          ("margen", "Frustum margin ($4^\\circ \\to 0^\\circ$)")]


def tab_shapley():
    rs = {(r["clipset"], r["video"], r["factor"]): r for r in rd("t_v5a_shapley.csv")}
    cols = [("old", "h264_500"), ("old", "h265_500"), ("neutral", "h264_500"), ("neutral", "h265_500")]
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{Four secondary clips} & \multicolumn{2}{c}{Twelve geometry-selected clips} \\",
           r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
           r"Share of the gap removed by matching (pp) & H.264 & H.265 & H.264 & H.265 \\", r"\midrule"]
    for f, lab in SHAP_F:
        cells = []
        for cs, v in cols:
            r = rs[(cs, v, f)]
            # the interval columns refer to the removed share (the sign of the Shapley value changed)
            lo, hi = (r["hier_lo95"], r["hier_hi95"]) if cs == "neutral" else (r["clip_lo95"], r["clip_hi95"])
            cells.append(fmt(r["removed"], lo, hi, 1, signed=True, trunc=False))
        out.append(" & ".join([lab] + cells) + r" \\")
    out.append(r"\midrule")
    cells = []
    for cs, v in cols:
        r = rs[(cs, v, "SUMA")]
        cells.append(f"${float(r['check_g_none']):.1f} \\to {float(r['check_g_all']):.1f}$")
    out.append(" & ".join([r"Gap twin $-$ video: own pipelines $\to$ matched"] + cells) + r" \\")
    cells = []
    for cs, v in cols:
        r = rs[(cs, v, "razón publicada (gemelo/vídeo)")]
        lo, hi = (r["hier_lo95"], r["hier_hi95"]) if cs == "neutral" else (r["clip_lo95"], r["clip_hi95"])
        cells.append(fmt(r["shapley"], lo, hi, 1) + r"$\times$")
    out.append(" & ".join([r"Ratio twin / video with own pipelines"] + cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_shapley.tex", out, "tables/t_v5a_shapley.csv")


def tab_stale_sym():
    sm = summ()
    out = [r"\begin{tabular}{@{}lllllll@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{No in-view support live because of the link (\%)} & \multicolumn{2}{c}{Twin $-$ video (pp), $95\,\%$ hierarchical} \\",
           r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
           r"Link & Twin & H.264 & H.265 & H.264 & H.265 \\", r"\midrule"]
    for c in ("Ccell", "Ctrace_shift", "Ccal", "C1"):
        a = sm[("stale", "Q_ref, por el enlace", c, "B", "W1", CMP["h264_500"])]
        b = sm[("stale", "Q_ref, por el enlace", c, "B", "W1", CMP["h265_500"])]
        out.append(" & ".join([COND[c], f"${float(a['A']):.1f}$", f"${float(a['B']):.1f}$", f"${float(b['B']):.1f}$",
                               dcell(a["point"], a["hier_lo95"], a["hier_hi95"]),
                               dcell(b["point"], b["hier_lo95"], b["hier_hi95"])]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_stale.tex", out, "tables/t_v5a_summary.csv (family stale, instants Q_ref)")


CHV = [("Ccell", "LTE trace, random slots"), ("Ccell_contig", "LTE trace, contiguous losses"),
       ("Ctrace", "C2 trace, aligned"), ("CGEd", "Range-dependent GE"), ("Ctrace_shift", "C2 trace, shifted"),
       ("Ccal", "C2 GE (stress)"), ("C1", "Stress grid")]


def tab_channel_variants():
    al = {(r["condition"], r["flight"]): r for r in rd("t_v5b_channel_alignment.csv")}
    st = {(r["condition"], r["video"]): r for r in rd("t_v5b_channel_stale.csv")}
    fr = {(r["condition"], r["video"]): r for r in rd("t_v5b_channel_frozen.csv")}
    tk = {(r["condition"], r["ident_mem"]): r for r in rd("t_v5b_channel_task.csv")}
    out = [r"\begin{tabular}{@{}llllllll@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{Twin datagrams lost (\%)} & \multicolumn{3}{c}{Link-caused staleness on $Q_T$ (\%)} & "
           r"\multicolumn{2}{c}{Twin $-$ video, recall (pp)} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){7-8}",
           r"Link & all ticks & support in view & twin & H.264 & H.265 & H.264 & H.265 \\", r"\midrule"]
    for c, lab in CHV:
        a = al.get((c, "pooled"))
        la = "--" if a is None else f"${100 * float(a['all_ticks']):.1f}$"
        lv = "--" if a is None else f"${100 * float(a['in_view_ticks']):.1f}$"
        s4, s5 = st[(c, "h264_500")], st[(c, "h265_500")]
        t = tk[(c, "B/W1")]
        out.append(" & ".join([lab, la, lv, f"${float(s4['twin_link_stale_pct']):.2f}$",
                               f"${float(s4['video_disp_stale_pct']):.2f}$", f"${float(s5['video_disp_stale_pct']):.2f}$",
                               f"${float(t['diff_twin_h264_500']):+.1f}$", f"${float(t['diff_twin_h265_500']):+.1f}$"]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_channels.tex", out, "tables/t_v5b_channel_alignment.csv, t_v5b_channel_stale.csv, "
          "t_v5b_channel_task.csv")


def tab_retire_partition():
    r = next(x for x in rd("t_v5b_retire_contingency.csv") if float(x["G_s"]) == 0.0)
    a, b = int(r["in_view_and_new_view (re-entry)"]), int(r["in_view_no_new_view (rest of current pass only)"])
    c, d = int(r["not_in_view_new_view"]), int(r["not_in_view_no_later_view"]) + int(r["not_in_view_later_view_merged_into_current_visit"])
    out = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
           r"Support at $t_{\mathrm{ret}}$ & New view after $t_{\mathrm{ret}}$ & No new view & Total \\", r"\midrule",
           f"In the reference frustum & ${a}$ (re-entry) & ${b}$ (rest of the pass) & ${a + b}$ \\\\",
           f"Not in the reference frustum & ${c}$ & ${d}$ (never in view again) & ${c + d}$ \\\\", r"\midrule",
           f"Total & ${a + c}$ & ${b + d}$ & ${a + b + c + d}$ \\\\", r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_retire_partition.tex", out, "tables/t_v5b_retire_contingency.csv (merge gap 0 s)")


DOE_F = [("dtA", r"$\Delta t_{\mathrm{sync}}$, corridor A"), ("dtB", r"$\Delta t_{\mathrm{sync}}$, corridor B"),
         ("hB", "Tower height (B)"), ("dz", "Terrain elevation offset"), ("dref", r"Reference frustum margin"),
         ("dgs", r"Ground frustum margin"), ("fov", "Vertical field of view"), ("pitch", "Mount pitch offset"),
         ("rid", "On-board identity radius"), ("rsc", "Scoring gate"), ("gwarn", r"$\gamma_{\mathrm{warn}}$")]
DOE_R = [("diff_twin_h265_500_BW1_Ccal", r"Twin $-$ H.265"), ("diff_twin_h264_500_BW1_Ccal", r"Twin $-$ H.264"),
         ("rule_UNW_all", "Rule UNW"), ("rule_NUIS_F", "Rule NUIS"), ("phantom_share_215_pct", "Phantom share"),
         ("rule_live_F_post", "Live conf."), ("breakeven_rule_hold", r"$a^\ast$ rule/hold-last")]


def tab_doe_effects():
    ef = {(r["response"], r["form"], r["term"]): r for r in rd("t_v5b_doe_effects.csv")}
    fit = {(r["response"], r["form"]): r for r in rd("t_v5b_doe_fit.csv")}
    pr = {r["response"]: r for r in rd("t_v5b_doe_propagation.csv")}
    nd = {"breakeven_rule_hold": 2}
    out = [r"\begin{tabular}{@{}l" + "r" * len(DOE_R) + r"@{}}", r"\toprule",
           r"Main effect (coded units) & " + " & ".join(l for _, l in DOE_R) + r" \\", r"\midrule"]

    def eff(resp, term):
        r = ef.get((resp, "M4", term))
        if r is None:
            return "--"
        k = nd.get(resp, 2)
        s = f"${float(r['effect']):+.{k}f}$"
        return s.replace("$", r"$\mathbf{", 1)[:-1] + "}$" if r["relevant"] == "True" else s
    out.append(" & ".join(["Centre of the design"] + [eff(r, "intercept") for r, _ in DOE_R]) + r" \\")
    for t, lab in DOE_F:
        out.append(" & ".join([lab] + [eff(r, t) for r, _ in DOE_R]) + r" \\")
    out.append(r"\midrule")
    out.append(" & ".join([r"$R^2$ / validation $R^2$"] +
                          [f"${float(fit[(r, 'M4')]['R2']):.2f}$ / ${float(fit[(r, 'M4')]['val_R2']):.2f}$" for r, _ in DOE_R]) + r" \\")
    out.append(r"\midrule")
    out.append(" & ".join(["Nominal geometry"] + [f"${float(pr[r]['nominal']):.{nd.get(r, 1)}f}$" for r, _ in DOE_R]) + r" \\")
    out.append(" & ".join(["Median over the runs"] + [f"${float(pr[r]['median']):.{nd.get(r, 1)}f}$" for r, _ in DOE_R]) + r" \\")
    out.append(" & ".join([r"$2.5$th--$97.5$th percentile"] +
                          [f"$[{float(pr[r]['p2.5']):.{nd.get(r, 1)}f}, {float(pr[r]['p97.5']):.{nd.get(r, 1)}f}]$" for r, _ in DOE_R]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_doe_effects.tex", out, "tables/t_v5b_doe_effects.csv, t_v5b_doe_fit.csv and t_v5b_doe_propagation.csv")


def copy_v5_tex(src, name):
    """Supplementary copies of tables written as LaTeX by the V5b scripts; only the comment header is replaced."""
    body = [l for l in (T / src).read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("%")]
    write(name, body, f"tables/{src}")


def supp_criterion_full():
    sm = rd("t_v5a_summary.csv")
    fam_l = {"central": "C2 GE", "settings": "C2 GE", "LTE": "LTE trace", "rate": "C2 GE", "resolution": "Lossless",
             "graded": "C2 GE"}
    met_l = {"recall": "recall", "precision": "precision", "F1": "F1", "net": "hits $-$ false items", "fa_inst": "false-item instants",
             "recall_g:c35a75": "graded recall", "recall_g:rad35": r"graded recall ($35$~m)", "recall:r95c": r"recall, radius $R_{95}(d)$"}
    out = [r"\begin{tabular}{@{}llllllll@{}}", r"\toprule",
           r"Link & Identity, memory & Comparison & Measure & Difference (pp) & $90\,\%$ interval & $\delta^\ast$ & Decision \\",
           r"\midrule"]
    for r in sm:
        if r["family"] not in fam_l:
            continue
        cmpl = r["comparison"].replace("gemelo − ", "twin $-$ ").replace("4K − 720p sin comprimir", r"$4$K $-$ $720$p")
        cmpl = re.sub(r"(\d+)$", r"$\1$", cmpl)
        ds = "--" if r["decision"] == "diferencia detectada" else f"${float(r['delta_star']):.1f}$"
        out.append(" & ".join([fam_l[r["family"]], MODE[(r["ident"], r["mem"])], cmpl, met_l[r["metric"]],
                               dcell(r["point"], r["hier_lo95"], r["hier_hi95"]), ivl90(r["hier_lo90"], r["hier_hi90"]),
                               ds, DEC[r["decision"]]]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_criterion_full.tex", out, "tables/t_v5a_summary.csv")


def supp_radius():
    rad = {(r["kind"], r["cond"], r["mem"], r["variant"], r["stream"], r["metric"]): r for r in rd("t_v5a_radius.csv")}
    var = [("rad25", r"$25$ / $25$~m"), ("rad35", r"$35$ / $35$~m (main)"), ("rad50", r"$50$ / $50$~m"),
           ("rad75", r"$75$ / $75$~m"), ("c35a25", r"$35$ / $25$~m"), ("c35a50", r"$35$ / $50$~m"), ("c35a75", r"$35$ / $75$~m"),
           ("c25a35", r"$25$ / $35$~m"), ("c50a35", r"$50$ / $35$~m"), ("c75a35", r"$75$ / $35$~m"),
           ("r95c", r"$35$~m / $R_{95}(d)$")]
    out = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
           r"Consolidation / assignment radius & Twin (\%) & H.264 (\%) & H.265 (\%) & Twin $-$ H.264 (pp) & Twin $-$ H.265 (pp) \\",
           r"\midrule"]
    for v, lab in var:
        lv = [fmt(rad[("level", "Ccal", "W1", v, s, "recall")]["value"], None, None, 1, ci=False) for s in ("twin", "h264_500", "h265_500")]
        dd = []
        for s in ("h264_500", "h265_500"):
            r = rad[("diff", "Ccal", "W1", v, s, "recall")]
            dd.append(dcell(r["value"], r["hier_lo95"], r["hier_hi95"]))
        out.append(" & ".join([lab] + lv + dd) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_radius.tex", out, "tables/t_v5a_radius.csv")


def supp_upper_bound():
    ub = {(r["cond"], r["stream"], r["measure"]): r for r in rd("t_v5a_upper_bound.csv")}
    out = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
           r"Stream (C2 GE) & Fresh view, support in frame & Local PSNR $\ge 25$~dB & $\ge 30$~dB & $\ge 35$~dB & $\ge 30$~dB, $5$~Hz instants \\",
           r"\midrule"]
    tw = ub[("Ccal", "twin", "tick entregado ≤ 1 s, apoyo en el cuadro, ≥ 16 px")]
    out.append(" & ".join(["Twin (ticks)", fmt(tw["value"], tw["hier_lo95"], tw["hier_hi95"], 1), "--", "--", "--", "--"]) + r" \\")
    for s in ("h264_250", "h264_500", "h264_1000", "h265_250", "h265_500", "h265_1000"):
        g = lambda m: ub[("Ccal", s, m)]
        cells = [fmt(g(m)["value"], g(m)["hier_lo95"], g(m)["hier_hi95"], 1)
                 for m in ("cur_N16_P0", "cur_N16_P25", "cur_N16_P30", "cur_N16_P35", "w1_N16_P30")]
        out.append(" & ".join([STREAM[s]] + cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_upper_bound.tex", out, "tables/t_v5a_upper_bound.csv")


def supp_rates():
    rs = rd("t_v5a_rates_same_basis.csv")
    pose_l = {"JSON (registrado)": "JSON, logged ($221$~B)", "binario mínimo (24 B)": r"binary, $24$~B",
              "binario completo (44 B)": r"binary, $44$~B"}
    hdr_l = {"sin cabeceras": "payload only", "IPv4/UDP 28 B": r"IPv4/UDP ($28$~B)", "IPv4/UDP/RTP 40 B": r"IPv4/UDP/RTP ($40$~B)"}
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r"Stream & Pose & Headers & Mission average (kbps) & Active pass (kbps) \\", r"\midrule"]
    for r in rs:
        if r["arm"] == "gemelo":
            out.append(" & ".join(["Twin", pose_l[r["pose"]], hdr_l[r["headers"]], f"${float(r['total_mission']):.1f}$",
                                   f"${float(r['total_active']):.1f}$"]) + r" \\")
    out.append(r"\midrule")
    vp = {"sin pose (datagramas 19,4 Hz)": "none", "JSON (registrado) (datagramas 19,4 Hz)": r"JSON datagrams, $19.4$~Hz",
          "binario mínimo (24 B) (datagramas 19,4 Hz)": r"binary datagrams, $19.4$~Hz",
          "JSON (registrado) (SEI en banda, 30 Hz)": r"JSON in band (SEI), $30$~Hz",
          "binario mínimo (24 B) (SEI en banda, 30 Hz)": r"binary in band (SEI), $30$~Hz"}
    for r in rs:
        if r["arm"].startswith("vídeo") and r["headers"] != "sin cabeceras":
            s = r["arm"].split()[1]
            out.append(" & ".join([STREAM[s], vp[r["pose"]], r"RTP $40$~B; pose UDP $28$~B" if "datagramas" in r["pose"] else r"RTP $40$~B",
                                   f"${float(r['total_mission']):.0f}$", ""]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_rates.tex", out, "tables/t_v5a_rates_same_basis.csv")


def supp_tile13():
    rs = {(r["clipset"], r["ident"], r["mem"], r["comparison"]): r for r in rd("t_v5a_tile13.csv")
          if r["metric"] == "recall" and r["cond"] == "Ccal"}
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r"Identity, memory & \multicolumn{2}{c}{Twelve clips} & \multicolumn{2}{c}{Thirteen clips} \\",
           r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
           r" & Twin $-$ H.264 & Twin $-$ H.265 & Twin $-$ H.264 & Twin $-$ H.265 \\", r"\midrule"]
    for i, m in (("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0")):
        cells = []
        for cs in ("12 clips", "13 clips (+ tesela 13)"):
            for v in ("gemelo − h264_500", "gemelo − h265_500"):
                r = rs[(cs, i, m, v)]
                cells.append(dcell(r["point"], r["hier_lo95"], r["hier_hi95"]) + (r"$^\ast$" if r["decision"] == "diferencia detectada" else ""))
        out.append(" & ".join([MODE[(i, m)]] + cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_tile13.tex", out, "tables/t_v5a_tile13.csv")


def supp_channel_policies():
    rs = {(r["condition"], r["policy"]): r for r in rd("t_v5b_channel_twin.csv")}
    od = {(r["condition"], r["claim"]): r for r in rd("t_v5b_channel_orders.csv")}
    out = [r"\begin{tabular}{@{}llllllll@{}}", r"\toprule",
           r"Link & Datagram loss (\%) & Live conf. (\%) & Hold-last UNW / UNW$_{\mathrm{loss}}$ & Rule UNW / NUIS & "
           r"Filter UNW / DEL & $a^\ast$ & Filter $-$ rule, UNW (pp) \\", r"\midrule"]
    for c, lab in [("C0", "Lossless")] + [x for x in CHV if x[0] not in ("C1",)]:
        h, e, b = rs[(c, "HoldLast")], rs[(c, "EpiR1")], rs[(c, "Bernoulli")]
        a = rs[(c, "breakeven EpiR1/HoldLast (d=1)")]
        o = od[(c, "Bernoulli - EpiR1, UNW_all")]
        f2 = lambda x: f"${float(x):.2f}$"
        out.append(" & ".join([lab, f"${float(h['datagram_loss_pct']):.2f}$", f"${float(h['live_F_post']):.1f}$",
                               f2(h["UNW_all"]) + " / " + f2(h["UNW_loss"]), f2(e["UNW_all"]) + " / " + f2(e["NUIS_F"]),
                               f2(b["UNW_all"]) + " / " + f2(b["DEL"]), f2(a["UNW_all"]),
                               f"${float(o['diff_pp']):+.2f}$ [${float(o['pass_lo']):.2f}$,~${float(o['pass_hi']):.2f}$]"]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_channel_policies.tex", out, "tables/t_v5b_channel_twin.csv and t_v5b_channel_orders.csv")


def supp_shapley_orders():
    rs = rd("t_v5a_shapley_orders.csv")
    ol = {"orden inverso": "reverse order", "memoria e identidad primero": "memory and identity first"}
    fac = [f for f, _ in SHAP_F]
    flab = {"identidad": "Identity", "memoria": "Memory", "detector": "Detector", "historia": "History",
            "tasa": "Rate", "margen": "Margin"}
    out = [r"\begin{tabular}{@{}lll" + "r" * len(fac) + r"@{}}", r"\toprule",
           r"Clips & Video & Order & " + " & ".join(flab[f] for f in fac) + r" \\", r"\midrule"]
    keys = []
    for r in rs:
        k = (r["clipset"], r["video"], r["order"])
        if k not in keys:
            keys.append(k)
    for cs, v, o in keys:
        d = {r["factor"]: float(r["removed"]) for r in rs if (r["clipset"], r["video"], r["order"]) == (cs, v, o)}
        lab_o = "order of the chain" if o.startswith("orden V4") else ol.get(o, o)
        out.append(" & ".join(["secondary" if cs == "old" else "geometry", STREAM[v], lab_o] +
                              [f"${d[f]:+.1f}$" for f in fac]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_shapley_orders.tex", out, "tables/t_v5a_shapley_orders.csv")


def supp_repeat():
    rs = rd("t_v5b_repeat_perturb.csv")
    lab = {"twin_rule_UNW_all": "Rule UNW (\\% $U_F$)", "twin_rule_NUIS_F": "Rule NUIS (\\% $U_F$)",
           "twin_hold_UNW_all": "Hold-last UNW (\\% $U_F$)", "twin_phantom_share_215_pct": "Phantom share of displayed time (\\%)",
           "twin_rule_live_F_post": "Live confirmation (\\%)", "twin_bern_DEL": "Existence filter DEL (\\% $U$)",
           "twin_breakeven_rule_hold": r"$a^\ast$ rule / hold-last", "twin_n_phantom": "Phantom tracks",
           "task_recall_twin_BW1_Ccal": "Twin recall (tracks, $1$~s)", "task_recall_h265_500_BW1_Ccal": "H.265 recall (tracks, $1$~s)",
           "task_diff_twin_h265_500_BW1_Ccal": r"Twin $-$ H.265 (tracks, $1$~s)", "task_diff_twin_h264_500_BW1_Ccal": r"Twin $-$ H.264 (tracks, $1$~s)",
           "task_diff_twin_h264_500_R3W0_Ccal": r"Twin $-$ H.264 (gate $3^\circ$, latest)",
           "task_diff_twin_h265_500_R3W0_Ccal": r"Twin $-$ H.265 (gate $3^\circ$, latest)"}
    out = [r"\begin{tabular}{@{}lrrrl@{}}", r"\toprule",
           r"Output (C2 GE) & Nominal & Mean of $20$ draws & SD & $2.5$th--$97.5$th percentile \\", r"\midrule"]
    for r in rs:
        out.append(" & ".join([lab[r["output"]], f"${float(r['nominal']):.2f}$", f"${float(r['mean']):.2f}$",
                               f"${float(r['sd']):.2f}$", f"[${float(r['p2.5']):.2f}$,~${float(r['p97.5']):.2f}$]"]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_repeat.tex", out, "tables/t_v5b_repeat_perturb.csv")


DECOMP_STEPS = [("twin link", "Link of the twin"),
                ("instants (twin ticks vs video frames, 4K)", r"Instants: twin ticks vs.\ video frames ($4$K)"),
                ("source resolution (4K vs 720p downscale)", r"Source resolution: $4$K vs.\ $720$p"),
                ("reference compression (crf 12)", r"Compression of the reference (crf $12$)"),
                ("stream compression", r"Compression to $500$~kbps"),
                ("video link", "Link of the video"),
                ("TOTAL twin - video", r"\textbf{Total, twin $-$ video}")]


def tab_v4_decomp():
    rs = rd("t_v4_decomp.csv")
    idx = {}
    for r in rs:
        if r["cond"] == "Ccal" and r["metric"] == "recall":
            st = "stream compression" if r["step"].startswith("stream compression") else r["step"]
            idx[(r["ident"], r["mem"], r["video"], st)] = r
    cols = [("B", "W1", "h264_500"), ("B", "W1", "h265_500"), ("R3", "W0", "h264_500"), ("R3", "W0", "h265_500")]
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{Tracks, $1$~s memory} & \multicolumn{2}{c}{Gate $3^\circ$, latest observation} \\",
           r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
           r"Step of the chain (recall, pp) & H.264 & H.265 & H.264 & H.265 \\", r"\midrule"]
    for st, lab in DECOMP_STEPS:
        cells = []
        for i, m, v in cols:
            r = idx[(i, m, v, st)]
            cells.append(fmt(r["mean"], r["clip_lo"], r["clip_hi"], 1, signed=True, trunc=False))
        if st.startswith("TOTAL"):
            out.append(r"\midrule")
        out.append(" & ".join([lab] + cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_v4_decomp.tex", out, "tables/t_v4_decomp.csv (agent V4, s135), calibrated C2 link")


def tab_v4_stale():
    rs = rd("t_v4_stale.csv")
    idx = {(r["clipset"], r["video"], r["cond"], r["ident"], r["metric"]): r for r in rs if r["arm"] == "video-row"}
    out = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{Twin: no in-view support live (\%)} & \multicolumn{3}{c}{Video: picture older than $1$~s (\%); twin $-$ video, link-caused (pp)} \\",
           r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
           r"Link & total & link-caused & H.264 & H.265 & twin $-$ H.264; twin $-$ H.265 \\", r"\midrule"]
    for c in ("Ccell", "Ctrace_shift", "Ccal", "C1"):
        g = lambda v, met: idx[("neutral", v, c, "B", met)]
        a = g("h264_500", "qt_twin_nl"); b = g("h264_500", "qt_twin_nl_link")
        v4 = g("h264_500", "qt_vid_disp"); v5 = g("h265_500", "qt_vid_disp")
        d4 = g("h264_500", "d_twinnllink_viddisp"); d5 = g("h265_500", "d_twinnllink_viddisp")
        cl = lambda r, nd=1: fmt(r["mean"], r["clip_lo"], r["clip_hi"], nd)
        cd = lambda r: fmt(r["mean"], r["clip_lo"], r["clip_hi"], 1, signed=True, trunc=False)
        out.append(" & ".join([COND[c], cl(a), cl(b), cl(v4), cl(v5), cd(d4) + "; " + cd(d5)]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_v4_stale.tex", out, "tables/t_v4_stale.csv (agent V4, s135), blind tracks, instants Q_T")


def tab_v4_rate():
    rs = {(r["stream"], r["cond"], r["ident"], r["mem"], r["metric"]): r for r in rd("t_v4_rates.csv")}
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{Tracks, $1$~s memory} & \multicolumn{2}{c}{Gate $3^\circ$, latest observation} \\",
           r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
           r"Stream & Recall (\%) & Twin $-$ stream (pp) & Recall (\%) & Twin $-$ stream (pp) \\", r"\midrule"]
    for s in ("twin", "h264_250", "h265_250", "h264_500", "h265_500", "h264_1000", "h265_1000"):
        cells = [STREAM[s]]
        for i, m in (("B", "W1"), ("R3", "W0")):
            r = rs[(s, "Ccal", i, m, "recall")]
            cells.append(fmt(r["mean"], r["clip_lo"], r["clip_hi"], 1))
            if s == "twin":
                cells.append("--")
            else:
                d = rs[(s, "Ccal", i, m, "d_recall_twin_minus")]
                cells.append(fmt(d["mean"], d["clip_lo"], d["clip_hi"], 1, signed=True, trunc=False))
        out.append(" & ".join(cells) + r" \\")
        if s == "twin":
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_v4_rate.tex", out, "tables/t_v4_rates.csv (agent V4, s135), calibrated C2 link")


# ================================================================================================
# Main text: display policies (agents T4, R, T5)
# ================================================================================================
def tab_policies():
    """LTE trace, aligned C2 trace and the C2 GE stress link side by side (point values; channel intervals in the
    supplementary tables); unsupported entities shown without a warning on the GE link."""
    par = {(r["condition"], r["policy"]): r for r in rd("t_twinB_pareto.csv")}
    cell = {(r["condition"], r["policy"], r["metric"]): r for r in rd("t_cell_twin_main.csv")}
    ph = {(r["condition"], r["policy"]): r for r in rd("t_t5_phantom_objective.csv")}
    ctr = {(r["condition"], r["policy"]): r for r in rd("t_v5b_channel_twin.csv")}
    out = [r"\begin{tabular}{@{}l" + "r" * 13 + r"@{}}", r"\toprule",
           r" & \multicolumn{4}{c}{LTE trace (DUCC, pooled)} & \multicolumn{2}{c}{C2 trace, aligned} & "
           r"\multicolumn{7}{c}{C2 GE stress link ($p=0.058$, $T_B=2.39$~s)} \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(l){8-14}",
           r"Policy & UNW & NUIS & OOFA & DEL & UNW & UNW$_{\mathrm{loss}}$ & UNW & UNW$_{\mathrm{loss}}$ & NUIS & OOFA & DEL & "
           r"Loss silences & PH \\",
           r" & (\% $U_F$) & (\% $U_F$) & (\% $U_O$) & (\% $U$) & (\% $U_F$) & (\% $U_F$) & (\% $U_F$) & (\% $U_F$) & "
           r"(\% $U_F$) & (\% $U_O$) & (\% $U$) & warned (\%) & (proxy-s) \\",
           r"\midrule"]
    p2 = lambda x: fmt(x, None, None, 2, ci=False)
    for p in ORDER:
        r = par[("Ccal", p)]
        w = r["ep_loss_warned_pooled_pct"]
        wc = "--" if w in ("", "n/a") else f"${float(w):.1f}$"
        q = ph[("Ccal", p)]
        phc = f"${float(q['PH_unwarned_s']):.0f}$"
        cc = [p2(cell[("Ccell", p, m)]["mean_rollouts"]) for m in ("UNW_all", "NUIS_F", "OOFA", "DEL")]
        t = ctr.get(("Ctrace", p))
        tc = ["--", "--"] if t is None else [p2(t["UNW_all"]), p2(t["UNW_loss"])]
        gm = [p2(lead_num(r[k])) for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL")]
        out.append(" & ".join([NAMES[p]] + cc + tc + gm + [wc, phc]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_policies.tex", out, "tables/t_cell_twin_main.csv, t_v5b_channel_twin.csv, t_twinB_pareto.csv "
          "and t_t5_phantom_objective.csv")


def lead_num(s):
    mm = NUM.match((s or "").strip())
    return mm.group(1) if mm else None


ORDERS = [  # (policy_q, policy_p, metric) as in t_t5_claims.csv, label
    ("HoldLast", "EpiR1", "UNW_all", r"Hold-last $-$ rule, UNW"),
    ("HoldLast", "EpiR1", "UNW_loss", r"Hold-last $-$ rule, UNW$_{\mathrm{loss}}$"),
    ("Bernoulli", "HoldLast", "UNW_all", r"Existence filter $-$ hold-last, UNW"),
    ("Bernoulli", "EpiR1", "DEL", r"Existence filter $-$ rule, DEL"),
    ("EpiPD", "EpiR1", "UNW_all", r"Epistemic-PD $-$ rule, UNW"),
    ("AoI2", "AoI30", "DEL", r"AoI $2$~s $-$ AoI $30$~s, DEL"),
    ("AoI30", "AoI2", "OOFA", r"AoI $30$~s $-$ AoI $2$~s, OOFA"),
    ("Bernoulli", "EpiR1", "UNW_all", r"Existence filter $-$ rule, UNW"),
    ("AoI30", "Bernoulli", "OOFA", r"AoI $30$~s $-$ existence filter, OOFA"),
    ("Bernoulli", "EpiR1", "NUIS_F", r"Existence filter $-$ rule, NUIS"),
    ("Bernoulli", "EpiR1", "OOFA", r"Existence filter $-$ rule, OOFA"),
    ("AoI30", "Bernoulli", "DEL", r"AoI $30$~s $-$ existence filter, DEL"),
    ("AoI30", "EpiR1", "NUIS_F", r"AoI $30$~s $-$ rule, NUIS"),
]


def tab_orders():
    rs = {(r["condition"], r["policy_q"], r["policy_p"], r["metric"]): r for r in rd("t_t5_claims.csv")}
    out = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
           r"Paired difference (pp) & $\Delta$ & Channel CI & Between passes & Leave one flight out & Sign \\",
           r"\midrule"]
    first_emp = True
    for q, p, m, lab in ORDERS:
        r = rs[("Ccal", q, p, m)]
        struct = r["sign_by_construction"] == "True"
        if not struct and first_emp:
            out.append(r"\midrule")
            first_emp = False
        surv = r["survives_pass_and_lofo"] == "True"
        robust = r["robust_hier"] == "True"
        if struct:
            sign = "by design" + (", robust" if robust else "")
        else:
            sign = ("survives" + (", robust" if robust else "")) if surv else "does not survive"
        c = [ivl(r[k]) for k in ("channel_ci", "pass_ci", "lofo_range")]
        cc = [f"[${a:.2f}$,~${b:.2f}$]" for a, b in c]
        out.append(" & ".join([lab, f"${float(r['diff_q_minus_p']):.2f}$"] + cc + [sign]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_orders.tex", out, "tables/t_t5_claims.csv (agent T5, s141), calibrated C2 link")


def _seq(s):
    seq = json.loads(s)
    return seq


def tab_cost():
    be = rd("t_t5_breakeven.csv")
    ph = rd("t_t5_phantom_cost.csv")
    def named(cond, kind):
        return next(r for r in be if r["variant"] == "paper" and r["condition"] == cond and r["kind"] == kind)
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r"Break-even weight of a warning, $a^\ast$ & Link & Point & Between passes & Hierarchical \\", r"\midrule"]
    for cond, kind, lab in (("Ccal", "named EpiR1 vs HoldLast", "Rule vs.\\ hold-last"),
                            ("Ccal", "named EpiPD vs EpiR1", "Epistemic-PD vs.\\ rule"),
                            ("Ccal", "named AoI30 vs EpiR1", r"AoI $30$~s vs.\ rule ($d=0.1$)"),
                            ("Ccell", "named EpiR1 vs HoldLast", "Rule vs.\\ hold-last")):
        r = named(cond, kind)
        a, b = ivl(r["pass_ci"]); c, d = ivl(r["hier_ci"])
        out.append(" & ".join([lab, COND[cond], f"${float(r['value']):.2f}$", f"[${a:.2f}$,~${b:.2f}$]",
                               f"[${c:.2f}$,~${d:.2f}$]"]) + r" \\")
    out += [r"\midrule", r"\multicolumn{5}{@{}l}{Cheapest policy as the weight of a warning $a$ grows, C2 stress link (break-even weights in parentheses)} \\",
            r"\midrule"]
    def exact_seq(rows):
        bes = [r for r in rows if r["kind"].startswith("breakeven ")]
        pts = next(r for r in rows if r["kind"] == "point_sequence_s120_grid")
        seq = _seq(pts["value"])
        parts = [SHORT[seq[0][1]]]
        for r in bes:
            x, y = r["kind"].split(" ", 1)[1].split("->")
            parts.append(f"({float(r['value']):.2f}) {SHORT[y]}")
        return r" $\to$ ".join(parts)
    for f, d in (("0", "1.0"), ("0", "0.1"), ("0.5", "1.0"), ("0.5", "10.0"), ("1.0", "1.0")):
        if f == "0":
            rows = [r for r in be if r["variant"] == "paper" and r["condition"] == "Ccal" and r["d"] == d]
        else:
            v = f"PH_f={f}_g=0"
            rows = [r for r in ph if r["variant"] == v and r["condition"] == "Ccal" and r["d"] == d]
        lab = f"$f={float(f):g}$, $d={float(d):g}$"
        out.append(r"\multicolumn{5}{@{}l}{" + lab + ": " + exact_seq(rows) + r"} \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_cost.tex", out, "tables/t_t5_breakeven.csv and t_t5_phantom_cost.csv (agent T5, s141, s142)")


RET = ["HoldLast", "AoI2", "AoI30", "EpiR1", "EpiPD", "Bernoulli"]


def tab_retire():
    rs = {(r["condition"], r["policy"]): r for r in rd("t_t5_retire.csv")}
    old = {(r["condition"], r["policy"]): r for r in rd("t_twinB_retire.csv")}
    out = [r"\begin{tabular}{@{}lllllllll@{}}", r"\toprule",
           r" & \multicolumn{4}{c}{On screen after the retirement (s per event)} & Deleted & \multicolumn{2}{c}{Flagged after $t_{\mathrm{ret}}$: retired / placebo} & DEL, not \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){7-8}",
           r"Policy & unwarned & of it in view & warned & total & before $t_{\mathrm{ret}}$ (\%) & events (\%) & in-view time (\%) & retired (\% $U$) \\",
           r"\midrule"]
    for p in RET:
        r = rs[("Ccal", p)]
        o = old[("Ccal", p)]
        f = lambda k, nd=1: f"${float(r[k]):.{nd}f}$"
        out.append(" & ".join([NAMES[p] if p != "Bernoulli" else "Existence filter", f("fp_unwarned_s"), f("fp_unwarned_in_fov_s"),
                               f("on_screen_warned_s"), f("on_screen_total_s"), f("pre_deleted_pct"),
                               f"{f('sensitivity_pct')} / {f('false_alarm_placebo_pct')}",
                               f"{f('flag_in_fov_share_retired_pct')} / {f('flag_in_fov_share_placebo_pct')}",
                               cellstr(o["static_DEL"], 1, ci=False)]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("paper_tab_retire.tex", out, "tables/t_t5_retire.csv (agent T5, s143) and t_twinB_retire.csv (agent T4, static DEL)")


# ================================================================================================
# Weighted-cost analysis from the policy means (kept for the claims registry)
# ================================================================================================
def cost_analysis():
    par = {(r["condition"], r["policy"]): r for r in rd("t_twinB_pareto.csv")}
    cell = {(r["condition"], r["policy"], r["metric"]): r for r in rd("t_cell_twin_main.csv")}

    def counts(cond, p):
        if cond == "Ccell":
            v = {m: float(cell[(cond, p, m)]["mean_rollouts"]) for m in DEN}
        else:
            v = {m: float(par[(cond, p)][m + "_mean"]) for m in DEN}
        return {m: v[m] / 100 * DEN[m] for m in DEN}

    res = {"definition": ("cost = n_UNW + a*(n_NUIS + n_OOFA) + d*n_DEL, counts of support-ticks per run (mean over "
                          "replications); an unwarned stale in-view support-tick costs 1; a = cost of a warning, "
                          "d = cost of a deleted support-tick; policies EpiR2 and Persistence excluded "
                          "(indistinguishable from EpiR1 and Bernoulli); exact break-evens with bootstrap intervals "
                          "in t_t5_breakeven.csv"),
           "counts": {}, "winners": {}}
    pols = [p for p in ORDER]
    agrid = [round(10 ** (k / 20), 4) for k in range(-40, 41)]
    for cond in ("Ccal", "Ccell"):
        cnt = {p: counts(cond, p) for p in pols}
        res["counts"][cond] = {p: {m: round(c[m], 2) for m in c} for p, c in cnt.items()}
        for d in (0.01, 0.1, 1.0, 10.0):
            seq = []
            for a in agrid:
                cost = {p: c["UNW_all"] + a * (c["NUIS_F"] + c["OOFA"]) + d * c["DEL"] for p, c in cnt.items()}
                best = min(cost, key=cost.get)
                if not seq or seq[-1][1] != best:
                    seq.append([a, best])
            res["winners"][f"{cond}|d={d}"] = seq
        r1, pd, hl = cnt["EpiR1"], cnt["EpiPD"], cnt["HoldLast"]
        def be(x, y):
            dw = (x["NUIS_F"] + x["OOFA"]) - (y["NUIS_F"] + y["OOFA"])
            return (y["UNW_all"] - x["UNW_all"]) / dw if dw else math.inf
        res[f"{cond}|a_breakeven_EpiR1_vs_HoldLast"] = round(be(r1, hl), 3)
        res[f"{cond}|a_breakeven_EpiPD_vs_HoldLast"] = round(be(pd, hl), 3)
        res[f"{cond}|a_breakeven_EpiPD_vs_EpiR1"] = round(be(pd, r1), 3)
    (OUT / "paper_cost_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (T / "paper_cost_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


# ================================================================================================
# Supplementary material
# ================================================================================================
def supp_v4_full():
    """Two tables: (a) every identity/memory mode on the C2 stress link; (b) other links and the lossless chain."""
    a = [("Ccal", i, m, ("twin", "h264_500", "h265_500"))
         for i, m in (("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0"), ("R8", "W1"))]
    b = [(c, i, m, ("twin", "h264_500", "h265_500")) for c in ("Ccell", "Ctrace_shift", "C1")
         for i, m in (("B", "W1"), ("R3", "W0"))]
    b += [("lossless", i, m, ("twin", "src4k", "raw720", "ref720", "h264_500", "h265_500"))
          for i, m in (("B", "W1"), ("R3", "W0"))]
    _supp_v4_full(a, "supp_tab_v4_full_a.tex")
    _supp_v4_full(b, "supp_tab_v4_full_b.tex")


def _supp_v4_full(blocks, name):
    tk = v4_index("t_v4_task_main.csv", ("clipset", "cond", "stream", "ident", "mem", "metric"))
    out = [r"\begin{tabular}{@{}lllllll@{}}", r"\toprule",
           r"Link & Identity, memory & Stream & Recall (\%) & Precision (\%) & F1 (\%) & Instants with a false item (\%) \\",
           r"\midrule"]
    for bi, (c, i, m, ss) in enumerate(blocks):
        for j, s in enumerate(ss):
            def cl(met):
                r = tk[("neutral", c, s, i, m, met)]
                ch = fmt(r["mean"], r["chan_lo"], r["chan_hi"], 1)
                if num(r["clip_lo"]) is not None:
                    ch += br(max(0.0, float(r['clip_lo'])), r['clip_hi'], curly=True)
                return ch
            out.append(" & ".join([COND[c] if j == 0 else "", MODE[(i, m)] if j == 0 else "", STREAM[s],
                                   cl("recall"), cl("precision"), cl("F1"), cl("fa_inst")]) + r" \\")
        if bi < len(blocks) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    write(name, out, "tables/t_v4_task_main.csv (agent V4, s135)")


def supp_v4_diff():
    df = v4_index("t_v4_diff_main.csv", ("clipset", "cond", "video", "ident", "mem", "metric"))
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r"Link & Identity, memory & Video & Twin $-$ video, recall (pp) & Twin $-$ video, F1 (pp) \\", r"\midrule"]
    rows = []
    for c in ("lossless", "Ccell", "Ctrace_shift", "Ccal", "C1"):
        for i, m in (("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0"), ("R8", "W1")):
            if ("neutral", c, "h264_500", i, m, "recall") in df:
                rows.append((c, i, m))
    last = None
    for c, i, m in rows:
        if last is not None and c != last:
            out.append(r"\midrule")
        for j, v in enumerate(("h264_500", "h265_500")):
            def cl(met):
                r = df[("neutral", c, v, i, m, met)]
                s = fmt(r["mean"], r["chan_lo"], r["chan_hi"], 1, signed=True, trunc=False)
                s += br(r['clip_lo'], r['clip_hi'], signed=True, curly=True) + f" ({r['clip_pos']}/{r['clip_neg']})"
                return s
            out.append(" & ".join([COND[c] if (j == 0 and c != last) else "", MODE[(i, m)] if j == 0 else "",
                                   STREAM[v], cl("recall"), cl("F1")]) + r" \\")
            last = c
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_v4_diff.tex", out, "tables/t_v4_diff_main.csv (agent V4, s135)")


SENS = [("main", "Main analysis"), ("delta4", r"True frustum with $\delta=4^\circ$"),
        ("hB35", r"Corridor~B towers at $35$~m"), ("hB45", r"Corridor~B towers at $45$~m"),
        ("dtB+0.5", r"$\Delta t_{\mathrm{sync}}$ of the Corridor~B flight $+0.5$~s"),
        ("dtB-0.5", r"$\Delta t_{\mathrm{sync}}$ of the Corridor~B flight $-0.5$~s"),
        ("dtB-1.0", r"$\Delta t_{\mathrm{sync}}$ of the Corridor~B flight $-1$~s")]


def supp_v4_sens():
    rs = rd("t_v4_sens.csv")
    idx = {(r["variant"], r["scope"], r["cond"], r["ident"], r["mem"], r["stream"], r["metric"]): r for r in rs}
    out = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
           r"Variant (12 clips, C2 stress link) & Identity, memory & Twin (\%) & H.264 (\%) & H.265 (\%) & Twin $-$ H.264; twin $-$ H.265 (pp) \\",
           r"\midrule"]
    for k, (v, lab) in enumerate(SENS):
        for j, (i, m) in enumerate((("B", "W1"), ("R3", "W0"))):
            g = lambda s, met: idx.get((v, "all neutral", "Ccal", i, m, s, met))
            tw, h4, h5 = g("twin", "recall"), g("h264_500", "recall"), g("h265_500", "recall")
            d4 = g("h264_500", "d_recall_twin_minus")
            d5 = g("h265_500", "d_recall_twin_minus")
            if tw is None:
                continue
            def dd(r):
                if r is None:
                    return "--"
                return fmt(r["mean"], None, None, 1, ci=False, signed=True) + \
                    br(r['clip_lo'], r['clip_hi'], signed=True)
            out.append(" & ".join([lab if j == 0 else "", MODE[(i, m)], fmt(tw["mean"], None, None, 1, False),
                                   fmt(h4["mean"], None, None, 1, False), fmt(h5["mean"], None, None, 1, False),
                                   dd(d4) + "; " + dd(d5)]) + r" \\")
        if k < len(SENS) - 1:
            out.append(r"\addlinespace")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_v4_sens.tex", out, "tables/t_v4_sens.csv (agent V4, s135)")


BRIDGE_LAB = {
    "published video (V3 detector, R3, current, 10 Hz, delta 4)":
        r"Video scored with its own pipeline: YOLOE at $640$~px, gate $3^\circ$, current picture, $10$~Hz, $\delta=4^\circ$",
    "frustum delta 0": r"$\delta = 0$",
    "matched detector (LOFO+YOLOE, imgsz 1280)": r"Same detector as the twin ($1280$~px, two models)",
    "5 Hz detection": r"$5$~Hz",
    "blind tracks (B)": "Blind tracks for the video too",
    "1 s memory (matched video, B/W1)": r"$1$~s memory: matched video",
    "published twin (T4 tracks, whole flight, delta 4)": r"Twin with whole-flight tracks, $\delta=4^\circ$",
    "window-only tracks (matched twin, B/W1)": "Tracks limited to the clip: matched twin",
}


def supp_v4_bridge():
    rs = [r for r in rd("t_v4_bridge.csv") if r["cond"] == "Ccal"]
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r"Clips & Arm and scoring step (C2 stress link) & Recall vs.\ H.264 (\%) & Recall vs.\ H.265 (\%) & Step (pp), H.264; H.265 \\",
           r"\midrule"]
    for cs, lab in (("secondary", "Four secondary clips"), ("neutral", "Twelve geometry-selected clips")):
        first = True
        for arm in ("video", "twin"):
            steps = [r["step"] for r in rs if r["clipset"] == cs and r["arm"] == arm and r["video"] == "h264_500"]
            for st in steps:
                a = next(r for r in rs if r["clipset"] == cs and r["arm"] == arm and r["video"] == "h264_500" and r["step"] == st)
                b = next(r for r in rs if r["clipset"] == cs and r["arm"] == arm and r["video"] == "h265_500" and r["step"] == st)
                dl = "--" if not a["step_delta"] else (fmt(a["step_delta"], None, None, 1, False, signed=True) + "; " +
                                                       fmt(b["step_delta"], None, None, 1, False, signed=True))
                out.append(" & ".join([lab if first else "", ("Video: " if arm == "video" else "Twin: ") + BRIDGE_LAB[st],
                                       fmt(a["recall"], None, None, 1, False), fmt(b["recall"], None, None, 1, False), dl]) + r" \\")
                first = False
        if cs == "secondary":
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_v4_bridge.tex", out, "tables/t_v4_bridge.csv (agent V4, s135)")


def supp_v4_secondary():
    tk = v4_index("t_v4_task_secondary.csv", ("clipset", "cond", "stream", "ident", "mem", "metric"))
    df = v4_index("t_v4_diff_secondary.csv", ("clipset", "cond", "video", "ident", "mem", "metric"))
    out = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
           r"Link & Identity, memory & Twin (\%) & H.264 (\%) & H.265 (\%) & Twin $-$ H.264; twin $-$ H.265 (pp) \\", r"\midrule"]
    for c, i, m in (("Ccal", "B", "W1"), ("Ccal", "R3", "W1"), ("Ccal", "R3", "W0"), ("Ccell", "B", "W1")):
        g = lambda s: tk[("secondary", c, s, i, m, "recall")]
        cl = lambda r: fmt(r["mean"], r["clip_lo"], r["clip_hi"], 1)
        dd = lambda v: (lambda r: fmt(r["mean"], r["clip_lo"], r["clip_hi"], 1, signed=True, trunc=False))(df[("secondary", c, v, i, m, "recall")])
        out.append(" & ".join([COND[c], MODE[(i, m)], cl(g("twin")), cl(g("h264_500")), cl(g("h265_500")),
                               dd("h264_500") + "; " + dd("h265_500")]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_v4_secondary.tex", out, "tables/t_v4_task_secondary.csv and t_v4_diff_secondary.csv (agent V4, s135)")


def supp_video_streams():
    vm = {(r["condition"], r["stream"], r["metric"], r["clips"], r["weight"]): r for r in rd("t_cell_video_means.csv")}
    streams = [("h264", "H.264"), ("h265", "H.265"), ("h264ir", "H.264, intra refresh"), ("h264fec", "H.264 + RS code")]
    out = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
           r"Link & Stream & Own-reference task (\%) & Frozen frames (\%) & Picture older than $1$~s (\%) & PSNR-Y $<30$~dB (\%) \\",
           r"\midrule"]
    for cond in ("Ccal", "Ccell"):
        for j, (s, name) in enumerate(streams):
            t = vm[(cond, s, "recall_fresh_pct", "ALL4", "PW")]
            fr = vm[(cond, s, "frozen_pct", "ALL4", "EW")]
            st = vm[(cond, s, "stale_new_pct", "ALL4", "EW")]
            cr = vm.get((cond, s, "corrupt30_pct", "ALL4", "EW"))
            out.append(" & ".join([COND[cond] if j == 0 else "", name, fmt(t["mean"], t["lo"], t["hi"], 1),
                                   fmt(fr["mean"], fr["lo"], fr["hi"], 1), fmt(st["mean"], st["lo"], st["hi"], 1),
                                   fmt(cr["mean"], cr["lo"], cr["hi"], 1) if cr else "--"]) + r" \\")
        if cond == "Ccal":
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_video_streams.tex", out, "tables/t_cell_video_means.csv (agents V3, R)")


def supp_rate():
    rows = {(r["condition"], r["kbps"], r["stream"], r["metric"], r["clips"], r["weight"]): r for r in rd("t_videoW_rate.csv")}
    names = [("h264", "H.264"), ("h265", "H.265"), ("h264ir", "H.264, intra refresh"), ("h264fec", "H.264 + RS code")]
    out = [r"\begin{tabular}{@{}llllllll@{}}", r"\toprule",
           r" & & \multicolumn{3}{c}{Own-reference task, pooled (\%)} & \multicolumn{3}{c}{Actual rate (kbps)} \\",
           r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
           r"Link & Stream & $250$~kbps & $500$~kbps & $1000$~kbps & $250$ & $500$ & $1000$ \\",
           r"\midrule"]
    for cond, lab in (("Ccal", "C2 stress (GE)"), ("C1", "Stress grid")):
        for j, (s, n) in enumerate(names):
            cells = []; act = []
            for k in ("250", "500", "1000"):
                r = rows[(cond, k, s, "recall_fresh_pct", "ALL4", "PW")]
                cells.append(fmt(r["mean"], r["lo"], r["hi"], 1))
                act.append(f"${float(r['actual_kbps_mean4']):.0f}$")
            out.append(" & ".join([lab if j == 0 else "", n] + cells + act) + r" \\")
        out.append(r"\midrule")
    for j, (s, n) in enumerate(names):
        r = [rows[("Ccal", k, s, "recall_fresh_pct", "ALL4", "PW")]["lossless"] for k in ("250", "500", "1000")]
        out.append(" & ".join(["Lossless" if j == 0 else "", n] + [fmt(x, None, None, 1, False) for x in r] + ["", "", ""]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_rate.tex", out, "tables/t_videoW_rate.csv (agent V3)")


def supp_residual():
    rows = {(r["metric"], r["stream"], r["p_good"]): r for r in rd("t_videoW_residual.csv")
            if r["clips"] == "ALL4" and r["weight"] == ("PW" if r["metric"] == "recall_fresh_pct" else "EW")}
    names = [("h264", "H.264"), ("h265", "H.265"), ("h264ir", "H.264, intra refresh"), ("h264fec", "H.264 + RS code")]
    mets = [("frozen_pct", "Frozen"), ("stale_new_pct", "Older than $1$~s"), ("stale_int_pct", "No intact picture"),
            ("corrupt30_pct", "PSNR-Y $<30$~dB"), ("slice_loss_pct", "Slice loss"), ("recall_fresh_pct", "Task")]
    out = [r"\begin{tabular}{@{}ll" + "l" * len(mets) + r"@{}}", r"\toprule",
           r"$p_G$ & Stream & " + " & ".join(m[1] for m in mets) + r" \\", r"\midrule"]
    for i, pg in enumerate(("0.0", "0.0056", "0.02")):
        for j, (s, n) in enumerate(names):
            cells = []
            for m, _ in mets:
                r = rows.get((m, s, pg))
                cells.append("--" if r is None else fmt(r["mean"], None, None, 1, False))
            lab = {"0.0": "$0$", "0.0056": r"$0.56\,\%$", "0.02": r"$2\,\%$"}[pg]
            out.append(" & ".join([lab if j == 0 else "", n] + cells) + r" \\")
        if i < 2:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_residual.tex", out, "tables/t_videoW_residual.csv (agent V3)")


def supp_policies(conds, name, src_note=""):
    par = {(r["condition"], r["policy"]): r for r in rd("t_twinB_pareto.csv")}
    labels = {"Ccal": "C2 stress (GE)", "Ctrace_shift": "C2 outage trace, shifted",
              "C1": r"Stress grid ($p=0.15$, $T_B=1.03$~s)", "Cstress": r"Worst measured flight ($p=0.246$, $T_B=3.96$~s)",
              "C0": "Lossless"}
    out = [r"\begin{tabular}{@{}llllllllll@{}}", r"\toprule",
           r"Link & Policy & Live after disc. & UNW & UNW$_{\mathrm{loss}}$ & NUIS & OOFA & DEL & IDS & TTW$_{\mathrm{loss}}$ \\",
           r" & & (\% $U_F^{\mathrm{post}}$) & (\% $U_F$) & (\% $U_F$) & (\% $U_F$) & (\% $U_O$) & (\% $U$) & (\% $U$) & (s) \\",
           r"\midrule"]
    for i, cond in enumerate(conds):
        for j, p in enumerate(ORDER):
            r = par[(cond, p)]
            live = cellstr(r["live_F_post"], 1) if p == "HoldLast" else ""
            out.append(" & ".join([labels[cond] if j == 0 else "", NAMES[p], live, cellstr(r["UNW_all"]),
                                   cellstr(r["UNW_loss"]), cellstr(r["NUIS_F"]), cellstr(r["OOFA"]), cellstr(r["DEL"]),
                                   cellstr(r["AOII"]), cellstr(r["TTW_loss_mean_s"], 2, ci=False)]) + r" \\")
        if i < len(conds) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    write(name, out, "tables/t_twinB_pareto.csv (agent T4)" + src_note)


def supp_cell():
    cell = {(r["condition"], r["policy"], r["metric"]): r for r in rd("t_cell_twin_main.csv")}
    labels = {"Ccell": "LTE trace, pooled", "Ccell_C": "LTE trace, site C"}
    out = [r"\begin{tabular}{@{}llllllll@{}}", r"\toprule",
           r"Link & Policy & Live after disc. & UNW & UNW$_{\mathrm{loss}}$ & NUIS & OOFA & DEL \\",
           r" & & (\% $U_F^{\mathrm{post}}$) & (\% $U_F$) & (\% $U_F$) & (\% $U_F$) & (\% $U_O$) & (\% $U$) \\",
           r"\midrule"]
    for i, cond in enumerate(("Ccell", "Ccell_C")):
        for j, p in enumerate(ORDER):
            def c(m, ci=True):
                x = cell[(cond, p, m)]
                return fmt(x["mean_rollouts"], x["channel_ci95_lo"], x["channel_ci95_hi"], 2, ci)
            live = c("live_F_post") if p == "HoldLast" else ""
            out.append(" & ".join([labels[cond] if j == 0 else "", NAMES[p], live, c("UNW_all"), c("UNW_loss"),
                                   c("NUIS_F"), c("OOFA"), c("DEL")]) + r" \\")
        if i == 0:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_policies_cell.tex", out, "tables/t_cell_twin_main.csv (agent R)")


def supp_ci_between():
    rows = {(r["policy"], r["metric"]): r for r in rd("t_twinB_ci_between.csv") if r["condition"] == "Ccal"}
    sel = [("EpiR1", "live_F_post", "Live confirmation after discovery (\\% $U_F^{\\mathrm{post}}$)"),
           ("EpiR1", "UNW_all", "Three-state rule: UNW (\\% $U_F$)"),
           ("EpiR1", "NUIS_F", "Three-state rule: NUIS (\\% $U_F$)"),
           ("EpiR1", "OOFA", "Three-state rule: OOFA (\\% $U_O$)"),
           ("HoldLast", "UNW_all", "Hold-last: UNW (\\% $U_F$)"),
           ("HoldLast", "UNW_loss", "Hold-last: UNW$_{\\mathrm{loss}}$ (\\% $U_F$)"),
           ("Bernoulli", "UNW_all", "Existence filter: UNW (\\% $U_F$)"),
           ("Bernoulli", "OOFA", "Existence filter: OOFA (\\% $U_O$)"),
           ("Bernoulli", "DEL", "Existence filter: DEL (\\% $U$)")]
    out = [r"\begin{tabular}{@{}lrlll@{}}", r"\toprule",
           r"Measure (C2 stress link) & Mean & Channel CI & Between passes (clusters) & Between flights (clusters) \\",
           r"\midrule"]
    for p, m, lab in sel:
        r = rows[(p, m)]
        def ci(s):
            lo, hi = s.strip("[]").split(", ")
            return f"[{max(0.0, float(lo)):.2f},~{float(hi):.2f}]"
        out.append(" & ".join([lab, f"${float(r['mean_rollouts']):.2f}$", ci(r["channel_ci95"]),
                               f"{ci(r['pass_boot_ci95'])} ({r['n_pass_clusters']})",
                               f"{ci(r['flight_boot_ci95'])} ({r['n_flight_clusters']})"]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_ci_between.tex", out, "tables/t_twinB_ci_between.csv (agent T4)")


def supp_classes():
    rows = [r for r in rd("t_twinB_display_classes.csv") if r["condition"] == "Ccal"]
    by = {(r["policy"], r["class"]): r for r in rows}
    cls = {"assigned": "surveyed support", "duplicate": "duplicate track", "phantom": "phantom track"}
    out = [r"\begin{tabular}{@{}llrrrrrl@{}}", r"\toprule",
           r"Policy & Class & Tracks & Proxy-s $\le 215$~m & LIVE (\%) & Warning (\%) & Retained (\%) & Share of displayed (\%) \\",
           r"\midrule"]
    for p in ("EpiR1", "HoldLast", "Bernoulli", "AoI5", "AoI30"):
        first = True
        for c in ("assigned", "duplicate", "phantom"):
            r = by[(p, c)]
            ci = r["share_of_displayed_215_ci95"].strip("[]").split(", ") if r["share_of_displayed_215_ci95"] else (None, None)
            out.append(" & ".join([NAMES[p] if first else "", cls[c], f"{float(r['n_tracks']):.0f}",
                                   f"{float(r['proxy_s_215']):.0f}",
                                   f"{float(r['share_LIVE']):.1f}", f"{float(r['share_WARN']):.1f}",
                                   f"{float(r['share_RET']) + float(r['share_PEND'] or 0):.1f}",
                                   fmt(r["share_of_displayed_215"], *ci, 1)]) + r" \\")
            first = False
        if p != "AoI30":
            out.append(r"\addlinespace")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_classes.tex", out, "tables/t_twinB_display_classes.csv (agent T4)")


def supp_phantom():
    rs = {(r["condition"], r["policy"]): r for r in rd("t_t5_phantom_objective.csv")}
    out = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
           r"Policy & Unwarned (proxy-s) & Between passes & Any state (proxy-s) & Unwarned phantoms (proxy-s) & Unwarned duplicates (proxy-s) \\",
           r"\midrule"]
    for p in ORDER10:
        if ("Ccal", p) not in rs or p == "EpiR2":
            continue
        r = rs[("Ccal", p)]
        a, b = ivl(r["PH_unwarned_s_pass_ci"])
        out.append(" & ".join([NAMES[p], f"${float(r['PH_unwarned_s']):.1f}$", f"[${a:.0f}$,~${b:.0f}$]",
                               f"${float(r['PH_all_s']):.1f}$", f"${float(r['phantom_unwarned_s']):.1f}$",
                               f"${float(r['duplicate_unwarned_s']):.1f}$"]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_phantom.tex", out, "tables/t_t5_phantom_objective.csv (agent T5, s142)")


def supp_denominators():
    rs = {(r["condition"], r["policy"]): r for r in rd("t_t5_denominators.csv")}
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r"Policy & UNW (\% $U_F$) & UNW (\% $U_F^{\mathrm{post}}$) & NUIS (\% $U_F$) & NUIS (\% $U_F^{\mathrm{post}}$) \\",
           r"\midrule"]
    for p in ORDER10:
        if ("Ccal", p) not in rs or p == "EpiR2":
            continue
        r = rs[("Ccal", p)]
        def bp(k):
            a, b = ivl(r[k + "_pass_ci"])
            s = f"${float(r[k]):.2f}$"
            if b - a > 0.005:
                s += f" {{\\scriptsize [{max(0, a):.2f},~{b:.2f}]}}"
            return s
        out.append(" & ".join([NAMES[p], bp("UNW_all"), bp("UNW_post"), bp("NUIS_F"), bp("NUIS_post")]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_denominators.tex", out, "tables/t_t5_denominators.csv (agent T5, s144)")


def supp_tower():
    rs = [r for r in rd("t_t5_tower_twin.csv") if r["condition"] == "Ccal"]
    by = {(r["h_top_B_m"], r["policy"]): r for r in rs}
    out = [r"\begin{tabular}{@{}lllllllll@{}}", r"\toprule",
           r"Tower height & $U_F$ & Live after disc. (\%) & Rule UNW & Rule NUIS & Hold-last UNW & Filter UNW & Filter DEL & AoI $30$~s OOFA \\",
           r"\midrule"]
    for h in ("26.0", "35.0", "45.0"):
        r1 = by[(h, "EpiR1")]; hl = by[(h, "HoldLast")]; b = by[(h, "Bernoulli")]; a30 = by[(h, "AoI30")]
        f = lambda r, k, nd=2: f"${float(r[k]):.{nd}f}$"
        out.append(" & ".join([f"${float(h):.0f}$~m", f(r1, "U_F", 0), f(r1, "live_F_post", 1), f(r1, "UNW_all"),
                               f(r1, "NUIS_F"), f(hl, "UNW_all"), f(b, "UNW_all"), f(b, "DEL"), f(a30, "OOFA")]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_tower.tex", out, "tables/t_t5_tower_twin.csv (agent T5, s146)")


def supp_retire_full():
    rs = {(r["condition"], r["policy"]): r for r in rd("t_t5_retire.csv")}
    out = [r"\begin{tabular}{@{}llllllllll@{}}", r"\toprule",
           r"Link & Policy & Unwarned (s) & Warned (s) & Total (s) & Deleted before $t_{\mathrm{ret}}$ (\%) & Flagged, retired / placebo (\%) & Flagged time, retired / placebo (\%) & Detected, new view (\%) & Median TTW (s) \\",
           r"\midrule"]
    for ci, cond in enumerate(("Ccal", "Ccell")):
        pols = [p for p in ORDER10 if (cond, p) in rs]
        for j, p in enumerate(pols):
            r = rs[(cond, p)]
            f = lambda k, nd=1: "--" if num(r[k]) is None else f"${float(r[k]):.{nd}f}$"
            nm = "Existence filter" if p == "Bernoulli" else NAMES[p]
            out.append(" & ".join([COND[cond] if j == 0 else "", nm, f("fp_unwarned_s"), f("on_screen_warned_s"),
                                   f("on_screen_total_s"), f("pre_deleted_pct"),
                                   f"{f('sensitivity_pct')} / {f('false_alarm_placebo_pct')}",
                                   f"{f('flag_time_share_retired_pct')} / {f('flag_time_share_placebo_pct')}",
                                   f("detected_after_pct_reviewed_G2"), f("ttw_median_observable_s")]) + r" \\")
        if ci == 0:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    write("supp_tab_retire_full.tex", out, "tables/t_t5_retire.csv (agent T5, s143)")


def main():
    OUT.mkdir(exist_ok=True)
    tab_v4_task(); tab_criterion(); tab_v4_decomp(); tab_shapley(); tab_stale_sym(); tab_channel_variants()
    tab_doe_effects(); tab_v4_rate(); tab_v4_stale()
    tab_policies(); tab_orders(); tab_cost(); tab_retire(); tab_retire_partition(); cost_analysis()
    supp_v4_full(); supp_v4_diff(); supp_v4_sens(); supp_v4_bridge(); supp_v4_secondary()
    supp_video_streams(); supp_rate(); supp_residual()
    supp_policies(("Ccal", "Ctrace_shift"), "supp_tab_policies_ccal.tex")
    supp_policies(("C1", "Cstress"), "supp_tab_policies_stress.tex")
    supp_cell(); supp_ci_between(); supp_classes(); supp_phantom(); supp_denominators(); supp_tower(); supp_retire_full()
    supp_criterion_full(); supp_radius(); supp_upper_bound(); supp_rates(); supp_tile13(); supp_channel_policies()
    supp_shapley_orders(); supp_repeat()
    copy_v5_tex("t_v5b_doe_factors.tex", "supp_tab_doe_factors.tex")
    copy_v5_tex("t_v5b_doe_effects.tex", "supp_tab_doe_full.tex")
    copy_v5_tex("t_v5b_smm_recovery.tex", "supp_tab_smm.tex")
    # tables of earlier runs of this script that are no longer generated are removed, so that no stale copy remains
    keep = set(GEN) | {"paper_tab_geoloc.tex"}
    # tables written by other scripts keep their content; only internal identifiers are removed from the header comment
    for name in sorted(keep - set(GEN)):
        p = OUT / name
        lines = p.read_text(encoding="utf-8").splitlines()
        if lines and lines[0].startswith("%"):
            lines[0] = re.sub(r"\s*\((?:agents?)\b[^)]*\)", "", lines[0])
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for p in sorted(OUT.glob("paper_tab_*.tex")) + sorted(OUT.glob("supp_tab_*.tex")):
        if p.name not in keep:
            p.unlink()
            print(f"removed stale tables/{p.name}")


if __name__ == "__main__":
    main()
