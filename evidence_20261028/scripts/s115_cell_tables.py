# -*- coding: utf-8 -*-
"""S115 (agent R) - Tables of the cellular-trace condition: video (V3 metrics + common GT task), twin in the video
windows (link vs detector), and the summary that puts Ccal, Ctrace_shift, Ccell, Ccell_C and lossless side by side.

Inputs (read only):
  video, s22 rows : V/<clip>/mc_<cfg>_500.jsonl (lossless p = 0, Ccal, Ctrace_shift p = -2; s22) and
                    R/video/<clip>/mc_<cfg>_500_<Ccell|Ccell_C>.jsonl (s113)
  video, GT rows  : V3/gt/<clip>/gt_<cfg>_500.jsonl (lossless, Ccal; s95b), V3/gt/<clip>/gt_ref720.jsonl and
                    R/gt/<clip>/gt_<cfg>_500_<Ccell|Ccell_C|Ctrace_shift>.jsonl (s113)
  twin windows    : R/twin_window_cell.jsonl, R/twin_gt_cell.csv (s114)
  twin full       : tables/t_cell_twin_main.csv (s111), t_cell_twin_retire.csv (s112), t_twinB_retire.csv (Ctrace_shift, s85)
Pooling: as s92 (video: EW / PW over clips per replicate m, t interval over the 50 replicates) and s95c (GT task: pair-
weighted and clip-EW per replicate). Under Ccell the clips A1 and A2 (same flight) share realisation m; replicates stay
independent across m, so the interval over replicates is valid. Lossless: one deterministic rollout (no interval).
The '1 s memory' video variant and the per-replicate scoring of the GT task are copies of s95c.video_hits (lines 79-100).
Outputs: tables/t_cell_video_means.csv/.tex, t_cell_video_gt_task.csv/.tex, t_cell_video_checks.json,
         t_cell_twin_window.csv/.tex, t_cell_summary.csv/.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, HEAVY  # noqa: E402
from s20_select_clips import VDIR  # noqa: E402
import s92_videoW_means as s92  # noqa: E402
import s95c_videoW_gt_task as s95c  # noqa: E402

T = EVID / "tables"
RDIR = HEAVY / "R"
GTD = HEAVY / "V3" / "gt"
CLIPS, INFO, CFGS = s92.CLIPS, s92.INFO, s92.CFGS
TAU_S = 1.0
CONDS = {"Ccal": (0.0579, 2.3919), "Ctrace_shift": (-2.0, 0.0), "Ccell": (-10.0, 0.0), "Ccell_C": (-13.0, 0.0), "lossless": (0.0, 0.0)}
CLAB = {"Ccal": "Ccal (GE, C2 uplink)", "Ctrace_shift": "Ctrace\\_shift (C2 trace)", "Ccell": "Ccell (DUCC LTE, pooled)",
        "Ccell_C": "Ccell\\_C (DUCC LTE, site C)", "lossless": "Lossless"}
VMET = ["recall_fresh_pct", "frozen_pct", "stale_new_pct", "corrupt30_pct", "stale_int_pct", "slice_loss_pct", "pkt_loss_realised"]


def tci(x):
    return s92.tci(x)


def fmt(m, lo=np.nan, hi=np.nan, nd=1):
    if m is None or not np.isfinite(m):
        return "--"
    s = f"{m:.{nd}f}"
    if np.isfinite(lo) and np.isfinite(hi) and (hi - lo) >= 10 ** (-nd):
        s += f" [{lo:.{nd}f}, {hi:.{nd}f}]"
    return s


# ----------------------------------------------------------------------------------------------
# Video, V3 metrics
# ----------------------------------------------------------------------------------------------
def load_all_video():
    V0 = s92.load_video(kbps_list=(500,))
    V0 = V0[V0.apply(lambda r: (r.p, r.tb) in {CONDS["Ccal"], CONDS["Ctrace_shift"], CONDS["lossless"]}, axis=1)]
    parts = [V0]
    for cn in ("Ccell", "Ccell_C"):
        if not list((RDIR / "video").glob(f"*/mc_*_500_{cn}.jsonl")):
            print(f"no video rows for {cn} yet"); continue
        parts.append(s92.load_video(base=RDIR / "video", pattern="mc_{cfg}_{kbps}_" + cn + ".jsonl", kbps_list=(500,)))
    V = pd.concat(parts, ignore_index=True)
    V["p"] = V.p.round(4); V["tb"] = V.tb.round(4)
    return V


def video_means(V):
    npos = s92.npos_of(V)
    rows = []
    for cn, (p, tb) in CONDS.items():
        for cfg in CFGS:
            g = V[(V.config == cfg) & (V.p == p) & (V.tb == tb)]
            for m in VMET:
                for subset, cl in (("ALL4", CLIPS), ("A1B1", INFO)):
                    res = s92.pooled(g, m, npos, cl)
                    for wt in ("EW", "PW"):
                        if wt in res:
                            mu, lo, hi, n = res[wt]
                            rows.append({"condition": cn, "stream": cfg, "metric": m, "clips": subset, "weight": wt,
                                         "mean": mu, "lo": lo, "hi": hi, "n_rep": n})
                for c in CLIPS:
                    x = g[g["clip"] == c][m].astype(float).values
                    mu, lo, hi = tci(x)
                    rows.append({"condition": cn, "stream": cfg, "metric": m, "clips": c, "weight": "clip", "mean": mu, "lo": lo, "hi": hi,
                                 "n_rep": len(x)})
    return pd.DataFrame(rows)


def vget(M, cn, cfg, m, clips="ALL4", wt="EW"):
    q = M[(M.condition == cn) & (M.stream == cfg) & (M.metric == m) & (M.clips == clips) & (M.weight == wt)]
    return (np.nan, np.nan, np.nan) if not len(q) else tuple(float(q.iloc[0][k]) for k in ("mean", "lo", "hi"))


# ----------------------------------------------------------------------------------------------
# Video, common GT task
# ----------------------------------------------------------------------------------------------
def gt_hits_file(f, clip, V, pids, cond):
    """Copy of the scoring loop of s95c.video_hits for one rollout file."""
    rows, seen = [], set()
    for l in f.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        key = (round(r["p"], 4), round(r["tb"], 4), r["mc"])
        if key in seen:
            continue
        seen.add(key)
        for ti, tau in enumerate(r["taus_deg"]):
            A = np.zeros(V.shape, bool); K = np.full(V.shape[0], -10 ** 6)
            for si, (a, k, *ids) in r["gt"].items():
                if a is None or a > TAU_S:
                    continue
                hs = set(ids[ti]); K[int(si)] = k
                A[int(si)] = [pid in hs for pid in pids]
            h = int((A & V).sum())
            M = np.zeros(V.shape, bool)
            for si in range(V.shape[0]):
                for sj in range(max(0, si - 10), si + 1):
                    if A[sj].any() and (3 * si - K[sj]) / 30.0 <= TAU_S + 1e-9:
                        M[si] |= A[sj]
            cfg = r["config"]
            for stream, hh in ((cfg, h), (cfg + "_mem1s", int((M & V).sum()))):
                if cfg == "ref720" and stream.endswith("_mem1s"):
                    continue
                rows.append({"clip": clip, "stream": stream, "condition": cond, "p": key[0], "tb": key[1], "mc": r["mc"], "tau": tau,
                             "hits": hh, "pairs": int(V.sum()), "frozen_pct": r["frozen_pct"], "stale_new_pct": r["stale_new_pct"],
                             "recall_fresh_pct": r["recall_fresh_pct"]})
    return rows


def gt_video():
    rows = []
    for c in CLIPS:
        V, pids = s95c.frustum(c)
        for cfg in CFGS:
            for r in gt_hits_file(GTD / c / f"gt_{cfg}_500.jsonl", c, V, pids, None):
                for cn in ("Ccal", "lossless"):
                    if (r["p"], r["tb"]) == CONDS[cn]:
                        rows.append(dict(r, condition=cn))
            for cn in ("Ccell", "Ccell_C", "Ctrace_shift"):
                f = RDIR / "gt" / c / f"gt_{cfg}_500_{cn}.jsonl"
                if f.exists():
                    rows += gt_hits_file(f, c, V, pids, cn)
        rows += [dict(r, condition="lossless") for r in gt_hits_file(GTD / c / "gt_ref720.jsonl", c, V, pids, "lossless")]
    return pd.DataFrame(rows)


def validate(Dv, V):
    """s95b-copy metrics (frozen, stale, recall_fresh) vs the s22 rows of the same (clip, config, condition, mc)."""
    n, bad = 0, []
    idx = {(r["clip"], r["config"], r["p"], r["tb"], r["mc"]): r for r in V.to_dict("records")}
    q = Dv[(Dv.tau == 3.0) & Dv.stream.isin(CFGS)]
    for _, r in q.iterrows():
        o = idx.get((r["clip"], r.stream, r.p, r.tb, r.mc))
        if o is None:
            continue
        n += 1
        for m in ("frozen_pct", "stale_new_pct", "recall_fresh_pct"):
            a, b = o[m], r[m]
            if not ((a is None or (isinstance(a, float) and np.isnan(a))) and (b is None or (isinstance(b, float) and np.isnan(b)))) and a != b:
                bad.append((r["clip"], r.stream, r.condition, int(r.mc), m, a, b))
    return n, bad


def gt_summary(D):
    s95c.CONDS = CONDS
    S = s95c.summarise(D)
    S["stream"] = S["stream"].astype(str)
    return S


def gget(S, stream, tau, cond, stat="pairW_ALL4"):
    q = S[(S.stream == stream) & (S.tau_deg == tau) & (S.condition == cond) & (S.stat == stat)]
    return (np.nan, np.nan, np.nan) if not len(q) else (float(q.iloc[0]["mean"]), float(q.iloc[0].lo), float(q.iloc[0].hi))


# ----------------------------------------------------------------------------------------------
# Twin in the windows
# ----------------------------------------------------------------------------------------------
WKEYS = ["inst_none_live_all_pct", "inst_none_live_link_all_pct", "inst_none_live_det_all_pct", "inst_none_live_pct",
         "inst_none_live_link_pct", "inst_none_live_det_pct", "live_pos_pct", "stale_ent_pct", "stale_ent_link_pct", "stale_ent_det_pct",
         "contract_unwarned_stale_ent_pct", "contract_unwarned_stale_link_ent_pct", "warned_ep_pct", "obs_loss_window"]


def twin_window(Vm):
    W = pd.DataFrame([json.loads(l) for l in (RDIR / "twin_window_cell.jsonl").read_text(encoding="utf-8").splitlines()])
    rows = []
    for cn in CONDS:
        g = W[W.condition == cn]
        for c in list(CLIPS) + ["ALL"]:
            row = {"condition": cn, "clip": c if c != "ALL" else "ALL (equal weight per clip)", "n_mc": int(g.mc.nunique())}
            for k in WKEYS:
                if c == "ALL":
                    P = g.pivot_table(index="mc", columns="clip", values=k, aggfunc="first").dropna()
                    x = P[[cc for cc in CLIPS if cc in P.columns]].mean(axis=1).values if P.shape[1] == len(CLIPS) else np.array([])
                else:
                    x = g[g["clip"] == c][k].astype(float).values
                mu, lo, hi = tci(x)
                row[k] = mu; row[k + "_lo"] = lo; row[k + "_hi"] = hi
            for cfg in ("h264", "h265"):
                for m, nm in (("stale_new_pct", "stale"), ("frozen_pct", "frozen"), ("recall_fresh_pct", "task")):
                    mu, lo, hi = vget(Vm, cn, cfg, m, clips=("ALL4" if c == "ALL" else c), wt=("EW" if c == "ALL" else "clip"))
                    row[f"video_{cfg}_{nm}_pct"] = mu; row[f"video_{cfg}_{nm}_lo"] = lo; row[f"video_{cfg}_{nm}_hi"] = hi
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
def main():
    V = load_all_video()
    cnt = V.groupby(["p", "tb", "config"]).size().to_dict()
    Vm = video_means(V)
    Vm.round(4).to_csv(T / "t_cell_video_means.csv", index=False)
    Dv = gt_video()
    n_val, bad = validate(Dv, V)
    Dt = pd.read_csv(RDIR / "twin_gt_cell.csv")
    Dt["p"] = Dt.p.round(4); Dt["tb"] = Dt.tb.round(4)
    D = pd.concat([Dv[["clip", "stream", "p", "tb", "mc", "tau", "hits", "pairs"]], Dt[["clip", "stream", "p", "tb", "mc", "tau", "hits", "pairs"]]],
                  ignore_index=True)
    D["p"] = D.p.round(4); D["tb"] = D.tb.round(4)
    S = gt_summary(D)
    S.round(4).to_csv(T / "t_cell_video_gt_task.csv", index=False)
    (T / "t_cell_video_checks.json").write_text(json.dumps({
        "rows_per_condition_config": {f"p={k[0]},tb={k[1]},{k[2]}": int(v) for k, v in cnt.items()},
        "s95b_copy_vs_s22_rollouts_compared": n_val, "mismatches": len(bad), "mismatch_examples": bad[:20],
        "pairs_per_clip": {c: int(s95c.frustum(c)[0].sum()) for c in CLIPS}}, indent=2, default=str), encoding="utf-8")
    print(f"validation s95b copy vs s22: {n_val} compared, {len(bad)} mismatches", bad[:3])

    # ---------- video means table (.tex)
    L = ["% generated by evidence_20261028/scripts/s115_cell_tables.py (video, 500 kbps, 4 clips; cellular-trace condition)",
         r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
         r"Link & Stream & Packet loss & Slice loss & Frozen & Stale w/o cue & PSNR-Y $<$ 30 dB & Task (PW) \\",
         r" & & (\%) & (\%) & (\% frames) & (\% instants) & (\% instants) & (\%) \\", r"\midrule"]
    for cn in ("Ccell", "Ccell_C", "Ccal", "Ctrace_shift", "lossless"):
        first = True
        for cfg in CFGS:
            pl = vget(Vm, cn, cfg, "pkt_loss_realised")
            L.append(f"{CLAB[cn] if first else ''} & {s92.CFG_LAB[cfg]} & {fmt(100 * pl[0], nd=2)} & {fmt(*vget(Vm, cn, cfg, 'slice_loss_pct'), nd=2)} & "
                     f"{fmt(*vget(Vm, cn, cfg, 'frozen_pct'))} & {fmt(*vget(Vm, cn, cfg, 'stale_new_pct'))} & {fmt(*vget(Vm, cn, cfg, 'corrupt30_pct'))} & "
                     f"{fmt(*vget(Vm, cn, cfg, 'recall_fresh_pct', wt='PW'))} \\\\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (T / "t_cell_video_means.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- GT task table (.tex)
    LABS = dict(s95c.LAB)
    L = ["% generated by evidence_20261028/scripts/s115_cell_tables.py (common ground-truth task, pair-weighted over 4 clips; % of pairs)",
         r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"Stream & " + " & ".join(CLAB[c] for c in ("Ccell", "Ccell_C", "Ccal", "Ctrace_shift", "lossless")) + r" \\", r"\midrule"]
    for s, tau in [("h264", 3.0), ("h265", 3.0), ("h264ir", 3.0), ("h264fec", 3.0), ("h264", 8.0), ("h265", 8.0), ("h264_mem1s", 3.0),
                   ("h265_mem1s", 3.0), ("h264_mem1s", 8.0), ("h265_mem1s", 8.0), ("twin_G", 3.0), ("twin_G", 8.0), ("twin_B", 3.0), ("ref720", 3.0), ("ref720", 8.0)]:
        lab = LABS.get(s, s) + ("" if s == "twin_B" else f", $\\tau={tau:g}^\\circ$")
        L.append(lab.replace("dense_G", r"dense\_G") + " & " + " & ".join(fmt(*gget(S, s, tau, cn)) for cn in ("Ccell", "Ccell_C", "Ccal", "Ctrace_shift", "lossless")) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (T / "t_cell_video_gt_task.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- twin in the windows
    TW = twin_window(Vm)
    TW.round(4).to_csv(T / "t_cell_twin_window.csv", index=False)
    L = ["% generated by evidence_20261028/scripts/s115_cell_tables.py (twin with blind tracks in the video windows, same channel realisation as the video)",
         r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Video 500 kbps, stale w/o cue (\%)} & \multicolumn{3}{c}{Twin: no in-FoV support live (\% of 200 instants)} & Contract unwarned & Twin live \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}", r"Link & Clip & H.264 & H.265 & Total & Link & Detector & stale (\% pairs) & in FoV (\%) \\", r"\midrule"]
    for cn in ("Ccell", "Ccell_C", "Ccal", "lossless"):
        first = True
        for _, r in TW[TW.condition == cn].iterrows():
            f = lambda k, nd=1: fmt(r[k], r.get(k + "_lo", np.nan), r.get(k + "_hi", np.nan), nd)  # noqa: E731
            L.append(f"{CLAB[cn] if first else ''} & {r['clip'].split(' ')[0]} & {f('video_h264_stale_pct')} & {f('video_h265_stale_pct')} & "
                     f"{f('inst_none_live_all_pct')} & {f('inst_none_live_link_all_pct')} & {f('inst_none_live_det_all_pct')} & "
                     f"{f('contract_unwarned_stale_ent_pct')} & {f('live_pos_pct')} \\\\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (T / "t_cell_twin_window.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- summary
    tm = pd.read_csv(T / "t_cell_twin_main.csv")
    rt = pd.read_csv(T / "t_cell_twin_retire.csv")
    rt0 = pd.read_csv(T / "t_twinB_retire.csv")
    COLS = ("Ccal", "Ctrace_shift", "Ccell", "Ccell_C", "lossless")
    TWIN_LAB = {"lossless": "C0"}

    def tw(cn, pol, k, nd=2):
        q = tm[(tm.condition == TWIN_LAB.get(cn, cn)) & (tm.policy == pol) & (tm.metric == k)]
        if not len(q):
            return "--", np.nan
        r = q.iloc[0]
        if k == "ep_loss_warned_pct":
            n = int(r.n_loss_episodes) if np.isfinite(r.n_loss_episodes) else 0
            if cn == "lossless" or n == 0:
                return "-- (0 ep.)", np.nan
            return f"{r.pooled_warned_pct:.1f} ({n} ep.)", float(r.pooled_warned_pct)
        if cn == "lossless" and k == "UNW_loss":
            return "--", np.nan
        s = fmt(r.mean_rollouts, r.channel_ci95_lo, r.channel_ci95_hi, nd)
        if k == "live_F_post" and np.isfinite(r.pass_boot_lo):
            s += f" {{{r.pass_boot_lo:.1f}, {r.pass_boot_hi:.1f}}}"
        return s, float(r.mean_rollouts)

    def ret(cn, pol, k):
        src = rt if cn in ("Ccell", "Ccell_C", "Ccal", "lossless") else rt0
        q = src[(src.condition == TWIN_LAB.get(cn, cn)) & (src.policy == pol)]
        if not len(q):
            return "--", np.nan
        r = q.iloc[0]
        if k in ("detected_mean",):
            return f"{r[k]:.1f}", float(r[k])
        return str(r[k]), float(r[k + "_mean"])

    def tww(cn, k):
        q = TW[(TW.condition == cn) & TW["clip"].str.startswith("ALL")]
        r = q.iloc[0]
        return fmt(r[k], r[k + "_lo"], r[k + "_hi"]), float(r[k])
    tm_p = {cn: tm[(tm.condition == TWIN_LAB.get(cn, cn))].realised_datagram_loss_pct.iloc[0] for cn in COLS}
    spec = [
        ("Video, 500 kbps (4 clips)", None),
        ("Realised RTP packet loss, H.264 (%)", lambda cn: (fmt(100 * vget(Vm, cn, "h264", "pkt_loss_realised")[0], nd=2), 100 * vget(Vm, cn, "h264", "pkt_loss_realised")[0])),
        ("Frozen frames, H.264 (%)", lambda cn: (fmt(*vget(Vm, cn, "h264", "frozen_pct")), vget(Vm, cn, "h264", "frozen_pct")[0])),
        ("Frozen frames, H.265 (%)", lambda cn: (fmt(*vget(Vm, cn, "h265", "frozen_pct")), vget(Vm, cn, "h265", "frozen_pct")[0])),
        ("Stale without cue, H.264 (% instants)", lambda cn: (fmt(*vget(Vm, cn, "h264", "stale_new_pct")), vget(Vm, cn, "h264", "stale_new_pct")[0])),
        ("Stale without cue, H.265 (% instants)", lambda cn: (fmt(*vget(Vm, cn, "h265", "stale_new_pct")), vget(Vm, cn, "h265", "stale_new_pct")[0])),
        ("PSNR-Y < 30 dB, H.265 (% instants)", lambda cn: (fmt(*vget(Vm, cn, "h265", "corrupt30_pct")), vget(Vm, cn, "h265", "corrupt30_pct")[0])),
        ("Fresh task, PW, H.264 (%)", lambda cn: (fmt(*vget(Vm, cn, "h264", "recall_fresh_pct", wt="PW")), vget(Vm, cn, "h264", "recall_fresh_pct", wt="PW")[0])),
        ("Fresh task, PW, H.265 (%)", lambda cn: (fmt(*vget(Vm, cn, "h265", "recall_fresh_pct", wt="PW")), vget(Vm, cn, "h265", "recall_fresh_pct", wt="PW")[0])),
        ("Fresh task, PW, H.264 intra-refresh (%)", lambda cn: (fmt(*vget(Vm, cn, "h264ir", "recall_fresh_pct", wt="PW")), vget(Vm, cn, "h264ir", "recall_fresh_pct", wt="PW")[0])),
        ("Fresh task, PW, H.264 + RS-FEC (%)", lambda cn: (fmt(*vget(Vm, cn, "h264fec", "recall_fresh_pct", wt="PW")), vget(Vm, cn, "h264fec", "recall_fresh_pct", wt="PW")[0])),
        ("Common GT task, H.264, tau = 3 deg (% pairs)", lambda cn: (fmt(*gget(S, "h264", 3.0, cn)), gget(S, "h264", 3.0, cn)[0])),
        ("Common GT task, H.265, tau = 3 deg (% pairs)", lambda cn: (fmt(*gget(S, "h265", 3.0, cn)), gget(S, "h265", 3.0, cn)[0])),
        ("Common GT task, H.264, tau = 8 deg (% pairs)", lambda cn: (fmt(*gget(S, "h264", 8.0, cn)), gget(S, "h264", 8.0, cn)[0])),
        ("Common GT task, H.265, tau = 8 deg (% pairs)", lambda cn: (fmt(*gget(S, "h265", 8.0, cn)), gget(S, "h265", 8.0, cn)[0])),
        ("Twin, blind tracks, whole flights", None),
        ("Realised obstacle-datagram loss (%)", lambda cn: (f"{tm_p[cn]:.2f}", float(tm_p[cn]))),
        ("Live confirmation after discovery (%) [channel] {pass}", lambda cn: tw(cn, "EpiR1", "live_F_post", 1)),
        ("Contract: UNW (% U_F)", lambda cn: tw(cn, "EpiR1", "UNW_all")),
        ("Contract: UNW_loss (% U_F)", lambda cn: tw(cn, "EpiR1", "UNW_loss")),
        ("Contract: NUIS (% U_F)", lambda cn: tw(cn, "EpiR1", "NUIS_F")),
        ("Contract: OOFA (% U_O)", lambda cn: tw(cn, "EpiR1", "OOFA")),
        ("Contract: loss silences warned (%, episodes)", lambda cn: tw(cn, "EpiR1", "ep_loss_warned_pct")),
        ("Hold-last: UNW (% U_F)", lambda cn: tw(cn, "HoldLast", "UNW_all")),
        ("Hold-last: UNW_loss (% U_F)", lambda cn: tw(cn, "HoldLast", "UNW_loss")),
        ("Bernoulli: DEL (% U)", lambda cn: tw(cn, "Bernoulli", "DEL")),
        ("Retirements: false presence, hold-last (s/event)", lambda cn: ret(cn, "HoldLast", "fp_tot")),
        ("Retirements: false presence, contract (s/event)", lambda cn: ret(cn, "EpiR1", "fp_tot")),
        ("Retirements: false presence in FoV, contract (s/event)", lambda cn: ret(cn, "EpiR1", "fp_in")),
        ("Retirements: false presence, Bernoulli (s/event)", lambda cn: ret(cn, "Bernoulli", "fp_tot")),
        ("Retirements: detected, contract (%)", lambda cn: ret(cn, "EpiR1", "detected_mean")),
        ("Retirements: detected, Bernoulli (%)", lambda cn: ret(cn, "Bernoulli", "detected_mean")),
        ("Twin in the video windows (same realisation as the video)", None),
        ("No in-FoV support live, total (% of 200 instants)", lambda cn: tww(cn, "inst_none_live_all_pct")),
        ("  ... caused by the link", lambda cn: tww(cn, "inst_none_live_link_all_pct")),
        ("  ... caused by the detector", lambda cn: tww(cn, "inst_none_live_det_all_pct")),
        ("Common GT task, twin blind tracks (% pairs)", lambda cn: (fmt(*gget(S, "twin_B", 3.0, cn)), gget(S, "twin_B", 3.0, cn)[0])),
    ]
    srows, L = [], ["% generated by evidence_20261028/scripts/s115_cell_tables.py (cellular-trace condition vs C2 conditions; mean [95 % CI])",
                    r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
                    r"Measure & " + " & ".join(CLAB[c] for c in COLS) + r" \\"]
    for lab, fn in spec:
        if fn is None:
            L += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{lab}}}}} \\"]
            continue
        vals = {cn: fn(cn) for cn in COLS}
        srows.append({"measure": lab, **{cn: vals[cn][0] for cn in COLS}, **{cn + "_mean": vals[cn][1] for cn in COLS}})
        tl = lab.replace("%", r"\%").replace("tau = ", r"$\tau=").replace(" deg", r"^\circ$").replace("_loss", r"$_\mathrm{loss}$").replace("U_F", "$U_F$").replace("U_O", "$U_O$").replace(" U)", " $U$)")
        L.append(tl + " & " + " & ".join(vals[cn][0].replace("%", r"\%").replace("{", r"\{").replace("}", r"\}") for cn in COLS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    pd.DataFrame(srows).to_csv(T / "t_cell_summary.csv", index=False)
    (T / "t_cell_summary.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(pd.DataFrame(srows)[["measure"] + list(COLS)].to_string())


if __name__ == "__main__":
    main()
