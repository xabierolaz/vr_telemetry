# -*- coding: utf-8 -*-
"""S27 - F-01 (agent V2): copy of S24 that reads the twin rollouts of S26 (dense_G feed = agent G's perception chain,
clock-aligned with the video; V/twin_rollouts_G.jsonl). The video side is NOT recomputed: the S22 rollouts
(V/<clip>/mc_*.jsonl) are read exactly as in S24, and the video rows are checked to be identical to S24's outputs.

Usage: PY s27_video2_tables_G.py      (from evidence_20261028/scripts/)
Outputs (evidence_20261028/tables, suffix _G; figures, suffix _G). Nothing without the suffix is written.
  t_video2_all_G.csv              as t_video2_all.csv, twin columns from dense_G
  t_video2_table3_G.csv/.tex      Table 3 (Ccal), twin = dense_G; variants _c1stress_G, _worst_G, _stress_G,
                                  _trace_aligned_G, _trace_shift_G
  t_video2_means_G.csv/.tex       equal-weight means over the 4 clips (video and twin, dense_G; dense for reference),
                                  Ccal and C1, 95 % CI (from the per-clip CIs, as the ALL rows of S24)
  t_video2_twin_dense_vs_G.csv/.tex  twin side per clip, dense (S23) vs dense_G (S26), Ccal and C1: means and the
                                  PAIRED difference per rollout (same channel realisation, same seed), 95 % t CI
  t_video2_twin_G_clockcheck.csv  dense_G with vs without the clock alignment (S26 --naive-clock), Ccal and C1
  t_video2_G_checks.json          video rows of t_video2_all_G.csv / t_video2_table3*_G.csv vs S24's files;
                                  window losses of the twin, dense_G vs dense, rollout by rollout
  fig_video2_vs_twin_G.pdf/.png   as fig_video2_vs_twin (replaces Fig. 3a,b), twin = dense_G
  fig_video2_grid_G.pdf/.png, fig_video2_tb_sweep_p015_G.pdf/.png  as S24, twin = dense_G
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, HEAVY, REPRO  # noqa: E402
from s20_select_clips import P_GRID, TB_GRID, VDIR, load_clips  # noqa: E402

T = EVID / "tables"; FIG = EVID / "figures"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
CFG_LAB = {"h264": "H.264 (GOP 1 s)", "h265": "H.265 (GOP 1 s)", "h264ir": "H.264 intra-refresh", "h264fec": "H.264 + RS-FEC"}
CFG_ORDER = ["h264", "h265", "h264ir", "h264fec"]
COL = {"h264": "#0072B2", "h265": "#56B4E9", "h264ir": "#E69F00", "h264fec": "#CC79A7", "twin": "#009E73", "hold": "#555555"}
MK = {"h264": "o", "h265": "s", "h264ir": "^", "h264fec": "D", "twin": "P", "hold": "x"}
LS = {"h264": "-", "h265": "--", "h264ir": "-.", "h264fec": ":", "twin": "-", "hold": "--"}
VID_M = ["pkt_loss_realised", "slice_loss_pct", "frozen_pct", "no_picture_pct", "corrupt30_pct", "corrupt25_pct", "psnr_vs_ref_db",
         "age_mean_s", "age_p95_s", "stale_new_pct", "stale_int_pct", "stale_episode_mean_s", "recall_disp_pct", "recall_fresh_pct", "recall_s3_pct"]
TW_M = ["obs_loss_window", "live_pos_pct", "live_ent_pct", "stale_ent_pct", "ff_contract_pct", "ff_holdlast_ent_pct", "unwarned_stale_pct",
        "inst_any_stale_pct", "inst_none_live_pct", "warned_ep_pct", "ttw_mean_s"]


def mci(x):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return x[0], np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def block_boot(vals, block=10, n=2000, seed=20261028):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return np.nan, np.nan
    nb = int(np.ceil(len(vals) / block)); rng = np.random.default_rng(seed)
    starts = np.arange(0, max(1, len(vals) - block + 1))
    res = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, min(s + block, len(vals))) for s in rng.choice(starts, nb)])[:len(vals)]
        res.append(vals[idx].mean())
    return np.percentile(res, 2.5), np.percentile(res, 97.5)


TWIN_FILE = "twin_rollouts_G.jsonl"     # S26 (dense_G); S23's twin_rollouts.jsonl is read only for comparisons


def load():
    clips = load_clips()
    rows = []
    for f in glob.glob(str(VDIR / "*" / "mc_*.jsonl")):
        rows += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    V = pd.DataFrame(rows).drop_duplicates(subset=["clip", "config", "kbps", "p", "tb", "mc"])
    tw = [json.loads(l) for l in open(VDIR / TWIN_FILE, encoding="utf-8") if l.strip()]
    W = pd.DataFrame(tw).drop_duplicates(subset=["clip", "p", "tb", "mc"])
    for D in (V, W):
        D["p"] = D["p"].round(4); D["tb"] = D["tb"].round(4)
    return clips, V, W


def agg(V, W):
    out = []
    for (clip, cfg, kbps, p, tb), g in V.groupby(["clip", "config", "kbps", "p", "tb"]):
        r = {"clip": clip, "config": cfg, "kbps": kbps, "p": p, "T_B_s": tb, "n_mc_video": len(g)}
        for m in VID_M:
            r[m], r[m + "_lo"], r[m + "_hi"] = mci(g[m].tolist())
        w = W[(W["clip"] == clip) & (W.p == p) & (W.tb == tb)]
        # twin restricted to the same mc indices as the video rows (same realisations)
        w = w[w.mc.isin(g.mc)]
        r["n_mc_twin"] = len(w)
        for m in TW_M:
            r["twin_" + m], r["twin_" + m + "_lo"], r["twin_" + m + "_hi"] = mci(w[m].tolist()) if len(w) else (np.nan,) * 3
        out.append(r)
    A = pd.DataFrame(out)
    # equal-weight pooled rows over the clips present (CI from the per-clip standard errors)
    pooled = []
    for (cfg, kbps, p, tb), g in A.groupby(["config", "kbps", "p", "T_B_s"]):
        r = {"clip": "ALL(" + "+".join(sorted(g["clip"])) + ")", "config": cfg, "kbps": kbps, "p": p, "T_B_s": tb,
             "n_mc_video": int(g.n_mc_video.sum()), "n_mc_twin": int(g.n_mc_twin.sum())}
        for m in VID_M + ["twin_" + x for x in TW_M]:
            mu = g[m].mean(); se = np.sqrt(np.nansum(((g[m + "_hi"] - g[m + "_lo"]) / 3.92) ** 2)) / len(g)
            r[m], r[m + "_lo"], r[m + "_hi"] = mu, mu - 1.96 * se, mu + 1.96 * se
        pooled.append(r)
    return pd.concat([A, pd.DataFrame(pooled)], ignore_index=True)


def f1(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1f}"


def ci(r, m):
    if np.isnan(r[m + "_lo"]):
        return f1(r[m])
    return f"{r[m]:.1f} [{r[m + '_lo']:.1f}, {r[m + '_hi']:.1f}]"


CCAL = (0.0579, 2.3919)        # headline (author's decision 2026-10-28): trace-calibrated GE, agent C
C1 = (0.15, 1.0286)
CM20 = (0.2463, 3.9614)
TR_AL = (-1.0, 0.0)            # measured C2-uplink trace replay, aligned with the window
TR_SH = (-2.0, 0.0)            # same trace, random circular shift


def cond_name(p, tb):
    if p == 0:
        return "lossless"
    if (p, tb) == CCAL:
        return "Ccal (p=0.058, T_B=2.39 s)"
    if (p, tb) == TR_AL:
        return "trace replay, aligned"
    if (p, tb) == TR_SH:
        return "trace replay, shifted"
    if (p, tb) == CM20:
        return "M_20_1 stress (p=0.25, T_B=3.96 s)"
    return f"p={p:g}, T_B={tb:.2f} s"


def cond_tex(p, tb):
    if p == -1:
        return r"replay of the measured C2-uplink outage trace aligned with the window"
    if p == -2:
        return r"replay of the measured C2-uplink outage trace, random circular shift"
    return rf"physical-time Gilbert--Elliott, $p={p:g}$, $T_B={tb:.2f}$\,s"


G_NOTE = (r" Twin feed: onboard detections with the perception chain of Section~X (ground-truth-free synchronisation,"
          r" flight-held-out mount, no geofence, reprojection identity, $\tau=3^\circ$); its 5\,Hz datagrams and 20\,Hz pose"
          r" packets are placed on the same physical clock as the video frames.")


def table3(A, clips, p, tb, kbps, tag, note=""):
    rows = []
    for c in [x["clip"] for x in clips]:
        cl = A[(A["clip"] == c) & (A.kbps == kbps) & (A.p == 0)]
        lo = A[(A["clip"] == c) & (A.kbps == kbps) & (A.p == p) & (np.isclose(A.T_B_s, tb))]
        if lo.empty:
            continue
        for cfg in CFG_ORDER:
            q = lo[lo.config == cfg]
            if q.empty:
                continue
            q = q.iloc[0]; c0 = cl[cl.config == cfg]
            rows.append({"clip": c, "stream": CFG_LAB[cfg], "n_mc": int(q.n_mc_video),
                         "lossless_task_pct": f1(c0.recall_disp_pct.iloc[0]) if len(c0) else "--",
                         "task_under_loss_pct": ci(q, "recall_fresh_pct"), "task_displayed_pct": ci(q, "recall_disp_pct"),
                         "frozen_pct": ci(q, "frozen_pct"), "corrupt30_pct": ci(q, "corrupt30_pct"),
                         "stale_display_pct": ci(q, "stale_new_pct"), "stale_without_cue_pct": ci(q, "stale_new_pct"),
                         "cue": "none (standard player)"})
        q = lo.iloc[0]; c0 = cl.iloc[0] if len(cl) else None
        rows.append({"clip": c, "stream": "Twin, contract (R=1, real detector, dense_G)", "n_mc": int(q.n_mc_twin),
                     "lossless_task_pct": f1(c0.twin_live_pos_pct) if c0 is not None else "--",
                     "task_under_loss_pct": ci(q, "twin_live_pos_pct"), "task_displayed_pct": "--",
                     "frozen_pct": "--", "corrupt30_pct": "--", "stale_display_pct": ci(q, "twin_inst_none_live_pct"),
                     "stale_without_cue_pct": ci(q, "twin_ff_contract_pct") + " (design: 0)", "cue": "IN_FRUSTUM_UNCONFIRMED / OOF"})
        rows.append({"clip": c, "stream": "Twin, hold-last (same feed)", "n_mc": int(q.n_mc_twin),
                     "lossless_task_pct": "--", "task_under_loss_pct": "--", "task_displayed_pct": "--", "frozen_pct": "--",
                     "corrupt30_pct": "--", "stale_display_pct": ci(q, "twin_inst_none_live_pct"),
                     "stale_without_cue_pct": ci(q, "twin_inst_none_live_pct") + " (design: all)", "cue": "none"})
    D = pd.DataFrame(rows)
    D.to_csv(T / f"t_video2_table3{tag}_G.csv", index=False)
    lines = [r"\begin{table*}[t]", r"\centering\scriptsize",
             rf"\caption{{Video vs.\ twin under one shared channel realisation per rollout ({cond_tex(p, tb)}, {kbps}\,kbps target), "
             r"50 Monte Carlo rollouts per clip, mean [95\,\% CI]. Task: video = YOLOE-26s-seg hit (IoU$\ge$0.25) on the displayed picture, counted only if the picture is $\le\tau_s=1$\,s old; "
             r"twin = an in-frustum support shown LIVE. Stale display: video = displayed picture older than $\tau_s$; twin = no in-frustum support confirmed in the last $\tau_s$. "
             r"Stale without cue: share of instants showing stale information with no staleness indication." + note + G_NOTE + "}",
             rf"\label{{tab:video-degradation{tag.replace('_', '-')}-G}}",
             r"\begin{tabular}{llrlllll}", r"\toprule",
             r"Clip & Stream & Lossless task (\%) & Task under loss (\%) & Frozen (\%) & PSNR-Y$<$30\,dB (\%) & Stale display (\%) & Stale without cue (\%) \\", r"\midrule"]
    last = None
    for _, r in D.iterrows():
        if last is not None and r["clip"] != last:
            lines.append(r"\midrule")
        last = r["clip"]
        lines.append(" & ".join([r["clip"], r.stream, r.lossless_task_pct, r.task_under_loss_pct, r.frozen_pct, r.corrupt30_pct,
                                 r.stale_display_pct, r.stale_without_cue_pct.replace("(design: 0)", "(design 0)").replace("(design: all)", "")]).replace("%", r"\%") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (T / f"t_video2_table3{tag}_G.tex").write_text("\n".join(lines), encoding="utf-8")
    return D


def clean_vs_rate(clips):
    rows = []
    enc = {}
    for f in glob.glob(str(VDIR / "*" / "encode_meta_*.json")):
        m = json.load(open(f, encoding="utf-8"))
        for e in m["encodes"]:
            enc[(e["clip"], e["config"], e["kbps"])] = e
    for (c, cfg, k), e in sorted(enc.items()):
        cj = json.load(open(VDIR / c / f"clean_{cfg}_{k}.json", encoding="utf-8"))
        ps = np.minimum(np.asarray(cj["psnr_vs_ref_samp"]), 99.0)
        hp = np.asarray(cj["hit_pos"], float)
        plo, phi = block_boot(ps); rlo, rhi = block_boot(hp * 100) if len(hp) >= 20 else (np.nan, np.nan)  # blocks of 10 positives; n<20: not estimable
        rows.append({"clip": c, "config": cfg, "kbps_target": k, "actual_kbps": e["actual_kbps"], "total_kbps_incl_parity": e["total_kbps_incl_parity"],
                     "n_idr": e["n_idr_frames"], "psnr_y_vs_ref_db": round(ps.mean(), 2), "psnr_lo": round(plo, 2), "psnr_hi": round(phi, 2),
                     "n_pos": len(hp), "recall_iou25_pct": round(100 * hp.mean(), 1) if len(hp) else None,
                     "recall_lo": round(rlo, 1), "recall_hi": round(rhi, 1)})
    D = pd.DataFrame(rows).sort_values(["clip", "config", "kbps_target"])
    D.to_csv(T / "t_video2_clean_vs_rate.csv", index=False)
    E = pd.DataFrame([{**{k: v for k, v in e.items() if k != "parity_vs_authors"},
                       **{("authors_" + k2 if not k2.startswith("authors") else k2): v2 for k2, v2 in e.get("parity_vs_authors", {}).items()}}
                      for e in enc.values()]).sort_values(["clip", "config", "kbps"])
    E.to_csv(T / "t_video2_encodes.csv", index=False)
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{Lossless operating points of the re-encoded clips (720$\times$1280, 30\,fps, 4 slices, zerolatency). PSNR-Y against the 720p reference on 200 sampled frames; "
             r"recall = YOLOE-26s-seg box with IoU$\ge$0.25 against the reference box on the reference-positive sampled frames ($n$). 95\,\% CI by moving-block bootstrap (1\,s blocks). "
             r"H.264+FEC: source rate reduced so that source+parity $\le$ the unprotected H.264 bytes.}",
             r"\label{tab:video-clean-rate}", r"\begin{tabular}{llrrrll}", r"\toprule",
             r"Clip ($n$) & Stream & Target & Actual (kbps) & IDR & PSNR-Y (dB) & Recall (\%) \\", r"\midrule"]
    last = None
    for _, r in D.iterrows():
        if last is not None and r["clip"] != last:
            lines.append(r"\midrule")
        last = r["clip"]
        act = f"{r.actual_kbps:.0f}" + (f" (+par.\\ {r.total_kbps_incl_parity:.0f})" if r.config == "h264fec" else "")
        lines.append(f"{r["clip"]} ({r.n_pos}) & {CFG_LAB[r.config]} & {r.kbps_target} & {act} & {r.n_idr} & "
                     f"{r.psnr_y_vs_ref_db:.1f} [{r.psnr_lo:.1f}, {r.psnr_hi:.1f}] & {r.recall_iou25_pct:.1f} "
                     + (f"[{r.recall_lo:.1f}, {r.recall_hi:.1f}]" if not np.isnan(r.recall_lo) else r"($n<20$)") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (T / "t_video2_clean_vs_rate.tex").write_text("\n".join(lines), encoding="utf-8")
    return D


def old_vs_new(A):
    paper = pd.read_csv(REPRO / "matched_video_degradation_benchmark.csv")
    s3 = []
    for f in glob.glob(str(HEAVY / "video_matched_rollouts_H26*_500.jsonl")):
        s3 += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    s3 = pd.DataFrame(s3)
    rows = []
    for codec, cfg in (("H.264", "h264"), ("H.265", "h265")):
        pp = paper[(paper.stream_type == codec) & (paper.target_kbps == 500) & np.isclose(paper.p_loss, 0.15) & (paper.burst_len == 5)]
        q3 = s3[(s3.codec == codec) & (s3.channel == "T") & np.isclose(s3.p_loss, 0.15) & np.isclose(s3.burst, 1.0286, atol=1e-3)]
        for clip in sorted(A["clip"].unique()):
            n = A[(A["clip"] == clip) & (A.config == cfg) & (A.kbps == 500) & (A.p == 0.15) & np.isclose(A.T_B_s, 1.0286)]
            if n.empty:
                continue
            n = n.iloc[0]
            rows.append({"codec": codec, "clip": clip,
                         "paper_freeze_pct (per-packet GE, 2 MC)": float(pp.video_freeze_corrupt_pct.iloc[0]) if len(pp) else None,
                         "paper_recall_pct": float(pp.obstacle_continuity_recall_pct.iloc[0]) if len(pp) else None,
                         "S3_frozen_pct (A1, T_B=1.03, 50 MC)": round(q3.frozen_pct.mean(), 1), "S3_corrupt30_pct (BGR)": round(q3.corrupt30_pct.mean(), 1),
                         "S3_recall_pct": round(q3.recall_iou_pct.mean(), 1), "S3_twin_live_pct": round(q3.twin_live_at_pos_pct.mean(), 1),
                         "new_frozen_pct": round(n.frozen_pct, 1), "new_corrupt30_pct (PSNR-Y)": round(n.corrupt30_pct, 1),
                         "new_recall_s3def_pct": round(n.recall_s3_pct, 1), "new_recall_fresh_pct": round(n.recall_fresh_pct, 1),
                         "new_stale_without_cue_pct": round(n.stale_new_pct, 1), "new_twin_live_pos_pct": round(n.twin_live_pos_pct, 1),
                         "new_twin_stale_display_pct": round(n.twin_inst_none_live_pct, 1)})
            nc = A[(A["clip"] == clip) & (A.config == cfg) & (A.kbps == 500) & (A.p == CCAL[0]) & np.isclose(A.T_B_s, CCAL[1])]
            if len(nc):
                nc = nc.iloc[0]
                rows[-1].update({"Ccal_frozen_pct": round(nc.frozen_pct, 1), "Ccal_corrupt30_pct": round(nc.corrupt30_pct, 1),
                                 "Ccal_recall_fresh_pct": round(nc.recall_fresh_pct, 1), "Ccal_stale_without_cue_pct": round(nc.stale_new_pct, 1),
                                 "Ccal_twin_live_pos_pct": round(nc.twin_live_pos_pct, 1), "Ccal_twin_stale_display_pct": round(nc.twin_inst_none_live_pct, 1)})
    pd.DataFrame(rows).to_csv(T / "t_video2_old_vs_new.csv", index=False)


def fig_main(A, clips, kbps=500, p=0.15):
    cl = [c["clip"] for c in clips if not A[(A["clip"] == c["clip"]) & (A.p == p)].empty]
    fig, ax = plt.subplots(2, len(cl), figsize=(1.9 * len(cl) + 0.6, 4.4), sharex=True, squeeze=False)
    xs = np.array(TB_GRID)
    for j, c in enumerate(cl):
        S = A[(A["clip"] == c) & (A.kbps == kbps)]
        for cfg in CFG_ORDER:
            q = S[(S.config == cfg) & (S.p == p)].sort_values("T_B_s")
            if q.empty:
                continue
            off = 1 + 0.04 * (CFG_ORDER.index(cfg) - 1.5)
            for i, (m, a) in enumerate((("recall_fresh_pct", ax[0, j]), ("stale_new_pct", ax[1, j]))):
                a.errorbar(q.T_B_s * off, q[m], yerr=[q[m] - q[m + "_lo"], q[m + "_hi"] - q[m]], color=COL[cfg], marker=MK[cfg], ls=LS[cfg],
                           lw=1.4, ms=4, capsize=2, label=CFG_LAB[cfg] if j == 0 and i == 0 else None)
        q = S[(S.config == S.config.iloc[0]) & (S.p == p)].sort_values("T_B_s")
        ax[0, j].errorbar(q.T_B_s, q.twin_live_pos_pct, yerr=[q.twin_live_pos_pct - q.twin_live_pos_pct_lo, q.twin_live_pos_pct_hi - q.twin_live_pos_pct],
                          color=COL["twin"], marker=MK["twin"], lw=1.8, ms=5, capsize=2, label="Twin contract (dense_G): support LIVE" if j == 0 else None)
        ax[1, j].errorbar(q.T_B_s, q.twin_inst_none_live_pct, yerr=[q.twin_inst_none_live_pct - q.twin_inst_none_live_pct_lo,
                                                                     q.twin_inst_none_live_pct_hi - q.twin_inst_none_live_pct],
                          color=COL["hold"], marker=MK["hold"], ls=LS["hold"], lw=1.4, ms=5, capsize=2, label="Twin hold-last (stale shown LIVE)" if j == 0 else None)
        ax[1, j].plot(xs, np.zeros(3), color=COL["twin"], marker=MK["twin"], lw=1.8, ms=5, label="Twin contract (0 by design)" if j == 0 else None)
        c0 = S[(S.p == 0)]
        if len(c0):
            ax[0, j].axhline(c0.twin_live_pos_pct.iloc[0], color=COL["twin"], lw=0.8, ls=(0, (1, 2)))
        rec = [x for x in clips if x["clip"] == c][0]
        npos = int(A[(A["clip"] == c)].iloc[0].get("n_pos", 0)) if "n_pos" in A else None
        ax[0, j].set_title(f"{c}: {rec['flight']}\nt={rec['t0_video_s']:.0f}-{rec['t0_video_s'] + 20:.0f} s", fontsize=7.5)
        ax[1, j].set_xscale("log"); ax[1, j].set_xticks(xs); ax[1, j].set_xticklabels([f"{x:.2f}" for x in xs])
        ax[1, j].set_xlabel(r"mean burst $T_B$ (s)")
        for a in ax[:, j]:
            a.grid(axis="y", color="#dddddd", lw=0.5); a.set_ylim(-3, 103)
    ax[0, 0].set_ylabel("task success (%)\nvideo: fresh hit IoU≥0.25\ntwin: in-FoV support LIVE")
    ax[1, 0].set_ylabel("instants showing stale\ninformation without cue (%)")
    h1, l1 = ax[0, 0].get_legend_handles_labels(); h2, l2 = ax[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2[-2:], l1 + l2[-2:], loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"Same physical-time GE realisation for video RTP packets and twin packets, p={p}, {kbps} kbps, 50 MC, 95% CI", fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_video2_tb_sweep_p015_G.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_conditions(A, clips, kbps=500):
    """Main figure (replaces Fig. 3a,b): per clip, headline Ccal next to lossless, trace replay and stress."""
    conds = [(0.0, 0.0), CCAL, TR_SH, TR_AL, C1, CM20]
    labs = ["loss-\nless", "Ccal\n(head-\nline)", "trace\nshift", "trace\nalign", "C1\nstress", "M20_1\nstress"]
    cl = [c["clip"] for c in clips if not A[(A["clip"] == c["clip"])].empty]
    fig, ax = plt.subplots(2, len(cl), figsize=(2.6 * len(cl) + 0.6, 5.0), sharex=True, squeeze=False)
    x = np.arange(len(conds))
    ymax2 = {}
    for j, c in enumerate(cl):
        S = A[(A["clip"] == c) & (A.kbps == kbps)]
        series = CFG_ORDER + ["twin", "hold"]
        for i, srs in enumerate(series):
            for row, (mv, mt) in enumerate((("recall_fresh_pct", "twin_live_pos_pct"), ("stale_new_pct", "twin_inst_none_live_pct"))):
                if srs == "hold" and row == 0:
                    continue
                vals, lo, hi = [], [], []
                for p, tb in conds:
                    q = S[(S.p == p) & np.isclose(S.T_B_s, tb)]
                    q = q[q.config == srs] if srs in CFG_ORDER else q.iloc[:1]
                    if q.empty:
                        vals.append(np.nan); lo.append(0); hi.append(0); continue
                    r = q.iloc[0]
                    m = "twin_ff_contract_pct" if (srs == "twin" and row == 1) else (mv if srs in CFG_ORDER else mt)
                    v = r[m]; vals.append(v)
                    lo.append(0 if np.isnan(r[m + "_lo"]) else v - r[m + "_lo"]); hi.append(0 if np.isnan(r[m + "_hi"]) else r[m + "_hi"] - v)
                lab = {"twin": "Twin contract (task: support LIVE; stale w/o cue: 0 by design)",
                       "hold": "Twin hold-last (stale shown LIVE)"}.get(srs, CFG_LAB.get(srs))
                ax[row, j].errorbar(x + 0.11 * (i - 2.5), vals, yerr=[lo, hi], color=COL[srs], marker=MK[srs], ls="none", ms=4, capsize=1.5,
                                    label=lab if (j == 0 and (row == 0 or srs == "hold")) else None)
                if row == 1 and np.isfinite(np.asarray(vals, float)).any():
                    ymax2[j] = max(ymax2.get(j, 0), float(np.nanmax(np.asarray(vals, float) + np.asarray(hi, float))))
        for a in ax[:, j]:
            a.axvspan(0.5, 1.5, color="#f0f0f0", zorder=0)
            a.grid(axis="y", color="#dddddd", lw=0.5)
        ax[0, j].set_ylim(-3, 103)
        top = max(15.0, 1.15 * ymax2.get(j, 0)); ax[1, j].set_ylim(-0.04 * top, top)
        rec = [x_ for x_ in clips if x_["clip"] == c][0]
        npos = sum(1 for b in json.load(open(VDIR / c / "ref_boxes.json")) if b is not None)
        ax[0, j].set_title(f"{c}: {rec['flight']}, t={rec['t0_video_s']:.0f}-{rec['t0_video_s'] + 20:.0f} s\n(n_pos={npos})", fontsize=7)
        ax[1, j].set_xticks(x); ax[1, j].set_xticklabels(labs, fontsize=5.8)
    ax[0, 0].set_ylabel("task success (%)\nvideo: fresh hit, IoU≥0.25\ntwin: in-FoV support LIVE")
    ax[1, 0].set_ylabel("instants showing stale\ninformation without cue (%)\n(panel-specific scale)")
    h1, l1 = ax[0, 0].get_legend_handles_labels(); h2, l2 = ax[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Video ({kbps} kbps target) vs twin (dense_G feed), same channel realisation and instants per rollout; 50 MC, 95% CI of the mean", fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_video2_vs_twin_G.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_grid(A, clips, kbps=500):
    cl = [c["clip"] for c in clips if not A[(A["clip"] == c["clip"]) & (A.p > 0)].empty]
    conds = [CCAL, TR_SH, TR_AL] + [(p, tb) for p in P_GRID for tb in TB_GRID] + [CM20]
    fig, ax = plt.subplots(1, len(cl), figsize=(2.2 * len(cl) + 0.6, 2.8), sharey=True, squeeze=False)
    x = np.arange(len(conds))
    for j, c in enumerate(cl):
        S = A[(A["clip"] == c) & (A.kbps == kbps)]
        for i, cfg in enumerate(CFG_ORDER + ["hold"]):
            vals, lo, hi = [], [], []
            for p, tb in conds:
                q = S[(S.p == p) & np.isclose(S.T_B_s, tb)]
                q = q[q.config == cfg] if cfg != "hold" else q.iloc[:1]
                m = "stale_new_pct" if cfg != "hold" else "twin_inst_none_live_pct"
                if q.empty:
                    vals.append(np.nan); lo.append(0); hi.append(0); continue
                r = q.iloc[0]; vals.append(r[m]); lo.append(r[m] - r[m + "_lo"]); hi.append(r[m + "_hi"] - r[m])
            ax[0, j].errorbar(x + 0.12 * (i - 2), vals, yerr=[lo, hi], color=COL[cfg], marker=MK[cfg], ls="none", ms=3.5, capsize=1.5,
                              label=(CFG_LAB.get(cfg, "Twin hold-last")) if j == 0 else None)
        ax[0, j].axhline(0, color=COL["twin"], lw=1.5, label="Twin contract (0 by design)" if j == 0 else None)
        ax[0, j].set_xticks(x); ax[0, j].set_xticklabels([{CCAL: "Ccal", TR_SH: "trace sh.", TR_AL: "trace al.", CM20: "M20_1 0.25/4.0"}.get((p, tb), f"{p:.2f}/{tb:.1f}") for p, tb in conds], rotation=70, fontsize=6)
        ax[0, j].set_title(c, fontsize=8); ax[0, j].grid(axis="y", color="#dddddd", lw=0.5); ax[0, j].set_xlabel("p / T_B (s)")
    ax[0, 0].set_ylabel("instants with stale info\nand no cue (%)")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_video2_grid_G.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    clips, V, W = load()
    A = agg(V, W)
    A.to_csv(T / "t_video2_all_G.csv", index=False, float_format="%.3f")
    trace_note = (r" Trace replay: agent C's \texttt{TraceChannel} (s64) on the outage trace of the C2 MAVLink uplink of the same flight"
                  r" ($\approx$1\,s resolution, unobservable intervals loss-free); not a per-packet trace of the video link.")
    table3(A, clips, 0.15, 1.0286, 500, "_c1stress", " Stress condition C1 of the earlier grid.")
    table3(A, clips, 0.30, 3.0857, 500, "_worst", " Stress condition.")
    table3(A, clips, -1.0, 0.0, 500, "_trace_aligned", trace_note)
    table3(A, clips, -2.0, 0.0, 500, "_trace_shift", trace_note)
    c2 = (r" $(p,T_B)$ calibrated by agent C (s62, simulated method of moments) on outages of the C2 MAVLink"
          r" uplink observed at $\approx$1\,s resolution (\texttt{t\_channel\_calibration.json}); not a per-packet trace of the video link.")
    table3(A, clips, 0.0579, 2.3919, 500, "", " Headline condition Ccal (pooled airborne fit):" + c2)
    table3(A, clips, 0.2463, 3.9614, 500, "_stress", r" Measured stress condition of flight M\_20\_1 (trajectory-indexed SMM fit):" + c2)
    means_table(A)
    dense_vs_G(clips)
    clock_check()
    checks(A, V, W)
    fig_main(A, clips)
    fig_conditions(A, clips)
    fig_grid(A, clips)
    print("rows:", len(V), "video rollouts,", len(W), "twin rollouts")



# ----------------------------------------------------------------------------------------------------------------
# S27 additions (agent V2): equal-weight means, dense vs dense_G on the twin side, clock check, video identity checks
# ----------------------------------------------------------------------------------------------------------------
KEY = ["clip", "p", "tb", "mc"]
CLIP_ORDER = ["A1", "B1", "A2", "A3"]
TW_CMP = ["live_pos_pct", "inst_none_live_pct", "infov_pos_pct", "n_infov_pairs", "live_ent_pct", "stale_ent_pct",
          "ff_contract_pct", "unwarned_stale_pct", "stale_episodes", "warned_ep_pct", "ttw_mean_s", "obs_loss_window",
          "pose_loss_window"]


def load_twin(name):
    W = pd.DataFrame([json.loads(l) for l in open(VDIR / name, encoding="utf-8") if l.strip()]).drop_duplicates(subset=KEY)
    W["p"] = W["p"].round(4); W["tb"] = W["tb"].round(4)
    return W


def pool(rows):
    """Equal-weight mean over clips; CI from the per-clip CI half-widths (same rule as the ALL rows of S24).
    Clips with an undefined mean (e.g. no stale episode, so no time to warning) are left out."""
    rows = [r for r in rows if not np.isnan(r[0])]
    if not rows:
        return np.nan, np.nan, np.nan
    mu = float(np.mean([r[0] for r in rows]))
    se = np.sqrt(np.nansum([((r[2] - r[1]) / 3.92) ** 2 for r in rows])) / len(rows)
    return mu, mu - 1.96 * se, mu + 1.96 * se


def fmt(t, d=1):
    m, lo, hi = t
    if m is None or np.isnan(m):
        return "--"
    return f"{m:.{d}f}" if np.isnan(lo) else f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def means_table(A):
    """Equal-weight means over the 4 clips, Ccal and C1 (500 kbps), video and twin (dense_G; dense for reference)."""
    Wd = load_twin("twin_rollouts.jsonl")
    allr = A[A["clip"].str.startswith("ALL") & (A.kbps == 500)]
    out = []
    for cname, (p, tb) in (("Ccal", CCAL), ("C1", C1)):
        q = allr[(allr.p == p) & np.isclose(allr.T_B_s, tb)]
        c0 = allr[allr.p == 0]
        for cfg in CFG_ORDER:
            r = q[q.config == cfg].iloc[0]; r0 = c0[c0.config == cfg].iloc[0]
            g = lambda m: (r[m], r[m + "_lo"], r[m + "_hi"])  # noqa: E731
            out.append({"condition": cname, "stream": CFG_LAB[cfg], "lossless_task_pct": f"{r0.recall_disp_pct:.1f}",
                        "task_under_loss_pct": fmt(g("recall_fresh_pct")), "frozen_pct": fmt(g("frozen_pct")),
                        "stale_display_pct": fmt(g("stale_new_pct")), "stale_without_cue_pct": fmt(g("stale_new_pct")),
                        "ttw_mean_s": "never (no cue)", "n_mc": int(r.n_mc_video)})
        r = q.iloc[0]; r0 = c0.iloc[0]
        g = lambda m: (r[m], r[m + "_lo"], r[m + "_hi"])  # noqa: E731
        out.append({"condition": cname, "stream": "Twin contract, dense_G", "lossless_task_pct": f"{r0.twin_live_pos_pct:.1f}",
                    "task_under_loss_pct": fmt(g("twin_live_pos_pct")), "frozen_pct": "--",
                    "stale_display_pct": fmt(g("twin_inst_none_live_pct")),
                    "stale_without_cue_pct": fmt(g("twin_ff_contract_pct")) + " (design 0)",
                    "ttw_mean_s": fmt(g("twin_ttw_mean_s"), 3), "n_mc": int(r.n_mc_twin)})
        out.append({"condition": cname, "stream": "Twin hold-last, dense_G", "lossless_task_pct": "--", "task_under_loss_pct": "--",
                    "frozen_pct": "--", "stale_display_pct": fmt(g("twin_inst_none_live_pct")),
                    "stale_without_cue_pct": fmt(g("twin_inst_none_live_pct")), "ttw_mean_s": "never (no cue)", "n_mc": int(r.n_mc_twin)})
        # reference: the same twin with S2's 'dense' feed (S23), pooled with the same rule
        per = {m: [] for m in ("live_pos_pct", "inst_none_live_pct", "ttw_mean_s")}
        for c in CLIP_ORDER:
            w = Wd[(Wd["clip"] == c) & (Wd.p == p) & np.isclose(Wd.tb, tb)]
            for m in per:
                per[m].append(mci(w[m].tolist()))
        l0 = np.mean([Wd[(Wd["clip"] == c) & (Wd.p == 0)].live_pos_pct.iloc[0] for c in CLIP_ORDER])
        out.append({"condition": cname, "stream": "Twin contract, dense (S2 feed, reference)", "lossless_task_pct": f"{l0:.1f}",
                    "task_under_loss_pct": fmt(pool(per["live_pos_pct"])), "frozen_pct": "--",
                    "stale_display_pct": fmt(pool(per["inst_none_live_pct"])), "stale_without_cue_pct": "0 (design)",
                    "ttw_mean_s": fmt(pool(per["ttw_mean_s"]), 3), "n_mc": 200})
        out.append({"condition": cname, "stream": "Twin hold-last, dense (S2 feed, reference)", "lossless_task_pct": "--",
                    "task_under_loss_pct": "--", "frozen_pct": "--", "stale_display_pct": fmt(pool(per["inst_none_live_pct"])),
                    "stale_without_cue_pct": fmt(pool(per["inst_none_live_pct"])), "ttw_mean_s": "never (no cue)", "n_mc": 200})
    D = pd.DataFrame(out)
    D.to_csv(T / "t_video2_means_G.csv", index=False)
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{Equal-weight means over the four clips (A1, A2, A3, B1), 500\,kbps target, 50 Monte Carlo rollouts per clip and"
             r" condition, mean [95\,\% CI] (CI combined from the per-clip CIs of the mean). Headline Ccal ($p=0.058$, $T_B=2.39$\,s) and"
             r" stress C1 ($p=0.15$, $T_B=1.03$\,s). Definitions as in Table~3. The twin uses the perception chain of Section~X;"
             r" the rows marked \emph{dense} use the earlier feed (authors' synchronisation, mount and geofence; nearest-support"
             r" association) and are given for reference only.}",
             r"\label{tab:video-means-G}", r"\begin{tabular}{llllll}", r"\toprule",
             r"Cond. & Stream & Lossless task (\%) & Task under loss (\%) & Stale display (\%) & Stale without cue (\%) \\", r"\midrule"]
    last = None
    for _, r in D.iterrows():
        if last is not None and r.condition != last:
            lines.append(r"\midrule")
        last = r.condition
        lines.append(" & ".join([r.condition, r.stream.replace("_G", r"\_G"), r.lossless_task_pct, r.task_under_loss_pct,
                                 r.stale_display_pct, r.stale_without_cue_pct]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (T / "t_video2_means_G.tex").write_text("\n".join(lines), encoding="utf-8")
    return D


def paired(Wa, Wb, clips, conds, metrics, lab_a, lab_b):
    """Per clip and pooled: mean [CI] of a, of b, and of the paired difference b - a (same (clip, p, T_B, mc))."""
    M = Wa.merge(Wb, on=KEY, suffixes=("_a", "_b"))
    assert (M.seed_a == M.seed_b).all()
    rows = []
    for cname, (p, tb) in conds:
        per = {}
        for c in clips:
            q = M[(M["clip"] == c) & (M.p == p) & np.isclose(M.tb, tb)]
            r = {"condition": cname, "clip": c, "n_pairs": len(q)}
            for m in metrics:
                a = pd.to_numeric(q[m + "_a"], errors="coerce"); b = pd.to_numeric(q[m + "_b"], errors="coerce")
                ok = a.notna() & b.notna()
                ta, tb_, td = mci(a.tolist()), mci(b.tolist()), mci((b[ok] - a[ok]).tolist())
                for k, t in ((lab_a, ta), (lab_b, tb_), ("diff", td)):
                    r[f"{m}_{k}"], r[f"{m}_{k}_lo"], r[f"{m}_{k}_hi"] = t
                    per.setdefault((m, k), []).append(t)
            rows.append(r)
        r = {"condition": cname, "clip": "ALL(" + "+".join(sorted(clips)) + ")", "n_pairs": int(sum(x["n_pairs"] for x in rows[-len(clips):]))}
        for (m, k), lst in per.items():
            lst = [t for t in lst if not np.isnan(t[0])]
            r[f"{m}_{k}"], r[f"{m}_{k}_lo"], r[f"{m}_{k}_hi"] = pool(lst) if lst else (np.nan,) * 3
        rows.append(r)
    return pd.DataFrame(rows)


def dense_vs_G(clips):
    cl = [c["clip"] for c in clips]
    Wd = load_twin("twin_rollouts.jsonl"); Wg = load_twin(TWIN_FILE)
    D = paired(Wd, Wg, cl, (("lossless", (0.0, 0.0)), ("Ccal", CCAL), ("C1", C1)), TW_CMP, "dense", "denseG")
    D.to_csv(T / "t_video2_twin_dense_vs_G.csv", index=False, float_format="%.3f")
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{Twin side of the video comparison, earlier feed (\emph{dense}) vs the perception chain of Section~X"
             r" (\emph{dense\_G}), headline Ccal, 500\,kbps clips, 50 rollouts with the same channel realisation for both feeds"
             r" (same seed, same send instants). Mean [95\,\% CI]; $\Delta$ = paired difference dense\_G $-$ dense.}",
             r"\label{tab:video-twin-dense-vs-G}", r"\begin{tabular}{lllllll}", r"\toprule",
             r"Clip & \multicolumn{3}{c}{Task: in-FoV support LIVE (\%)} & \multicolumn{3}{c}{Stale display = hold-last stale w/o cue (\%)} \\",
             r" & dense & dense\_G & $\Delta$ & dense & dense\_G & $\Delta$ \\", r"\midrule"]
    for _, r in D[D.condition == "Ccal"].iterrows():
        cells = [r["clip"]]
        for m in ("live_pos_pct", "inst_none_live_pct"):
            for k in ("dense", "denseG", "diff"):
                cells.append(fmt((r[f"{m}_{k}"], r[f"{m}_{k}_lo"], r[f"{m}_{k}_hi"])))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (T / "t_video2_twin_dense_vs_G.tex").write_text("\n".join(lines), encoding="utf-8")
    return D


def clock_check():
    """dense_G with the clock alignment of S26 vs without it (diagnostic run, S26 --naive-clock)."""
    f = VDIR / "twin_rollouts_G_naiveclock.jsonl"
    if not f.exists():
        return None
    Wn = load_twin(f.name); Wg = load_twin(TWIN_FILE)
    D = paired(Wn, Wg, CLIP_ORDER, (("lossless", (0.0, 0.0)), ("Ccal", CCAL), ("C1", C1)),
               ["live_pos_pct", "inst_none_live_pct", "obs_loss_window", "ttw_mean_s"], "naive", "aligned")
    D.to_csv(T / "t_video2_twin_G_clockcheck.csv", index=False, float_format="%.3f")
    return D


def checks(A, V, W):
    res = {}
    # (1) video columns of t_video2_all_G.csv identical to S24's t_video2_all.csv (both written with %.3f)
    new = pd.read_csv(T / "t_video2_all_G.csv"); old = pd.read_csv(T / "t_video2_all.csv")
    k = ["clip", "config", "kbps", "p", "T_B_s"]
    vc = ["n_mc_video"] + [m + s for m in VID_M for s in ("", "_lo", "_hi")]
    M = old[k + vc].merge(new[k + vc], on=k, how="outer", suffixes=("_old", "_new"), indicator=True)
    diff = {c: int((~np.isclose(M[c + "_old"], M[c + "_new"], rtol=0, atol=0, equal_nan=True)).sum()) for c in vc}
    res["video_all_csv"] = {"rows_old": len(old), "rows_new": len(new), "rows_matched": int((M._merge == "both").sum()),
                            "cells_differing": int(sum(diff.values())), "identical": bool(sum(diff.values()) == 0 and (M._merge == "both").all())}
    # (2) video rows of every Table 3 variant identical to S24's
    t3 = {}
    for tag in ("", "_c1stress", "_worst", "_stress", "_trace_aligned", "_trace_shift"):
        o = pd.read_csv(T / f"t_video2_table3{tag}.csv", dtype=str); n = pd.read_csv(T / f"t_video2_table3{tag}_G.csv", dtype=str)
        vs = list(CFG_LAB.values())
        o = o[o.stream.isin(vs)].reset_index(drop=True); n = n[n.stream.isin(vs)].reset_index(drop=True)
        t3[tag or "_ccal"] = {"video_rows": len(o), "identical": bool(o.equals(n))}
    res["table3_video_rows"] = t3
    # (3) twin window losses: dense_G (S26) vs dense (S23), rollout by rollout (same realisation and send instants)
    Wd = load_twin("twin_rollouts.jsonl")
    Mw = Wd.merge(W, on=KEY, suffixes=("_d", "_g"))
    res["twin_window_loss_dense_vs_G"] = {"pairs": len(Mw), "same_seed": bool((Mw.seed_d == Mw.seed_g).all()),
                                          "obs_loss_identical": int((Mw.obs_loss_window_d == Mw.obs_loss_window_g).sum()),
                                          "pose_loss_identical": int((Mw.pose_loss_window_d == Mw.pose_loss_window_g).sum())}
    # (4) video packet loss vs twin datagram loss in the window, per rollout (H.264, 500 kbps), Pearson r
    v = V[(V.config == "h264") & (V.kbps == 500) & (V.p != 0)][KEY + ["pkt_loss_realised"]]
    Mv = v.merge(W[KEY + ["obs_loss_window"]], on=KEY)
    res["video_vs_twin_window_loss"] = {"pairs": len(Mv), "pearson_r": round(float(np.corrcoef(Mv.pkt_loss_realised, Mv.obs_loss_window)[0, 1]), 4),
                                        "mean_abs_diff": round(float((Mv.pkt_loss_realised - Mv.obs_loss_window).abs().mean()), 4)}
    (T / "t_video2_G_checks.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
