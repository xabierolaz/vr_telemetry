# -*- coding: utf-8 -*-
"""S103 (agents F, W3) - Paper figure: video against twin on the matched common ground-truth task (agent V4).

Inputs (read only, all written by s135_v4_tables.py):
  (a) tables/t_v4_task_main.csv: recall of the twin, H.264 and H.265 at 500 kbps on the 12 geometry-selected clips
      (1902 instant-support pairs, delta = 0), calibrated C2 GE link, for each identity/memory mode applied to both
      arms; pooled over pairs; error bars = 95 % two-stage clip bootstrap (clips x replications).
  (b) tables/t_v5a_summary.csv (round 5, hierarchical bootstrap; was t_v4_rates.csv): paired difference twin - video in recall against the video rate (250, 500, 1000 kbps),
      blind tracks with 1 s memory and 3 deg gate with the latest observation, calibrated C2 GE link; clip bootstrap.
  (c) tables/t_v5b_channel_stale.csv (round 5; was t_v4_stale.csv): link-caused staleness on the same instants Q_T (at least one in-view support already
      discovered by the twin), blind tracks: twin with no in-view support live because of the link, and video
      showing a picture older than 1 s; per link condition; clip bootstrap.
Output: figures/paper/fig_video_vs_twin.pdf/.png
Usage: PY s103_fig_video_twin.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s100_paper_style as S  # noqa: E402

MODES = [("B", "W1", "Blind tracks,\n1 s memory"), ("B", "W0", "Blind tracks,\nlatest observation"),
         ("R8", "W1", "Gate 8°,\n1 s memory"), ("R3", "W1", "Gate 3°,\n1 s memory"),
         ("R3", "W0", "Gate 3°,\nlatest observation")]
ARMS = [("twin", "Twin (on board)", S.OI["black"], "D"), ("h264_500", "Video H.264", S.OI["sky"], "o"),
        ("h265_500", "Video H.265", S.OI["blue"], "s")]
LINKS = [("Ccell", "LTE\ntrace"), ("Ctrace", "Aligned\nC2 trace"), ("CGEd", "GE with\nrange"),
         ("Ccal", "Stationary\nGE"), ("C1", "Stress\ngrid")]
# Round 5: panel (b) uses the 95 % hierarchical bootstrap (flight -> clip -> replication) of t_v5a_summary.csv, and
# panel (c) the link conditions that keep the position of the outages (t_v5b_channel_stale.csv, clip bootstrap).
CMP = {"h264_250": "gemelo − H.264 250", "h265_250": "gemelo − H.265 250", "h264_500": "gemelo − H.264 500",
       "h265_500": "gemelo − H.265 500", "h264_1000": "gemelo − H.264 1000", "h265_1000": "gemelo − H.265 1000"}


def _pair(s):
    a, b = s.strip().strip("[]").split(",")
    return float(a), float(b)


def main():
    plt = S.setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    task = {(r["cond"], r["stream"], r["ident"], r["mem"], r["metric"]): r
            for r in S.read_csv("t_v4_task_main.csv") if r["clipset"] == "neutral"}
    rate = {(r["stream"], r["cond"], r["ident"], r["mem"], r["metric"]): r for r in S.read_csv("t_v4_rates.csv")}
    summ = {(r["family"], r["metric"], r["cond"], r["ident"], r["mem"], r["comparison"]): r
            for r in S.read_csv("t_v5a_summary.csv")}
    stale = {(r["condition"], r["video"]): r for r in S.read_csv("t_v5b_channel_stale.csv")}
    # consistency: the 500 kbps rows of t_v4_rates must equal t_v4_task_main
    for s in ("twin", "h264_500", "h265_500"):
        a = S.fnum(rate[(s, "Ccal", "B", "W1", "recall")]["mean"]); b = S.fnum(task[("Ccal", s, "B", "W1", "recall")]["mean"])
        if abs(a - b) > 1e-3:
            print(f"INCONSISTENCY rates vs task {s}: {a} vs {b}")

    fig = plt.figure(figsize=(S.FULL, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], width_ratios=[0.88, 1.12], hspace=0.48, wspace=0.38)
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])

    # ---------------- (a) recall by identity/memory mode
    x = np.arange(len(MODES)); off = {"twin": -0.22, "h264_500": 0.0, "h265_500": 0.22}
    for s, lab, col, mk in ARMS:
        for xi, (i, m, _) in zip(x, MODES):
            r = task[("Ccal", s, i, m, "recall")]
            mu, lo, hi = S.fnum(r["mean"]), S.fnum(r["clip_lo"]), S.fnum(r["clip_hi"])
            a.errorbar(xi + off[s], mu, yerr=[[mu - lo], [hi - mu]], fmt="none", ecolor=col, elinewidth=0.9, capsize=2, zorder=2)
            a.scatter(xi + off[s], mu, s=36, marker=mk, color=col, edgecolors="white", linewidths=0.5, zorder=3)
    a.set_xticks(x); a.set_xticklabels([lab for *_, lab in MODES])
    a.set_xlim(-0.5, len(MODES) - 0.5); a.set_ylim(0, 80)
    a.grid(axis="x", visible=False)
    a.set_ylabel("In-view supports shown\n(% of 1902 instant–support pairs)")
    a.set_xlabel("Identity rule and memory, applied to both streams")
    h = [Line2D([], [], ls="", marker=mk, ms=6, mfc=col, mec=col, label=lab) for _, lab, col, mk in ARMS]
    a.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.6)
    S.panel_letter(a, "a")

    # ---------------- (b) twin - video against the video rate
    kb = np.array([250, 500, 1000])
    for (i, m, ls, lab) in (("B", "W1", "-", "blind tracks, 1 s"), ("R3", "W0", "--", "gate 3°, latest")):
        for s, col, mk, dx in (("h264", S.OI["sky"], "o", -0.025), ("h265", S.OI["blue"], "s", 0.025)):
            ys, lo, hi = [], [], []
            for k in kb:
                fam = "rate" if k != 500 else ("central" if (i, m) == ("B", "W1") else "settings")
                r = summ[(fam, "recall", "Ccal", i, m, CMP[f"{s}_{k}"])]
                ys.append(S.fnum(r["point"])); lo.append(S.fnum(r["hier_lo95"])); hi.append(S.fnum(r["hier_hi95"]))
            ys, lo, hi = map(np.array, (ys, lo, hi))
            xx = kb * (1 + dx) * (1.0 if i == "B" else 1.06)
            b.errorbar(xx, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor=col, elinewidth=0.7, capsize=1.5, alpha=0.8, zorder=2)
            b.plot(xx, ys, ls=ls, color=col, marker=mk, ms=4.5, mfc=col if i == "B" else "white", mec=col, lw=1.0, zorder=3)
    b.axhline(0, color=S.INK2, lw=0.8, zorder=1)
    b.set_xscale("log"); b.set_xticks(kb); b.set_xticklabels([str(k) for k in kb]); b.minorticks_off()
    b.set_xlabel("Video target rate (kbps)")
    b.set_ylabel("Twin − video (recall, points)")
    hb = [Line2D([], [], ls="-", color=S.OI["sky"], marker="o", ms=4.5, label="H.264"),
          Line2D([], [], ls="-", color=S.OI["blue"], marker="s", ms=4.5, label="H.265"),
          Line2D([], [], ls="-", color=S.INK2, label="blind tracks, 1 s"),
          Line2D([], [], ls="--", color=S.INK2, marker="o", mfc="white", ms=4.5, label="gate 3°, latest")]
    b.legend(handles=hb, loc="upper right", fontsize=7.0, handlelength=1.8)
    S.panel_letter(b, "b", x=0.02)

    # ---------------- (c) link-caused staleness on the same instants
    xl = np.arange(len(LINKS)); w = 0.27
    rows = [("twin", "Twin: no support live (link)", S.OI["vermillion"]),
            ("h264_500", "Video H.264: picture > 1 s old", S.OI["sky"]),
            ("h265_500", "Video H.265: picture > 1 s old", S.OI["blue"])]
    for k, (s, lab, col) in enumerate(rows):
        ys, lo, hi = [], [], []
        for cond, _ in LINKS:
            if s == "twin":
                r = stale[(cond, "h264_500")]; y = S.fnum(r["twin_link_stale_pct"]); a, b = _pair(r["twin_ci_clip"])
            else:
                r = stale[(cond, s)]; y = S.fnum(r["video_disp_stale_pct"]); a, b = _pair(r["video_ci_clip"])
            ys.append(y); lo.append(a); hi.append(b)
        ys, lo, hi = map(np.array, (ys, lo, hi))
        lo = np.where(np.isfinite(lo), lo, ys); hi = np.where(np.isfinite(hi), hi, ys)
        c.bar(xl + (k - 1) * w, ys, w * 0.92, color=col, zorder=2)
        c.errorbar(xl + (k - 1) * w, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor=S.INK, elinewidth=0.7, capsize=1.5, zorder=3)
    c.set_xticks(xl); c.set_xticklabels([lab for _, lab in LINKS], fontsize=6.2)
    c.grid(axis="x", visible=False)
    c.set_ylabel("Link-caused staleness\n(% of instants with a discovered\nsupport in view)")
    c.set_ylim(0, 11)
    hc = [Patch(color=col, label=lab) for _, lab, col in rows]
    c.legend(handles=hc, loc="upper left", fontsize=6.9, bbox_to_anchor=(0.0, 1.0))
    S.panel_letter(c, "c", x=0.975); c.texts[-1].set_ha("right")
    S.save(fig, "fig_video_vs_twin")


if __name__ == "__main__":
    main()
