# -*- coding: utf-8 -*-
"""S107 (agent F, F-22) - Paper figure: verification of the Unreal Engine plugin against the reference model.

Inputs (read only), through the loaders of s53_compare_ue_vs_reference.py (imported; s53.main is NOT run):
  local_data/evidence_20261028/ground_service_timelines.csv  reference (Python) ground service, 5 Hz grid
  local_data/evidence_20261028/U/ue_<scenario>_<flight>.csv  states and belief logged by the plugin (+ anchor json)
Scenarios as in fig_ue3_replay_timeline (s53.figure): the logged wire stream without loss and under the seeded GE
realization p = 0.15, T_B = 1.03 s (seed 4242); entities: every entity of M_20_1RR and the M_1_LiDAR+RGB entity with
the largest closed-form jump (s53._pick_switch_entity, same rule).
Entity -> support: majority 'pole_id' of the entity's detections in reproducibility/multiflight_geolocation_errors.csv
(column blind_track_id), so rows are labelled with the support name (P3, T$_{B1}$...) instead of internal track ids.
Changes w.r.t. fig_ue3_replay_timeline: state names of Sec. 3.7 (OUT_OF_VIEW_RETAINED, IN_VIEW_UNCONFIRMED), no
'as shipped' / 'bPiecewiseBelief' / 'Eq. (5)'; the plugin and reference lines are 'cumulative hazard (Eq. 2)', the
dashed line 'closed form (current rate)'; panel letters; Okabe-Ito colours.
Output: figures/paper/fig_ue_verification.pdf/.png
Usage: PY s107_fig_ue_verification.py
"""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s100_paper_style as S  # noqa: E402
import s53_compare_ue_vs_reference as U  # noqa: E402

SCEN = ["authors_wire_lossless", "authors_wire_GE_p15_TB1.03s_seed4242"]
SCEN_NAME = {SCEN[0]: "Lossless", SCEN[1]: "GE, p = 0.15, T$_B$ = 1.03 s"}
STATE_KEY = {"LIVE": "LIVE", "OOF": "RET", "IFU": "WARN"}


def entity_support():
    votes = defaultdict(Counter)
    with (S.PAPER / "reproducibility" / "multiflight_geolocation_errors.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("blind_track_id") and r.get("pole_id"):
                votes[(r["flight_id"], r["blind_track_id"])][r["pole_id"]] += 1
    out = {}
    for k, c in votes.items():
        (pid, n), = c.most_common(1)
        out[k] = (pid, n, sum(c.values()))
    return out


def main():
    plt = S.setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ref = U.load_ref()
    data = {}
    for s_ in SCEN:
        for fid in ("M_20_1RR", "M_1_LiDAR+RGB"):
            ue, _ = U.load_ue(s_, fid)
            if ue:
                data[(s_, fid)] = (ref[(s_, fid)], ue)
    rows = [("M_20_1RR", e) for e in sorted({r["entity"] for r in data[(SCEN[0], "M_20_1RR")][0]})]
    e = U._pick_switch_entity(data[(SCEN[0], "M_1_LiDAR+RGB")][1])
    if e:
        rows.append(("M_1_LiDAR+RGB", e))
    sup = entity_support()
    labels = []
    for fid, e in rows:
        tid = e.split(":")[-1]
        pid, n, tot = sup.get((fid, tid), ("?", 0, 0))
        print(f"{fid} {e} -> support {pid} ({n}/{tot} detections)")
        labels.append(f"{fid}, support {S.support_label(pid)}")
    fig, axes = plt.subplots(len(rows), 2, figsize=(S.FULL, 2.05 * len(rows) + 0.5), sharey=True, squeeze=False)
    letters = iter("abcdefgh")
    for ri, (fid, e) in enumerate(rows):
        lo = min(float(r["t"]) for s_ in SCEN for r in data[(s_, fid)][0] if r["entity"] == e)
        hi = max(float(r["t"]) for s_ in SCEN for r in data[(s_, fid)][0] if r["entity"] == e)
        for ci, s_ in enumerate(SCEN):
            ax = axes[ri][ci]
            refr, ue = data[(s_, fid)]
            rr = [r for r in refr if r["entity"] == e]
            uu = [r for r in ue if r["entity_id"] == e and lo - 1 <= r["t_rel"] <= hi + 1]
            tr = np.array([float(r["t"]) for r in rr]); tu = np.array([r["t_rel"] for r in uu])
            ax.plot(tu, [float(r["belief_eq5_shipped"]) for r in uu], color=S.OI["orange"], lw=1.0, ls="--", zorder=5)
            ax.plot(tu, [float(r["belief_piecewise"]) for r in uu], color=S.INK, lw=1.5, zorder=3)
            ax.plot(tr, [float(r["belief_piecewise"]) for r in rr], ls="none", marker="o", ms=2.6, color=S.OI["purple"], alpha=0.55, mew=0, zorder=2)
            for y, seq, tt in ((-0.10, [r["state_ground"] for r in rr], tr), (-0.23, [r["state"] for r in uu], tu)):
                for i in range(len(seq) - 1):
                    ax.fill_between([tt[i], tt[i + 1]], y - 0.05, y + 0.05, color=S.STATE_COL[STATE_KEY[seq[i]]], lw=0)
            x0 = lo - 0.08 * (hi - lo) - 1
            ax.text(lo - 0.01 * (hi - lo), -0.10, "ref.", ha="right", va="center", fontsize=6.8, color=S.INK2)
            ax.text(lo - 0.01 * (hi - lo), -0.23, "UE", ha="right", va="center", fontsize=6.8, color=S.INK2)
            ax.set_ylim(-0.31, 1.08); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xlim(x0, hi + 1)
            ax.grid(axis="x", visible=False)
            ax.set_title((f"{SCEN_NAME[s_]}\n" if ri == 0 else "") + labels[ri], fontsize=8, loc="left", pad=3)
            if ci == 0:
                ax.set_ylabel("Belief $b_i$")
            if ri == len(rows) - 1:
                ax.set_xlabel("Replay time (s)")
            S.panel_letter(ax, next(letters))
            ax.texts[-1].set_ha("right"); ax.texts[-1].set_va("bottom"); ax.texts[-1].set_position((-0.01, 1.01))
    h = [Line2D([], [], color=S.INK, lw=1.5, label="Plugin: cumulative hazard, Eq. (2)"),
         Line2D([], [], ls="none", marker="o", ms=3.5, color=S.OI["purple"], alpha=0.6, mew=0, label="Reference model, 5 Hz grid"),
         Line2D([], [], color=S.OI["orange"], lw=1.0, ls="--", label="Plugin: closed form (current rate)")]
    h += [Patch(color=S.STATE_COL[k], label=S.STATE_NAME[k]) for k in ("LIVE", "RET", "WARN")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.005), fontsize=7.6, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=1.0)
    S.save(fig, "fig_ue_verification")


if __name__ == "__main__":
    main()
