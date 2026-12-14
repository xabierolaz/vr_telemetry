# -*- coding: utf-8 -*-
"""S154 (agent V5a) - (1) proposed figure of the per-clip differences of the matched task; (2) identity radius on the
POLICY twin (REVD-07: re-scoring with the s83/s140 machinery, nothing modified); (3) recounts asked by REVB-08 / REVD-11 /
REVB-19 (ticks 2989 vs 3004/3006, N_MAX, git stamp of s130).

(1) figures/paper/fig_v5a_clip_differences.pdf/.png (matplotlib, s100 style; no generative tool). Proposal only, not
    referenced by the manuscript. Data: tables/t_v5a_inference.csv (s153).
(2) For R in {25, 35, 50, 75} m: s83.build_tracks re-run on a COPY of the T4 timelines (T4/tracks_dt0.pkl, read only) with
    s83.GATE = R in this process (consolidation radius = Hungarian assignment radius = duplicate radius = R), the P_D fits
    of s140.setup redone on the new tracks, then s140.run_condition (s83.sim_blind + s83.score + s140.unsupported) on C0
    and Ccal (50 CRN rollouts, the s30 channel seeds). R = 35 must reproduce T5/s140_sim.pkl (checked).
    Output: tables/t_v5a_policy_radius.csv, t_v5a_policy_radius_tracks.csv.
(3) tables/t_v5a_recounts.json.
Usage (from evidence_20261028/scripts): PY s154_v5a_fig_policy_misc.py [--skip_policy]
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHT_ORDER, FLIGHTS_CFG, HEAVY, load_traj  # noqa: E402

T = EVID / "tables"
PAPER = EVID.parent


# ------------------------------------------------------------------------------------------------ (1) figure
def figure():
    import s100_paper_style as ST
    plt = ST.setup()
    I = pd.read_csv(T / "t_v5a_inference.csv")
    meta = json.loads((T / "t_v5a_meta.json").read_text(encoding="utf-8"))
    pairs = meta["pairs_per_clip"]
    clips = list(pairs)
    clip_fl = {c: ("M_20_1RR" if "m20_1rr" in c else "M_20_1R" if "m20_1r" in c else "M_1_LiDAR+RGB") for c in clips}
    lab = {c: f"{c[:3]}\n{int(c.split('_')[-1])} s" for c in clips}
    fig, axes = plt.subplots(2, 1, figsize=(ST.FULL, 5.0), sharex=True)
    settings = [("B", "W1", "Blind tracks, 1 s memory"), ("R3", "W0", r"3$^\circ$ gate, latest observation")]
    for ax, (ident, mem, title), letter in zip(axes, settings, "ab"):
        x = np.arange(len(clips))
        for off, vs, col, mk in ((-0.17, "H.264 500", ST.OI["sky"], "o"), (0.17, "H.265 500", ST.OI["blue"], "s")):
            fam = "central" if (ident, mem) == ("B", "W1") else "settings"
            r = I[(I.family == fam) & (I.metric == "recall") & (I.ident == ident) & (I.mem == mem) & (I.comparison == f"gemelo − {vs}")].iloc[0]
            pc = json.loads(r.per_clip)
            y = np.array([np.nan if pc[c] is None else pc[c] for c in clips])
            s = np.array([pairs[c] for c in clips], float)
            ax.scatter(x + off, y, s=8 + 60 * s / s.max(), color=col, marker=mk, edgecolor="white", linewidth=0.4, zorder=3,
                       label=f"Twin − video {vs.split()[0]} (500 kbps)")
            xr = len(clips) + (0.25 if off < 0 else 0.75)
            ax.errorbar([xr], [r.point], yerr=[[r.point - r.hier_lo95], [r.hier_hi95 - r.point]], fmt=mk, color=col, ms=4.5, capsize=2.5,
                        lw=1.0, zorder=4)
        ax.axhline(0, color=ST.INK2, lw=0.7)
        ax.axhspan(-5, 5, color=ST.OI["grey"], alpha=0.18, lw=0, zorder=0)
        ax.axhspan(-10, 10, color=ST.OI["grey"], alpha=0.08, lw=0, zorder=0)
        b = 0
        for f in ("M_20_1RR", "M_20_1R", "M_1_LiDAR+RGB"):
            n = sum(1 for c in clips if clip_fl[c] == f)
            if b > 0:
                ax.axvline(b - 0.5, color=ST.GRID, lw=0.8, zorder=1)
            if letter == "b":
                ax.annotate(f, xy=(b + (n - 1) / 2, -0.30), xycoords=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5,
                            color=ST.INK, annotation_clip=False)
                ax.annotate("", xy=(b - 0.4, -0.27), xytext=(b + n - 0.6, -0.27), xycoords=ax.get_xaxis_transform(),
                            arrowprops=dict(arrowstyle="-", color=ST.INK2, lw=0.7), annotation_clip=False)
            b += n
        ax.axvline(len(clips) - 0.1, color=ST.INK2, lw=0.6, ls=":")
        ax.set_xticks(list(x) + [len(clips) + 0.5])
        ax.set_xticklabels([lab[c] for c in clips] + ["Pooled\n(95 %)"], fontsize=7)
        ax.set_xlim(-0.6, len(clips) + 1.1)
        ax.set_ylabel("Recall difference (points)")
        ax.set_title(title, fontsize=8.5, pad=3, loc="left", x=0.06)
        ST.panel_letter(ax, letter)
    axes[0].legend(loc="lower left", fontsize=6.8, handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout(h_pad=0.8)
    fig.subplots_adjust(bottom=0.13)
    ST.save(fig, "fig_v5a_clip_differences")


# ------------------------------------------------------------------------------------------------ (2) policy twin radius
def policy_radius():
    import s83_twinB_core as B
    import s30_twin2_core as C
    import s140_t5_core as T5
    with (B.T4 / "tracks_dt0.pkl").open("rb") as f:
        TL0, _ = pickle.load(f)
    det = pd.read_csv(B.T4 / "feed_dt0" / "dense_G_detections.csv")
    ref = T5.load_sim()
    cal = B.calibration(lambda *a: None)
    cfg = dict(C.BASE_CFG)
    rows, trows, chk = [], [], {}
    for R in (35.0, 25.0, 50.0, 75.0):
        B.GATE = R
        TL = copy.deepcopy(TL0)
        for tl in TL:
            tl["_visV"] = {}
        B.build_tracks(TL, det, log=lambda *a: None)
        TLs = B.support_feed_TL(TL)
        pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
        m0 = T5.masks_for(TL, cal, "C0")
        sim0 = B.sim_blind(TL, m0, cfg, pdp, PDg, alphas=(0.05,))
        out = {}
        _, out["C0"], un0 = T5.run_condition(TL, None, sim0, cfg, pdp, PDg)
        _, out["Ccal"], unc = T5.run_condition(TL, T5.masks_for(TL, cal, "Ccal"), sim0, cfg, pdp, PDg)
        uns = {"C0": un0, "Ccal": unc}
        if R == 35.0:
            worst = 0.0
            for cond in ("C0", "Ccal"):
                for p in T5.POLS:
                    for k in B.ACC_KEYS:
                        worst = max(worst, float(np.max(np.abs(np.asarray(ref[cond]["acc"][p][k], float) - np.asarray(out[cond][p][k], float)))))
            chk["R35_vs_s140_sim_max_abs_diff"] = worst
        for tl in TL:
            trows.append(dict(radius_m=R, flight=tl["fid"], n_tracks=tl["n_tr"], assigned=tl["role"].count("assigned"),
                              duplicate=tl["role"].count("duplicate"), phantom=tl["role"].count("phantom"),
                              supports="|".join(pid for k, pid in enumerate(tl["pids"]) if tl["prim"][k] >= 0)))
        for cond in ("C0", "Ccal"):
            for p in T5.POLS:
                pr = B.per_rollout(out[cond][p])
                r = dict(radius_m=R, cond=cond, policy=p)
                for m in ("live_F_post", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "DEL_F", "UNDISC"):
                    r[m] = float(np.nanmean(pr[m]))
                u = uns[cond][p]["s_sh"]
                r["phantom_proxy_s_215"] = float(np.mean(u[1].sum(1))); r["duplicate_proxy_s_215"] = float(np.mean(u[0].sum(1)))
                rows.append(r)
        print("radius", R, "done", flush=True)
    B.GATE = 35.0
    pd.DataFrame(rows).round(4).to_csv(T / "t_v5a_policy_radius.csv", index=False)
    pd.DataFrame(trows).to_csv(T / "t_v5a_policy_radius_tracks.csv", index=False)
    return chk


# ------------------------------------------------------------------------------------------------ (3) recounts
def recounts():
    out = {}
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))
    import s73_twinG_feed as T3F
    _, dtG, _ = T3F.g_calibration()
    per = {}
    for fid in FLIGHT_ORDER:
        n = len(load_traj(fid))
        fr = sorted(int(f) for f in dense[fid])
        dfa = FLIGHTS_CFG[fid]["df_sync"]
        import s130_v4_select_clips as S130
        nvid = len(S130.video_pts(fid))
        per[fid] = {"S1_ticks_dense_candidates": len(fr), "trajectory_rows": n, "video_frames_pts": nvid, "video_frames_div12": nvid / 12.0,
                    "df_sync_authors": int(dfa), "dt_G_frames": int(dtG[fid]),
                    "ticks_kept_authors_clock": int(sum(1 for f in fr if 0 <= f + dfa <= n - 1)),
                    "ticks_kept_G_clock": int(sum(1 for f in fr if f + dtG[fid] <= n - 1)),
                    "ticks_dropped_G_end_of_trajectory": int(sum(1 for f in fr if f + dtG[fid] > n - 1))}
    out["per_flight"] = per
    out["total_S1_ticks"] = int(sum(v["S1_ticks_dense_candidates"] for v in per.values()))
    out["total_ticks_kept_G_clock"] = int(sum(v["ticks_kept_G_clock"] for v in per.values()))
    out["total_video_frames"] = int(sum(v["video_frames_pts"] for v in per.values()))
    out["total_video_frames_div12"] = out["total_video_frames"] / 12.0
    out["t_twin_meta_n_ticks"] = json.loads((T / "t_twin_meta.json").read_text(encoding="utf-8"))["n_ticks"]
    fs = json.loads((T / "t_twin2_meta_compare_G.json").read_text(encoding="utf-8"))["feed_stats"]
    out["t_twin2_meta_compare_G_ticks"] = {"dense (authors' sync, s30 feed)": fs["dense"]["ticks"], "dense_G (G sync, s73 feed)": fs["dense_G"]["ticks"]}
    with (HEAVY / "T4" / "tracks_dt0.pkl").open("rb") as f:
        TL, _ = pickle.load(f)
    out["T4_timeline_ticks"] = {tl["fid"]: int(len(tl["t"])) for tl in TL}
    out["T4_timeline_ticks_total"] = int(sum(len(tl["t"]) for tl in TL))
    # N_MAX and prerregistration stamp
    s130 = (EVID / "scripts" / "s130_v4_select_clips.py").read_text(encoding="utf-8")
    out["N_MAX_docstring"] = s130.split("N_MAX was fixed")[1].split("Outputs:")[0].strip()
    git = lambda *a: subprocess.run(["git", *a], cwd=str(PAPER), capture_output=True, text=True).stdout.strip()  # noqa: E731
    out["git_s130_first_commit"] = git("log", "--diff-filter=A", "--format=%H %ad %s", "--date=iso", "--", "evidence_20261028/scripts/s130_v4_select_clips.py")
    out["git_s130_all_commits"] = git("log", "--format=%H %ad", "--date=iso", "--", "evidence_20261028/scripts/s130_v4_select_clips.py").splitlines()
    out["git_t_v4_task_main_first_commit"] = git("log", "--diff-filter=A", "--format=%H %ad", "--date=iso", "--", "evidence_20261028/tables/t_v4_task_main.csv")
    out["git_remote_contains_s130_commit"] = git("branch", "-r", "--contains", out["git_s130_first_commit"].split()[0]) if out["git_s130_first_commit"] else ""
    import datetime as dt
    st = {}
    for p in ("evidence_20261028/scripts/s130_v4_select_clips.py", "evidence_20261028/tables/t_v4_clips.json", "evidence_20261028/scripts/s131_v4_lib.py",
              "local_data/evidence_20261028/V4/clips/N01_m20_1rr_000/ref.mp4", "local_data/evidence_20261028/V4/clips/N01_m20_1rr_000/prep_meta.json",
              "local_data/evidence_20261028/V3", "local_data/evidence_20261028/T4/tracks_dt0.pkl", "evidence_20261028/tables/t_videoW_gt_task.csv"):
        q = PAPER / p
        if q.exists():
            st[p] = dt.datetime.fromtimestamp(q.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    out["file_mtimes_local"] = st
    out["t_v4_clips_written"] = json.loads((T / "t_v4_clips.json").read_text(encoding="utf-8"))["written"]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip_policy", action="store_true"); ap.add_argument("--only_fig", action="store_true")
    a = ap.parse_args()
    figure()
    if a.only_fig:
        return
    res = {"recounts": recounts()}
    if not a.skip_policy:
        res["policy_radius_checks"] = policy_radius()
    (T / "t_v5a_recounts.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
