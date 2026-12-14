# -*- coding: utf-8 -*-
"""S53 - F-06/F-09: compare the epistemic-state traces logged by the rebuilt UE plugin (s52 runs, CSV
written by UPorceTelemetryComponent::WriteEpistemicCsv) with the Python reference ground service
(s5_ground_frustum_service.py -> local_data/evidence_20261028/ground_service_timelines.csv).

Two checks:
 (A) grid agreement (the requested one): every reference 5 Hz tick (t, entity) is matched with the UE
     row of the same entity nearest in replay time (the last UE row at or before t, at most 250 ms old).
     State agreement, 3x3 confusion matrix, disagreement causes, age offset, belief error.
     Causes: 'datagram not yet polled' = the reference already holds a newer datagram than the plugin
     (5 Hz HTTP poll phase); 'staleness boundary' = same datagram, LIVE in one trace and stale in the
     other (age offset from transit + frame quantisation at tau_s); 'FoV (pose sample)' = same datagram,
     both stale but OOF vs IFU (the plugin tested the frustum with another 20 Hz pose sample).
 (B) implementation fidelity: for every UE row, Eq. (3) and the state rule are recomputed in Python
     (GeoProjector.frustum_visibility_3d) from the pose and entity position the plugin itself logged,
     and the piecewise hazard integral is rebuilt from the logged (age, state) sequence.
UE replay time: t_rel = unix_s - wall_unix_at_t0 + t_rel_start (anchor_<scenario>_<flight>.json, s50).
Outputs: tables/t_ue3_state_agreement.csv, tables/t_ue3_confusion.csv, figures/fig_ue3_replay_timeline.{pdf,png}
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import EVID, HEAVY, GeoProjector  # noqa: E402

U = HEAVY / "U"
CAL = json.loads((HERE / "ground_calibration.json").read_text(encoding="utf-8"))
LAM = {"LIVE": 0.08, "OOF": 0.017, "IFU": 0.37}
TAU = CAL["tau_s"]
STATES = ["LIVE", "OOF", "IFU"]
MATCH_TOL = 0.25        # UE row shown at t must be at most this old (UE logs once per component tick)
SAME_OBS_TOL = 0.15     # both traces refer to the same datagram if their last-seen times differ by less


def load_ref():
    ref = defaultdict(list)
    with (HEAVY / "ground_service_timelines.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[(r["scenario"], r["flight_id"])].append(r)
    return ref


def load_ue(scen, fid):
    p = U / f"ue_{scen}_{fid}.csv"; a = U / f"anchor_{scen}_{fid}.json"
    if not p.exists() or not a.exists():
        return None, None
    anc = json.loads(a.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    for r in rows:
        r["t_rel"] = float(r["unix_s"]) - anc["wall_unix_at_t0"] + anc["t_rel_start"]
    return rows, anc


def fidelity(rows, fid):
    c = CAL["flights"][fid]
    n = fov_ok = st_ok = stale_rule_ok = 0
    by_e = defaultdict(list)
    for r in rows:
        by_e[r["entity_id"]].append(r)
        if r["pose_valid"] != "1":
            fov_py = False
        else:
            fov_py, _ = GeoProjector.frustum_visibility_3d(
                float(r["pose_lat"]), float(r["pose_lon"]), float(r["pose_alt_msl"]) - c["terrain_msl"], float(r["pose_yaw"]),
                float(r["pose_pitch"]), float(r["pose_roll"]), float(r["ent_lat"]), float(r["ent_lon"]),
                0.5 * CAL["archetype_height_m"][r["archetype"]], mount_yaw_deg=c["mount_yaw_deg"],
                mount_pitch_deg=c["mount_pitch_deg"], mount_roll_deg=c["mount_roll_deg"], **CAL["frustum"])
        st_py = "LIVE" if r["stale"] == "0" else ("IFU" if fov_py else "OOF")
        n += 1; fov_ok += int(int(r["fov_ground"]) == int(fov_py)); st_ok += int(st_py == r["state"])
        stale_rule_ok += int((r["stale"] == "1") == (float(r["age_s"]) > TAU))
    # rebuild the piecewise integral from the logged (age, state) sequence
    berr = []
    for e, rs in by_e.items():
        integ = None; a_prev = None
        for r in rs:
            a = float(r["age_s"]); lp = LAM["OOF"] if r["state"] == "OOF" else LAM["IFU"]
            if integ is None or a < a_prev - 1e-9:
                integ = LAM["LIVE"] * min(a, TAU) + lp * max(0.0, a - TAU)
            elif a > a_prev:
                integ += LAM["LIVE"] * max(0.0, min(a, TAU) - min(a_prev, TAU)) + lp * max(0.0, max(0.0, a - TAU) - max(0.0, a_prev - TAU))
            a_prev = a
            berr.append(abs(math.exp(-integ) - float(r["belief_piecewise"])))
    return {"impl_rows": n, "impl_fov_agree_pct": round(100 * fov_ok / n, 4), "impl_state_agree_pct": round(100 * st_ok / n, 4),
            "impl_stale_rule_agree_pct": round(100 * stale_rule_ok / n, 4), "impl_belief_rebuild_max_abs_err": float(max(berr))}


def polling(scen, fid, ue):
    """HTTP polling as seen by the server (served responses) and by the plugin (age of the pose it used)."""
    out = {}
    p = U / f"serve_{scen}_{fid}.jsonl"
    if p.exists():
        w = np.array([json.loads(l)["wall"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
        if len(w) > 1:
            d = np.diff(w)
            out.update(server_polls_served=len(w), server_poll_interval_median_s=round(float(np.median(d)), 3),
                       server_poll_interval_p95_s=round(float(np.percentile(d, 95)), 3), server_poll_interval_max_s=round(float(d.max()), 3))
    pa = np.array([float(r["unix_s"]) - float(r["pose_t_s"]) for r in ue if r["pose_valid"] == "1"])
    if len(pa):
        out.update(ue_pose_age_median_s=round(float(np.median(pa)), 3), ue_pose_age_p95_s=round(float(np.percentile(pa, 95)), 3),
                   ue_pose_age_max_s=round(float(pa.max()), 3))
    return out


def jumps(rows):
    """F-09 inside UE: largest belief jump between consecutive rows of the same observation whose state
    changes between OOF and IFU, for the shipped closed form and for the piecewise integral."""
    by_e = defaultdict(list)
    for r in rows:
        by_e[r["entity_id"]].append(r)
    j5 = jp = 0.0; n = 0
    for rs in by_e.values():
        for a, b in zip(rs, rs[1:]):
            if {a["state"], b["state"]} == {"OOF", "IFU"} and float(b["age_s"]) >= float(a["age_s"]):
                n += 1
                j5 = max(j5, abs(float(b["belief_eq5_shipped"]) - float(a["belief_eq5_shipped"])))
                jp = max(jp, abs(float(b["belief_piecewise"]) - float(a["belief_piecewise"])))
    return {"ue_n_oof_ifu_switches": n, "ue_eq5_shipped_max_jump_at_switch": round(j5, 4),
            "ue_piecewise_max_jump_at_switch": round(jp, 4)}


def grid(ref_rows, ue_rows):
    """Each reference tick t is matched with the state UE was showing at t: the last UE row at or before t
    (UE logs once per component tick), if it is at most MATCH_TOL old."""
    ue_by = defaultdict(list)
    for r in ue_rows:
        ue_by[r["entity_id"]].append(r)
    ue_t = {e: np.array([r["t_rel"] for r in rs]) for e, rs in ue_by.items()}
    conf = Counter(); conf_legacy = Counter(); causes = Counter(); age_off = []; berr = []; berr_same = []; berr_eq5 = []
    miss = [0, 0]; same_obs = 0
    for r in ref_rows:
        e = r["entity"]; t = float(r["t"])
        if e not in ue_t:
            miss[0] += 1; continue
        j = int(np.searchsorted(ue_t[e], t, side="right")) - 1
        if j < 0:
            miss[0] += 1; continue   # the plugin had not yet polled the entity's first datagram
        if t - ue_t[e][j] > MATCH_TOL:
            miss[1] += 1; continue   # no UE row in the last 250 ms (frame gap)
        u = ue_by[e][j]
        g = r["state_ground"]; s_ = u["state"]
        conf[(g, s_)] += 1; conf_legacy[(r["state_plugin"], s_)] += 1
        seen_ref = t - float(r["age"]); seen_ue = u["t_rel"] - float(u["age_s"])
        same = abs(seen_ref - seen_ue) <= SAME_OBS_TOL
        same_obs += int(same)
        if g != s_:
            if not same:
                causes["datagram_not_yet_polled"] += 1
            elif (g == "LIVE") != (s_ == "LIVE"):
                causes["staleness_boundary"] += 1
            else:
                causes["fov_pose_sample"] += 1
        if same:
            age_off.append(float(u["age_s"]) + (t - u["t_rel"]) - float(r["age"]))
        d = abs(float(u["belief_piecewise"]) - float(r["belief_piecewise"]))
        berr.append(d)
        if same:
            berr_same.append(d)
        berr_eq5.append(abs(float(u["belief_eq5_shipped"]) - float(r["belief_eq5"])))
    return (conf, conf_legacy, causes, np.array(age_off), np.array(berr), np.array(berr_same), np.array(berr_eq5),
            miss, same_obs)


def main():
    ref = load_ref()
    out = []; conf_rows = []; figdata = {}
    for scen, fid in sorted(ref):
        ue, anc = load_ue(scen, fid)
        if not ue:
            continue
        conf, conf_l, causes, age_off, berr, berr_same, berr5, miss, same_obs = grid(ref[(scen, fid)], ue)
        n = sum(conf.values()); agree = sum(v for (g, s), v in conf.items() if g == s)
        agree_l = sum(v for (g, s), v in conf_l.items() if g == s)
        last_t = max(r["t_rel"] for r in ue)
        row = {"scenario": scen, "flight_id": fid, "n_ref_ticks": len(ref[(scen, fid)]), "n_matched": n,
               "n_unmatched_not_yet_received": miss[0], "n_unmatched_frame_gap": miss[1],
               "state_agree_pct": round(100 * agree / n, 2),
               "legacy_plugin_rule_vs_ue_agree_pct": round(100 * agree_l / n, 2),
               "n_same_observation": same_obs,
               "n_disagree_datagram_not_yet_polled": causes["datagram_not_yet_polled"],
               "n_disagree_staleness_boundary": causes["staleness_boundary"], "n_disagree_fov_pose_sample": causes["fov_pose_sample"],
               "ref_LIVE_OOF_IFU_pct": "/".join(f"{100 * sum(v for (g, s), v in conf.items() if g == k) / n:.1f}" for k in STATES),
               "ue_LIVE_OOF_IFU_pct": "/".join(f"{100 * sum(v for (g, s), v in conf.items() if s == k) / n:.1f}" for k in STATES),
               "age_offset_ue_minus_ref_median_s": round(float(np.median(age_off)), 4),
               "age_offset_p95_s": round(float(np.percentile(age_off, 95)), 4),
               "belief_piecewise_max_abs_err_same_obs": round(float(berr_same.max()), 4),
               "belief_piecewise_p95_abs_err_same_obs": round(float(np.percentile(berr_same, 95)), 4),
               "belief_piecewise_max_abs_err_all": round(float(berr.max()), 4),
               "belief_piecewise_median_abs_err_all": round(float(np.median(berr)), 5),
               "belief_eq5_shipped_max_abs_err": round(float(berr5.max()), 4),
               "ue_rows": len(ue), "ue_last_row_t_rel_s": round(last_t, 2), "flight_end_t_rel_s": round(anc["t_rel_end"], 2),
               "n_pose_lost": anc["n_pose_lost"], "n_datagrams_lost": anc["n_datagrams_lost"], "n_datagrams": anc["n_datagrams"]}
        row.update(fidelity(ue, fid))
        row.update(jumps(ue))
        row.update(polling(scen, fid, ue))
        out.append(row)
        for g in STATES:
            conf_rows.append({"scenario": scen, "flight_id": fid, "reference_state": g, **{f"ue_{s}": conf[(g, s)] for s in STATES}})
        figdata[(scen, fid)] = (ref[(scen, fid)], ue)
        print(row)
    tdir = EVID / "tables"
    with (tdir / "t_ue3_state_agreement.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    with (tdir / "t_ue3_confusion.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(conf_rows[0])); w.writeheader(); w.writerows(conf_rows)
    figure(figdata)


def _pick_switch_entity(ue):
    """Entity of a UE trace with the largest Eq. (5)-as-shipped jump at an OOF<->IFU switch."""
    best = (0.0, None)
    by_e = defaultdict(list)
    for r in ue:
        by_e[r["entity_id"]].append(r)
    for e, rs in by_e.items():
        for a, b in zip(rs, rs[1:]):
            if {a["state"], b["state"]} == {"OOF", "IFU"}:
                d = abs(float(b["belief_eq5_shipped"]) - float(a["belief_eq5_shipped"]))
                if d > best[0]:
                    best = (d, e)
    return best[1]


def figure(figdata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    col = {"LIVE": "#1baf7a", "OOF": "#2a78d6", "IFU": "#eb6834"}
    scen = ["authors_wire_lossless", "authors_wire_GE_p15_TB1.03s_seed4242"]
    rows = []  # (flight, entity)
    if all((s_, "M_20_1RR") in figdata for s_ in scen):
        rows += [("M_20_1RR", e) for e in sorted({r["entity"] for r in figdata[(scen[0], "M_20_1RR")][0]})]
    if all((s_, "M_1_LiDAR+RGB") in figdata for s_ in scen):
        e = _pick_switch_entity(figdata[(scen[0], "M_1_LiDAR+RGB")][1])
        if e:
            rows.append(("M_1_LiDAR+RGB", e))
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 2, figsize=(7.2, 2.25 * len(rows)), sharey=True, squeeze=False)
    for ri, (fid, e) in enumerate(rows):
        lo = min(float(r["t"]) for s_ in scen for r in figdata[(s_, fid)][0] if r["entity"] == e)
        hi = max(float(r["t"]) for s_ in scen for r in figdata[(s_, fid)][0] if r["entity"] == e)
        for ci, s_ in enumerate(scen):
            ax = axes[ri][ci]
            refr, ue = figdata[(s_, fid)]
            rr = [r for r in refr if r["entity"] == e]; uu = [r for r in ue if r["entity_id"] == e and lo - 1 <= r["t_rel"] <= hi + 1]
            tr = np.array([float(r["t"]) for r in rr]); tu = np.array([r["t_rel"] for r in uu])
            ax.plot(tu, [float(r["belief_piecewise"]) for r in uu], color="#0b0b0b", lw=1.6, label="UE plugin, piecewise hazard (bPiecewiseBelief)")
            ax.plot(tr, [float(r["belief_piecewise"]) for r in rr], ls="none", marker="o", ms=2.0, color="#6250d6", label="Python reference, piecewise (5 Hz grid)")
            ax.plot(tu, [float(r["belief_eq5_shipped"]) for r in uu], color="#eda100", lw=1.0, ls="--", label="UE, Eq. (5) closed form as shipped", zorder=5)
            for y, seq, tt in ((-0.10, [r["state_ground"] for r in rr], tr), (-0.22, [r["state"] for r in uu], tu)):
                for i in range(len(seq) - 1):
                    ax.fill_between([tt[i], tt[i + 1]], y - 0.045, y + 0.045, color=col[seq[i]], lw=0)
            ax.text(lo - 0.6, -0.10, "ref", ha="right", va="center", fontsize=6.5, color="#52514e")
            ax.text(lo - 0.6, -0.22, "UE", ha="right", va="center", fontsize=6.5, color="#52514e")
            ax.set_ylim(-0.3, 1.05); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_xlim(lo - 0.08 * (hi - lo) - 1, hi + 1)
            ax.grid(axis="y", color="#e4e3df", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{fid} {e.split(':')[-1]} - {'lossless' if 'lossless' in s_ else 'GE p=0.15, T_B=1.03 s'}", fontsize=8)
            if ci == 0:
                ax.set_ylabel("belief b", fontsize=8)
            ax.set_xlabel("replay time t (s)", fontsize=7)
            ax.tick_params(labelsize=7)
    h, l = axes[0][0].get_legend_handles_labels()
    h += [Patch(color=col[s_]) for s_ in STATES]; l += ["LIVE", "OUT_OF_FOV_RETAINED", "IN_FRUSTUM_UNCONFIRMED"]
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(EVID / "figures" / f"fig_ue3_replay_timeline.{ext}", dpi=200)


if __name__ == "__main__":
    main()
