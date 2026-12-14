# -*- coding: utf-8 -*-
"""S136 (agent V4) - Validation checks of the matched common task. Output: tables/t_v4_matched_checks.json.

  1 rollout copy   : s133 frozen_pct / stale_new_pct equal s95b (lossless, Ccal, C1) and s113 (Ctrace_shift, Ccell) for
                     every rollout of the secondary clips (same channel seeds).
  2 V3 bridge      : agent V3's video scoring re-run inside s134 (det 'V3', 10 Hz, delta = 4, R3/R8, W0 = 'plain', W1 =
                     'mem1s') reproduces s95c.video_hits() hit counts rollout by rollout (s95c imported, read only).
  3 T4 bridge      : stream twin_T4 (B, W1, delta = 4) reproduces s95c.twin_blind_from_tracks() rollout by rollout.
  4 twin primaries : s131.primary + s131.assoc(tau = 3) on every S1 tick reproduce T3/dense_G_detections.csv (primary rows:
                     detector, lat, lon, reprojection identity).
  5 frustum        : s131.frustum(delta = 4) equals V3/gt/<clip>/frustum.npz for the secondary clips.
  6 detector       : s132 checks (matched detector on the 4K twin ticks vs S1; V3 boxes vs s21 clean boxes; ffmpeg/OpenCV
                     frame alignment).
  7 lossless       : every lossless video rollout has frozen = stale = 0.
  8 CRN            : per condition, correlation across rollouts between the twin's datagram loss inside the window and the
                     video's packet loss (same realisation).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s131_v4_lib as L  # noqa: E402
from common import FLIGHTS_CFG, FLIGHT_ORDER, HEAVY, load_traj  # noqa: E402

COND_OF = {(0.0, 0.0): "lossless", (0.0579, 2.3919): "Ccal", (0.15, 1.0286): "C1"}


def mc_rows(c, cfg, kbps=500):
    R = {}
    f = c["out_dir"] / f"mc_{cfg}_{kbps}.jsonl"
    for l in (f.read_text(encoding="utf-8").splitlines() if f.exists() else []):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        R.setdefault((r["cond"], r["mc"]), r)
    return R


def check1():
    n, bad = 0, []
    for c in L.clips("secondary"):
        for cfg in ("h264", "h265"):
            R = mc_rows(c, cfg)
            srcs = [(HEAVY / "V3" / "gt" / c["clip"] / f"gt_{cfg}_500.jsonl", None)] + \
                   [(HEAVY / "R" / "gt" / c["clip"] / f"gt_{cfg}_500_{cd}.jsonl", cd) for cd in ("Ctrace_shift", "Ccell")]
            for f, cd in srcs:
                if not f.exists():
                    continue
                for l in f.read_text(encoding="utf-8").splitlines():
                    try:
                        o = json.loads(l)
                    except json.JSONDecodeError:
                        continue
                    cond = cd or COND_OF.get((round(o["p"], 4), round(o["tb"], 4)))
                    r = R.get((cond, o["mc"]))
                    if r is None:
                        continue
                    n += 1
                    for m in ("frozen_pct", "stale_new_pct"):
                        if abs(r[m] - o[m]) > 1e-9:
                            bad.append([c["clip"], cfg, cond, o["mc"], m, o[m], r[m]])
    return {"rollouts_compared": n, "mismatches": len(bad), "examples": bad[:10]}


def load_scores():
    return pd.concat([pd.read_pickle(f) for f in sorted((L.V4 / "score").glob("score_*.pkl"))], ignore_index=True)


def check2(S):
    import s95c_videoW_gt_task as s95c
    Dv = s95c.video_hits()
    Dv = Dv[Dv.stream.isin(["h264", "h265", "h264_mem1s", "h265_mem1s", "ref720"])]
    mine = S[(S.kind == "secondary") & (S.det == "V3") & (S.variant == "delta4") & S.stream.isin(["h264_500", "h265_500", "ref720"])]
    key = {}
    for r in mine.itertuples():
        cfg = "ref720" if r.stream == "ref720" else r.stream.split("_")[0]
        st = cfg + ("_mem1s" if r.mem == "W1" and cfg != "ref720" else "")
        if cfg == "ref720" and r.mem == "W1":
            continue
        key[(r.clip, st, r.cond, int(r.mc), 3.0 if r.ident == "R3" else 8.0)] = (int(r.tp), int(r.pairs))
    n, bad, miss = 0, [], 0
    for r in Dv.itertuples():
        cond = COND_OF.get((round(r.p, 4), round(r.tb, 4)))
        k = (r.clip, r.stream, cond, int(r.mc), float(r.tau))
        if k not in key:
            miss += 1; continue
        n += 1
        if key[k] != (int(r.hits), int(r.pairs)):
            bad.append([*map(str, k), int(r.hits), *key[k]])
    return {"rollouts_compared": n, "mismatches": len(bad), "not_found": miss, "examples": bad[:10]}


def check3(S):
    import s95c_videoW_gt_task as s95c
    Db, msg = s95c.twin_blind_from_tracks()
    mine = S[(S.kind == "secondary") & (S.stream == "twin_T4") & (S.variant == "delta4")]
    key = {(r.clip, r.cond, int(r.mc)): int(r.tp) for r in mine.itertuples()}
    n, bad = 0, []
    for r in Db.itertuples():
        cond = COND_OF.get((round(r.p, 4), round(r.tb, 4)))
        k = (r.clip, cond, int(r.mc))
        if k in key:
            n += 1
            if key[k] != int(r.hits):
                bad.append([*map(str, k), int(r.hits), key[k]])
    return {"rollouts_compared": n, "mismatches": len(bad), "examples": bad[:10], "s95c_msg": msg}


def check4():
    det = pd.read_csv(HEAVY / "T3" / "dense_G_detections.csv")
    prim = det[det.is_primary]
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))
    n, bad_pos, bad_id, bad_det, missing, extra = 0, 0, 0, 0, 0, 0
    dmax = 0.0
    for fid in FLIGHT_ORDER:
        P = {int(r.frame): r for r in prim[prim.flight_id == fid].itertuples()}
        nrows = len(load_traj(fid)); dtg = L.gcal()[1][fid]
        for f, rec in dense[fid].items():
            f = int(f)
            if f + dtg > nrows - 1:
                continue
            p = L.primary(fid, f, rec["candidates"], rec["H"], rec["W"])
            if p is None:
                if f in P:
                    missing += 1
                continue
            if f not in P:
                extra += 1; continue
            n += 1
            r = P[f]
            from common import dist_2d_m
            d = dist_2d_m(p["lat"], p["lon"], r.lat, r.lon)[0]; dmax = max(dmax, d)
            bad_pos += d > 0.05
            bad_det += p["det"] != r.detector
            sid = L.assoc(fid, f, p["xyxy"], rec["H"], rec["W"], 3.0)
            bad_id += sid != (r.id_reproj_tau3 if isinstance(r.id_reproj_tau3, str) else "")
    return {"primaries_compared": n, "position_diff_gt_5cm": int(bad_pos), "max_pos_diff_m": round(dmax, 4), "detector_mismatch": int(bad_det),
            "identity_tau3_mismatch": int(bad_id), "in_T3_not_mine": missing, "mine_not_in_T3": extra, "T3_primary_rows": int(len(prim))}


def check5():
    out = {}
    for c in L.clips("secondary"):
        z = np.load(HEAVY / "V3" / "gt" / c["clip"] / "frustum.npz")
        V, pids = L.frustum(c, 4.0)
        out[c["clip"]] = {"equal": bool(np.array_equal(V, z["V_q"])), "pids_equal": [str(x) for x in z["pids"]] == list(pids),
                          "pairs_delta4": int(V.sum()), "pairs_delta0": int(L.frustum(c, 0.0)[0].sum())}
    return out


def check6():
    out = {}
    for c in L.clips():
        p = c["out_dir"] / "prep_meta.json"
        if p.exists():
            m = json.loads(p.read_text())
            al = m["src4k_check"].get("align_psnr_by_offset", {})
            best = {k: max(v, key=lambda x: x[1])[0] for k, v in al.items()}
            out[c["clip"]] = {"ticks_checked": m["src4k_check"]["n_ticks"], "detector_set_mismatch": m["src4k_check"]["detector_set_mismatch"],
                              "max_abs_diff": m["src4k_check"]["max_abs_diff_conf_or_px"], "ffmpeg_minus_src_f_best_offset_frames": best,
                              **{k: v for k, v in m.items() if k.startswith("v3_vs_s21") or k == "src_f_equals_s20"}}
    return out


def check7_8():
    bad, crn = 0, {}
    for c in L.clips():
        tf = L.t_frame(c)
        for cfg, kbps, conds in L.streams(c):
            R = mc_rows(c, cfg, kbps)
            for (cond, mc), r in R.items():
                if cond == "lossless" and (r["frozen_pct"] != 0 or r["stale_new_pct"] != 0):
                    bad += 1
            if kbps != 500 or cfg != "h264":
                continue
            fid = c["flight"]; tr = np.array([x["t_rel_s"] for x in load_traj(fid)])
            dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[fid]
            dfa = FLIGHTS_CFG[fid]["df_sync"]
            tt = np.array(sorted(tr[int(f) + dfa] for f in dense if 0 <= int(f) + dfa < len(tr)))
            tt = tt[(tt >= tf[0]) & (tt <= tf[-1])]
            for cond in conds:
                if cond == "lossless":
                    continue
                for mc in range(L.n_rep(cond)):
                    r = R.get((cond, mc))
                    if r is None:
                        continue
                    crn.setdefault(cond, []).append((float(L.channel(cond, c, mc).lost(tt).mean()), r["pkt_loss"]))
    out = {"lossless_rollouts_with_freeze_or_stale": bad}
    for cond, v in crn.items():
        a = np.array(v)
        out[f"crn_corr_twin_vs_video_loss_{cond}"] = round(float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), 4) if a[:, 0].std() > 0 else None
        out[f"crn_n_{cond}"] = len(a)
        out[f"mean_loss_twin_datagram_{cond}"] = round(float(a[:, 0].mean()), 4); out[f"mean_loss_video_packet_{cond}"] = round(float(a[:, 1].mean()), 4)
    return out


def main():
    S = load_scores()
    out = {"1_rollout_copy_vs_s95b_s113": check1(), "2_v3_bridge_vs_s95c": check2(S), "3_t4_bridge_vs_s95c": check3(S),
           "4_twin_primaries_vs_T3": check4(), "5_frustum_vs_s95b": check5(), "6_detector": check6(), "7_8": check7_8()}
    (L.TABLES / "t_v4_matched_checks.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
