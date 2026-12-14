# -*- coding: utf-8 -*-
"""S13 - Reconcile 'in-frustum LIVE share with the real detector, lossless link':
Agent 5 / reviewer C = 37.6 % (237/630) vs S2 'dense' = 68.18 %.

Same timeline (S2.build_timelines: 3,006 ticks, true frustum Eq. 3 on the logged pose, GT supports,
d <= 215 m, LIVE iff age <= tau_s = 1.0 s since the last detection of that support, ticks counted only
after the support's first detection). Only one factor is changed per row:
  detection set  : authors' 619 scan-frame detections (multiflight_detections_lofo.jsonl) vs our re-run of
                   the same 619 frames vs detectors run on every 5 Hz tick
  sync           : authors' window [idx-6, idx+6) on the video-frame index WITHOUT df_sync (as
                   run_matched_degradation_benchmark.py:714-716) vs frame mapped to pose row f + df_sync
  association    : nearest GT support (authors) vs accepted only if error <= r95(d)
  denominator    : post-discovery in-frustum ticks (A5/S2) vs only ticks where the detector actually
                   processed >= 1 frame in the last tau_s (a confirmation was possible) vs all in-frustum
                   ticks of all GT supports, including supports never detected
Output: tables/t_reconcile_live_share.csv/.tex
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHTS, FLIGHTS_CFG, HEAVY, dist_2d_m, geolocate_a4, load_gt, load_traj  # noqa: E402
from s2_twin_recalc import STEP, build_timelines  # noqa: E402

TAU = 1.0


def live_share(TL, feed_of, denom="post", processed=None):
    num = den = 0
    per = {}
    for tl in TL:
        F = feed_of(tl); V = tl["V"]; D = tl["D"]; t = tl["t"]
        n, P = V.shape
        last = np.full(P, -np.inf); ever = np.zeros(P, bool); fn = fd = 0
        for si in range(n):
            last = np.where(F[si], t[si], last); ever |= F[si]
            live = (t[si] - last) <= TAU
            m = V[si] & (D[si] <= 215.0)
            if denom == "post":
                m = m & ever
            elif denom == "post_processed":
                m = m & ever & processed[tl["fid"]][si]
            fn += int((m & live).sum()); fd += int(m.sum())
        per[tl["fid"]] = (fn, fd); num += fn; den += fd
    return num, den, per


def main():
    TL, _ = build_timelines()
    gts = load_gt()
    authors = json.loads((FLIGHTS / "raw_candidate_boxes_619frames.json").read_text(encoding="utf-8"))
    recheck = json.loads((HEAVY / "authors_frames_recheck.json").read_text(encoding="utf-8"))
    sparse_rows = [json.loads(l) for l in (EVID.parent / "reproducibility" / "multiflight_detections_lofo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sparse_rows = [d for d in sparse_rows if d.get("is_primary_frame_obs", True)]

    def hits_from_frames(tl, frame_pid, sync):
        """frame_pid: list of (video_frame, pid). Window [idx-6, idx+6) on pose row (sync) or on frame index (authors)."""
        cfg = FLIGHTS_CFG[tl["fid"]]; pids = tl["pids"]; n = len(tl["t"])
        H = np.zeros((n, len(pids)), bool)
        for f, pid in frame_pid:
            key = f + (cfg["df_sync"] if sync else 0)
            si = int(round(key / STEP))  # tick whose window [idx-6, idx+6) contains key
            for s_ in (si - 1, si, si + 1):
                if 0 <= s_ < n and s_ * STEP - 6 <= key < s_ * STEP + 6:
                    H[s_, pids.index(pid)] = True
        return H

    # authors' detections, with sync applied
    sp_by_f = {}
    for d in sparse_rows:
        sp_by_f.setdefault(d["flight_id"], []).append((int(d["frame_idx"]), d["pole_id"]))
    # our re-run of the authors' 619 frames, geolocated exactly as S2 (A4 + ROW gate, synced pose, primary obs)
    rc_by_f = {}; rc_g_by_f = {}
    trajs = {f: load_traj(f) for f in FLIGHTS_CFG}
    for key, rec in recheck.items():
        fid, f = key.split(":"); f = int(f); cfg = FLIGHTS_CFG[fid]
        traj = trajs[fid]; pose = traj[max(0, min(len(traj) - 1, f + cfg["df_sync"]))]
        g = [x for x in gts if x["corridor"] == cfg["corridor"]]
        acc = []
        for c in rec["candidates"]:
            r = geolocate_a4(tuple(c), rec["H"], rec["W"], pose, cfg)
            if r["rejected"] == "":
                errs = [dist_2d_m(r["lat"], r["lon"], gg["lat"], gg["lon"])[0] for gg in g]
                j = int(np.argmin(errs)); r["pid"] = g[j]["id"]; r["err"] = errs[j]; acc.append(r)
        if acc:
            ye = [a for a in acc if a["detector"] == "YOLOE-26s-seg"]; prim = ye[0] if ye else acc[0]
            rc_by_f.setdefault(fid, []).append((f, prim["pid"]))
            if prim["err"] <= prim["r95"]:
                rc_g_by_f.setdefault(fid, []).append((f, prim["pid"]))
    # ticks at which the detector processed >= 1 frame in the last tau_s (authors' scan frames)
    processed_sparse = {}
    for tl in TL:
        fr = sorted(int(k.split(":")[1]) for k in authors if k.split(":")[0] == tl["fid"])
        n = len(tl["t"]); P = np.zeros(n, bool); fr = np.asarray(fr)
        for si in range(n):
            # authors' window convention (frame index, no sync), extended back by tau_s (~58 frames)
            P[si] = bool(((fr >= si * STEP - 58) & (fr < si * STEP + 6)).any())
        processed_sparse[tl["fid"]] = P
    processed_dense = {tl["fid"]: np.ones(len(tl["t"]), bool) for tl in TL}

    rows = []

    def add(label, factor, feed_of, denom="post", processed=None):
        num, den, per = live_share(TL, feed_of, denom, processed)
        rows.append({"variant": label, "factor_changed": factor, "live_ticks": num, "denominator_ticks": den,
                     "live_pct": round(100 * num / max(1, den), 2), "unconfirmed_pct": round(100 - 100 * num / max(1, den), 2),
                     **{f"{k}_live/den": f"{v[0]}/{v[1]}" for k, v in per.items()}})

    add("A5 r9 / S2 'sparse': authors' 619-frame detections, no sync, nearest GT", "reference (Agent 5)", lambda tl: tl["feeds"]["sparse"])
    add("authors' detections, df_sync applied", "sync", lambda tl: hits_from_frames(tl, sp_by_f.get(tl["fid"], []), True))
    add("our re-run of the same 619 frames, df_sync, nearest GT", "detection set (re-run)", lambda tl: hits_from_frames(tl, rc_by_f.get(tl["fid"], []), True))
    add("our re-run of the 619 frames, df_sync, assoc. err <= r95", "association", lambda tl: hits_from_frames(tl, rc_g_by_f.get(tl["fid"], []), True))
    add("authors' detections, denominator = ticks with a processed frame in the last 1 s", "denominator (sampling)",
        lambda tl: tl["feeds"]["sparse"], "post_processed", processed_sparse)
    add("S2 'dense': detectors on every 5 Hz tick, df_sync, nearest GT", "detection set (every tick)", lambda tl: tl["feeds"]["dense"])
    add("S2 'dense_g': every tick, assoc. err <= r95", "association", lambda tl: tl["feeds"]["dense_g"])
    add("every tick, denominator incl. never-detected GT supports", "denominator (undiscovered)", lambda tl: tl["feeds"]["dense"], "all")
    add("authors' detections, denominator incl. never-detected GT supports", "denominator (undiscovered)", lambda tl: tl["feeds"]["sparse"], "all")
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (EVID / "tables" / "t_reconcile_live_share.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    L = [r"% generated by evidence_20261028/scripts/s13_reconcile_live_share.py", r"\begin{tabular}{@{}p{0.5\linewidth}p{0.17\linewidth}rr@{}}",
         r"\toprule", r"Variant & Factor changed & LIVE / denominator & LIVE (\%) \\", r"\midrule"]
    for r in rows:
        L.append(f"{r['variant'].replace('_', ' ').replace('<=', '$\\le$')} & {r['factor_changed']} & {r['live_ticks']}/{r['denominator_ticks']} & {r['live_pct']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (EVID / "tables" / "t_reconcile_live_share.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
