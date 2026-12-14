# -*- coding: utf-8 -*-
"""S20 - F-01 (agent V): pre-registered rule that picks the extra video clips, and shared clip helpers.

PRE-REGISTERED RULE (fixed in this docstring before any video/twin result for the new clips was computed):
  * Eligible flights: every flight whose dense real-detector twin feed (S1 detections, A4 + ROW gate,
    nearest-GT association = S2 'dense' feed) has at least one positive 5 Hz tick. (M_20_1 has none.)
  * Candidate windows: 20 s of the ORIGINAL flight video, start T0 (video PTS) on a 0.5 s grid,
    T0 + 20 s + 0.2 s <= video duration, and every frame of the window has a pose row (frame + df_sync).
    For M_20_1RR the window must not overlap the authors' clip [15, 35) s.
  * Score = number of 5 Hz twin ticks whose physical time falls inside the window and whose dense feed has
    >= 1 support (i.e. ticks on which the real detector produced a datagram for a GT support).
    Tie-break 1: number of ticks in the window with a raw YOLOE-26s-seg candidate. Tie-break 2: earliest T0.
  * One clip per eligible flight. The authors' clip (M_20_1RR, T0 = 15 s) is kept as clip A1.
Clip ids: A1 = authors' clip; A2 = M_20_1RR (second window); A3 = M_20_1R; B1 = M_1_LiDAR+RGB.

Physical time of video frame f of flight F = t_rel_s of pose row f + df_sync (the convention of S1/S2,
F-32). Output frame k of a clip (30 fps) maps to the source frame with the nearest PTS to T0 + k/30.

Outputs: tables/t_video2_clips.json, local_data/evidence_20261028/V/twin_timelines.pkl, V/pts_<fid>.npy
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHTS_CFG, HEAVY, load_traj  # noqa: E402

VDIR = HEAVY / "V"
CLIP_LEN = 20.0
FPS = 30.0
NF = 600
AUTHORS_CLIP = ("M_20_1RR", 15.0)
CLIP_IDS = {"M_20_1RR": "A2", "M_20_1R": "A3", "M_1_LiDAR+RGB": "B1", "M_20_1": "A4"}


def video_pts(fid):
    p = VDIR / f"pts_{fid}.npy"
    if p.exists():
        return np.load(p)
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", str(FLIGHTS_CFG[fid]["video"])], capture_output=True, text=True, check=True).stdout
    pts = np.sort(np.array([float(x) for x in out.split() if x.strip() and x.strip() != "N/A"]))
    VDIR.mkdir(parents=True, exist_ok=True)
    np.save(p, pts)
    return pts


def timelines():
    p = VDIR / "twin_timelines.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    from s2_twin_recalc import build_timelines
    TL, _ = build_timelines()
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))
    for tl in TL:
        cfg = FLIGHTS_CFG[tl["fid"]]
        traj = load_traj(tl["fid"])
        n = len(tl["t"])
        idxs = list(range(0, len(traj), 12))
        dbp = {v["pose_idx"]: v for v in dense.get(tl["fid"], {}).values()}
        tl["yoloe_raw"] = np.array([any("YOLOE" in c[0] for c in dbp[i]["candidates"]) if i in dbp else False for i in idxs[:n]])
        tl["t_rel_rows"] = np.array([r["t_rel_s"] for r in traj])
        tl["df_sync"] = cfg["df_sync"]
    p.write_bytes(pickle.dumps(TL))
    return TL


def clip_phys_times(fid, t0, pts=None, t_rel_rows=None):
    """Physical (pose-clock) time of each of the 600 output frames of the clip starting at video PTS t0."""
    pts = video_pts(fid) if pts is None else pts
    if t_rel_rows is None:
        t_rel_rows = np.array([r["t_rel_s"] for r in load_traj(fid)])
    tau = t0 + np.arange(NF) / FPS
    f = np.clip(np.searchsorted(pts, tau), 1, len(pts) - 1)
    f = np.where(np.abs(pts[f - 1] - tau) <= np.abs(pts[f] - tau), f - 1, f)
    rows = f + FLIGHTS_CFG[fid]["df_sync"]
    if rows.max() >= len(t_rel_rows):
        return None, f
    return t_rel_rows[rows], f


def load_clips():
    return json.loads((EVID / "tables" / "t_video2_clips.json").read_text(encoding="utf-8"))["clips"]


# T_B grid of the paper's twin (L_B = 1, 5, 15 obstacle slots of 12/58.33 s), in seconds
TB_GRID = (0.2057, 1.0286, 3.0857)
P_GRID = (0.05, 0.15, 0.30)


def seed_of(clip, p, tb, mc):
    """One seed per (clip, p, T_B, mc): the SAME realisation is used by every video configuration and rate
    (common random numbers) and by the twin (S23). Independent of codec/kbps by construction."""
    import hashlib
    return int.from_bytes(hashlib.sha256(f"V|{clip}|{p:.4f}|{tb:.4f}|{mc}".encode()).digest()[:4], "little")


def channel(clip, flight, p, tb, mc):
    """Physical-time GE realisation over the whole flight (pose clock), shared by video RTP packets and by the
    twin's pose/obstacle packets of that flight. Seeded by seed_of()."""
    from common import TimeGE
    rng = np.random.default_rng(seed_of(clip, p, tb, mc))
    if p >= 0:
        return TimeGE(0.0, _t_end(flight), p, tb, rng)
    # p < 0: replay of the measured C2-uplink outage trace of this flight (agent C, s64.TraceChannel, ~1 s
    # resolution, trajectory scope, unobservable intervals treated as loss-free = s64 default), on the pose clock.
    #   p = -1 : aligned replay (the outages that happened during this very window); rng only places sub-second losses
    #   p = -2 : circular shift of the trace by U(0, span) inside the trajectory span (different alignments)
    from s64_channel_traces import TraceChannel  # read-only import of agent C's replay class
    import pandas as pd
    slug = TRACE_SLUG[flight]
    if p == -1:
        return TraceChannel(slug, rng, clock="traj_rel", scope="trajectory")
    tr = pd.read_csv(HEAVY / "C" / f"link_trace_{slug}.csv")
    tr = tr[tr.in_trajectory]
    t0, t1 = float(tr.t_rel_traj_start_s.min()), float(tr.t_rel_traj_end_s.max())
    shift = float(rng.uniform(0.0, t1 - t0))
    return TraceChannel(slug, rng, clock="traj_rel", scope="trajectory", shift_s=shift, wrap=(t0, t1))


TRACE_SLUG = {"M_20_1RR": "m20_1rr", "M_20_1R": "m20_1r", "M_1_LiDAR+RGB": "m1_lidar_rgb", "M_20_1": "m20_1"}


_TEND = {}


def _t_end(flight):
    if flight not in _TEND:
        _TEND[flight] = float(load_traj(flight)[-1]["t_rel_s"]) + 5.0
    return _TEND[flight]


def main():
    TL = timelines()
    clips = [{"clip": "A1", "flight": "M_20_1RR", "t0_video_s": 15.0, "rule": "authors' clip (kept)"}]
    scores_all = {}
    for tl in TL:
        fid = tl["fid"]
        pos_tick = tl["feeds"]["dense"].any(1)
        if not pos_tick.any():
            scores_all[fid] = "not eligible: no positive dense tick"
            continue
        pts = video_pts(fid)
        dur = float(pts[-1])
        best = None; rows = []
        for t0 in np.arange(0.0, dur - CLIP_LEN - 0.2 + 1e-9, 0.5):
            if fid == AUTHORS_CLIP[0] and (t0 < AUTHORS_CLIP[1] + CLIP_LEN and t0 + CLIP_LEN > AUTHORS_CLIP[1]):
                continue
            tp, _ = clip_phys_times(fid, float(t0), pts, tl["t_rel_rows"])
            if tp is None:
                continue
            m = (tl["t"] >= tp[0]) & (tl["t"] < tp[-1] + 1.0 / FPS)
            sc = (int(pos_tick[m].sum()), int(tl["yoloe_raw"][m].sum()), -float(t0))
            rows.append((float(t0), sc[0], sc[1]))
            if best is None or sc > best[0]:
                best = (sc, float(t0), float(tp[0]), float(tp[-1]))
        scores_all[fid] = {"n_candidates": len(rows), "max_score": best[0][0], "tie_yoloe": best[0][1]}
        clips.append({"clip": CLIP_IDS[fid], "flight": fid, "t0_video_s": best[1], "t_phys_start_s": round(best[2], 3),
                      "t_phys_end_s": round(best[3], 3), "score_pos_dense_ticks": best[0][0], "tie_yoloe_raw_ticks": best[0][1],
                      "rule": "max dense-positive ticks in 20 s window (pre-registered, s20 docstring)"})
    # authors' clip stats with the same scorer
    tl = [x for x in TL if x["fid"] == "M_20_1RR"][0]
    tp, _ = clip_phys_times("M_20_1RR", 15.0, None, tl["t_rel_rows"])
    m = (tl["t"] >= tp[0]) & (tl["t"] < tp[-1] + 1.0 / FPS)
    clips[0].update({"t_phys_start_s": round(float(tp[0]), 3), "t_phys_end_s": round(float(tp[-1]), 3),
                     "score_pos_dense_ticks": int(tl["feeds"]["dense"].any(1)[m].sum()), "tie_yoloe_raw_ticks": int(tl["yoloe_raw"][m].sum())})
    out = {"rule": __doc__.split("PRE-REGISTERED RULE")[1].split("Clip ids")[0].strip(), "written": time.strftime("%Y-%m-%d %H:%M:%S"),
           "clips": clips, "scores": scores_all}
    (EVID / "tables" / "t_video2_clips.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(clips, indent=2)); print(scores_all)


if __name__ == "__main__":
    main()
