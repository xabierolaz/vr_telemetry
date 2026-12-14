# -*- coding: utf-8 -*-
"""S152 (agent V5a) - Sensitivity to the 13th eligible tile excluded by s130 (REVD-11): M_1_LiDAR+RGB, T0 = 220 s,
44 pairs (support T_B1). Runs the UNMODIFIED V4 chain (s132 prepare, s133 video Monte Carlo, s134 scoring) on that tile
by registering it as an extra neutral clip at run time (monkeypatch of s131.clips in THIS process only; no V4 file is
read for writing). Everything is written to local_data/evidence_20261028/V5a/clips/N13_m1_220/ and V5a/score/.

Usage (from local_data/evidence_20261028/weights, for YOLOE.set_classes):
  PY s152_v5a_tile13.py prep                 # geometry (s130 functions) + s132 (GPU, one process)
  PY s152_v5a_tile13.py launch --workers 2   # s133 jobs of s131.streams (each job = one GPU process)
  PY s152_v5a_tile13.py job --config h264 --kbps 500 --conds ...   (internal)
  PY s152_v5a_tile13.py score                # s134.score_clip -> V5a/score/score_N13_m1_220.pkl
Seeds: s20.seed_of(clip='N13_m1_220', ...) (own CRN stream, as every V4 clip has); Ccell: the flight's realisation (s110),
shared with the other clips of M_1_LiDAR+RGB, as in V4.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import s131_v4_lib as L  # noqa: E402
from common import FLIGHTS_CFG, HEAVY, load_traj  # noqa: E402

S = Path(__file__).resolve().parent
V5A = HEAVY / "V5a"
CID = "N13_m1_220"
FID = "M_1_LiDAR+RGB"
T0 = 220.0
_ORIG_CLIPS = L.clips


def tile13():
    d = V5A / "clips" / CID
    return {"clip": CID, "flight": FID, "corridor": FLIGHTS_CFG[FID]["corridor"], "t0_video_s": T0, "kind": "neutral",
            "src_dir": d, "out_dir": d, "pairs_delta0": 44, "extra": "tile13"}


def clips_plus(kind="all"):
    out = _ORIG_CLIPS(kind)
    if kind in ("all", "neutral"):
        out.append(tile13())
    return out


def register():
    L.clips = clips_plus


def geometry_files():
    import s130_v4_select_clips as S130
    d = V5A / "clips" / CID
    d.mkdir(parents=True, exist_ok=True)
    pts = S130.video_pts(FID)
    sf = S130.src_frames(pts, T0)
    tr = np.array([x["t_rel_s"] for x in load_traj(FID)])
    np.save(d / "src_f.npy", sf)
    np.save(d / "t_frame.npy", tr[sf + FLIGHTS_CFG[FID]["df_sync"]])
    V, pids = S130.geometry(FID, sf[::3], 0.0)
    print("tile13 pairs (delta 0):", int(V.sum()), "supports:", [p for j, p in enumerate(pids) if V[:, j].any()], flush=True)
    return int(V.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "launch", "job", "score"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--config"); ap.add_argument("--kbps", type=int); ap.add_argument("--conds", nargs="+")
    a = ap.parse_args()
    register()
    if a.cmd == "prep":
        n = geometry_files()
        assert n == 44, n
        import s132_v4_prepare as P
        sys.argv = ["s132", "--clip", CID]
        P.main()
    elif a.cmd == "job":
        import s133_v4_video_mc as M
        M.run_job(CID, a.config, a.kbps, a.conds)
    elif a.cmd == "launch":
        assert a.workers <= 2, "at most 2 GPU processes (coordination with V5b)"
        logs = V5A / "logs"; logs.mkdir(parents=True, exist_ok=True)
        jobs = [(cfg, k, conds) for cfg, k, conds in L.streams(tile13())]
        jobs.sort(key=lambda j: -len(j[2]))
        running = []; t0 = time.time()
        while jobs or running:
            running = [(j, pr) for j, pr in running if pr.poll() is None]
            while jobs and len(running) < a.workers:
                cfg, k, conds = jobs.pop(0)
                cmd = [sys.executable, str(S / "s152_v5a_tile13.py"), "job", "--config", cfg, "--kbps", str(k), "--conds", *conds]
                pr = subprocess.Popen(cmd, stdout=open(logs / f"s152_{cfg}_{k}.log", "a"), stderr=subprocess.STDOUT)
                running.append(((cfg, k), pr))
                print(f"[{time.time() - t0:6.0f} s] start {cfg} {k} ({len(jobs)} queued)", flush=True)
            time.sleep(10)
        print(f"all done in {time.time() - t0:.0f} s", flush=True)
    elif a.cmd == "score":
        import s134_v4_score as SC
        L.V4 = V5A                         # s134 writes L.V4/score/score_<clip>.pkl -> V5a/score (this process only)
        print(SC.score_clip(CID), flush=True)


if __name__ == "__main__":
    main()
