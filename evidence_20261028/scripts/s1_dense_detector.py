# -*- coding: utf-8 -*-
"""S1 - Run the REAL onboard detectors on every 5 Hz tick of all 4 flights (F-02, F-13).

The authors ran the detectors only on 619 hand-chosen 'scan' frames (run_multiflight_evaluation.py
scan_ranges) and fed the twin with an oracle (every GT support inside the true frustum counts as
'updated'). Here the same two detectors, with the same weights, thresholds, input size and top-1
box selection as tools/run_multiflight_evaluation.py:549-566, are run on the video frame that
corresponds to every 5 Hz twin tick (pose row idx = 0,12,24,...; video frame f = idx - df_sync,
i.e. the same sync offset the authors use for geolocation, applied consistently - F-32).

As a determinism check, the 619 frames of the authors' cache are re-run and compared.
Output (heavy, not versioned): local_data/evidence_20261028/dense_candidates_5hz.json and
authors_frames_recheck.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from common import FLIGHTS, FLIGHTS_CFG, FLIGHT_ORDER, HEAVY, load_traj  # noqa: E402

STEP = 12  # 5 Hz tick = 12 frames at ~58.3 fps (run_matched_degradation_benchmark.py:695)
CLASSES = ["power transmission tower", "electric pylon", "utility pole", "antenna tower"]


def top1(res):
    if res.boxes is None or len(res.boxes) == 0:
        return None
    b = max(res.boxes, key=lambda x: float(x.conf))
    return float(b.conf), [float(v) for v in b.xyxy[0].tolist()]


def main():
    HEAVY.mkdir(parents=True, exist_ok=True)
    out_path = HEAVY / "dense_candidates_5hz.json"
    chk_path = HEAVY / "authors_frames_recheck.json"
    authors = json.loads((FLIGHTS / "raw_candidate_boxes_619frames.json").read_text(encoding="utf-8"))
    dev = 0 if torch.cuda.is_available() else "cpu"
    yoloe = YOLO(str(FLIGHTS / "yoloe-26s-seg.pt"), task="segment")
    yoloe.set_classes(CLASSES)
    lofo_models = {}
    dense = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    recheck = {}
    for fid in FLIGHT_ORDER:
        cfg = FLIGHTS_CFG[fid]
        key = str(cfg["lofo"])
        if key not in lofo_models:
            lofo_models[key] = YOLO(key)
        lofo = lofo_models[key]
        lofo_name = ("YOLOv11n-LOFO (Fold 1)" if fid == "M_20_1RR" else "YOLOv11n-LOFO (Fold 2)")
        n_rows = len(load_traj(fid))
        tick_frames = {idx - cfg["df_sync"]: idx for idx in range(0, n_rows, STEP) if idx - cfg["df_sync"] >= 0}
        auth_frames = {int(k.split(":")[1]) for k in authors if k.split(":")[0] == fid}
        wanted = sorted(set(tick_frames) | auth_frames)
        if fid in dense and len(dense[fid]) >= len(tick_frames):
            print(f"[{fid}] cached ({len(dense[fid])} ticks)")
        dense.setdefault(fid, {})
        cap = cv2.VideoCapture(str(cfg["video"]))
        t0 = time.time()
        cur = 0
        batch = []

        def flush():
            if not batch:
                return
            frames = [b[1] for b in batch]
            r_l = lofo.predict(frames, verbose=False, conf=0.12, imgsz=1280, device=dev)
            r_e = yoloe.predict(frames, verbose=False, conf=0.05, imgsz=1280, device=dev)
            for (f, fr), rl, re in zip(batch, r_l, r_e):
                H, W = fr.shape[:2]
                cands = []
                te = top1(re)
                if te:
                    cands.append(["YOLOE-26s-seg (Zero-Shot)", te[0], *te[1], "full_box"])
                tl = top1(rl)
                if tl:
                    x1, y1, x2, y2 = tl[1]
                    btype = "full_box" if (y2 - y1) / H > 0.16 else "head_box"  # :562-563
                    cands.append([lofo_name, tl[0], x1, y1, x2, y2, btype])
                rec = {"H": H, "W": W, "candidates": cands}
                if f in tick_frames:
                    dense[fid][str(f)] = {**rec, "pose_idx": tick_frames[f]}
                if f in auth_frames:
                    recheck[f"{fid}:{f}"] = rec
            batch.clear()

        for f in wanted:
            while cur < f:
                if not cap.grab():
                    break
                cur += 1
            ok, fr = cap.read()
            cur += 1
            if not ok or fr is None:
                print(f"[{fid}] could not read frame {f}")
                continue
            if fr.shape[0] < fr.shape[1]:
                fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)  # :548-549
            batch.append((f, fr))
            if len(batch) >= 16:
                flush()
        flush()
        cap.release()
        print(f"[{fid}] {len(dense[fid])} ticks, {sum(1 for k in recheck if k.startswith(fid + ':'))} recheck frames, {time.time() - t0:.0f} s")
        out_path.write_text(json.dumps(dense), encoding="utf-8")
    chk_path.write_text(json.dumps(recheck), encoding="utf-8")
    meta = {"torch": torch.__version__, "cv2": cv2.__version__, "device": str(torch.cuda.get_device_name(0) if dev == 0 else "cpu"),
            "ultralytics": __import__("ultralytics").__version__, "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    (HEAVY / "dense_candidates_5hz.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
