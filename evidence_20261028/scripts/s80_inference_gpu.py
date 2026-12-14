# -*- coding: utf-8 -*-
"""S80 - Detector inference time on the test machine's GPU (F-08).

Measures YOLOE-26s-seg (the primary detector of the twin's perception chain) per frame, batch size 1, on
the RTX 5090 of the test machine, at imgsz 1280 / conf 0.05 (setting of S1, the detector that feeds the
twin) and imgsz 640 / conf 0.06 (setting of the earlier latency figure). Frames: every 10th 5 Hz tick of
M_20_1RR (as s35). Timing = wall clock around model.predict() including pre- and post-processing, after
20 warm-up calls, with torch.cuda.synchronize(). GPU and CPU load are recorded before and after each block;
the run is marked valid only if no other compute process is on the GPU and CPU load < 50 %.
This is NOT an onboard measurement: the aircraft's compute is not modelled.

Run from local_data/evidence_20261028/weights/ (mobileclip2_b.ts) with YOLO_AUTOINSTALL=False.
Output: tables/t_inference_gpu.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHTS, FLIGHTS_CFG, load_traj  # noqa: E402

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
CLASSES = ["power transmission tower", "electric pylon", "utility pole", "antenna tower"]


def cpu_load():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                         capture_output=True, text=True).stdout.strip()
    return float(out) if out else float("nan")


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used",
                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    return {"gpu": q, "compute_apps": apps}


def main():
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    fid = "M_20_1RR"; cfg = FLIGHTS_CFG[fid]
    n_rows = len(load_traj(fid))
    idxs = [i for i in range(0, n_rows, 12 * 10)]
    cap = cv2.VideoCapture(str(cfg["video"])); cur = 0; frames = []
    for f in idxs:
        while cur < f:
            cap.grab(); cur += 1
        ok, fr = cap.read(); cur += 1
        if ok:
            if fr.shape[0] < fr.shape[1]:
                fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)
            frames.append(fr)
    cap.release()
    model = YOLO(str(FLIGHTS / "yoloe-26s-seg.pt"), task="segment")
    model.set_classes(CLASSES)
    out = {"frames": len(frames), "frame_shape": list(frames[0].shape), "device": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "cuda": torch.version.cuda, "ultralytics": ultralytics.__version__,
           "cpu_load_before": cpu_load(), "gpu_before": gpu_state(), "blocks": {}}
    for imgsz, conf in ((1280, 0.05), (640, 0.06)):
        for k in range(20):
            model.predict(frames[k % len(frames)], verbose=False, conf=conf, imgsz=imgsz, device=0)
        torch.cuda.synchronize()
        load0 = cpu_load(); g0 = gpu_state()
        ts = []
        for _ in range(3):  # three passes over the frames
            for fr in frames:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                model.predict(fr, verbose=False, conf=conf, imgsz=imgsz, device=0)
                torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000.0)
        load1 = cpu_load()
        a = np.asarray(ts)
        out["blocks"][f"imgsz{imgsz}"] = {
            "n": int(a.size), "mean_ms": round(float(a.mean()), 3), "median_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "max_ms": round(float(a.max()), 3),
            "cpu_load_before": load0, "cpu_load_after": load1, "gpu_before": g0, "times_ms": [round(x, 3) for x in ts]}
    # Windows/WDDM lists every graphics client as a "compute app" with [N/A] memory, so validity is judged on
    # GPU utilisation before the run (< 10 %) and CPU load before each block (< 50 %).
    util0 = float(out["gpu_before"]["gpu"].split(",")[2].strip().rstrip(" %"))
    out["valid"] = bool(util0 < 10 and max(b["cpu_load_before"] for b in out["blocks"].values()) < 50)
    out["note"] = "Desktop GPU of the test machine, batch 1, pre/post-processing included; not an onboard measurement."
    (EVID / "tables" / "t_inference_gpu.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "blocks"}, indent=1))
    for k, b in out["blocks"].items():
        print(k, {kk: vv for kk, vv in b.items() if kk != "times_ms"})


if __name__ == "__main__":
    main()
