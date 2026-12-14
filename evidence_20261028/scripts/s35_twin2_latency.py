# -*- coding: utf-8 -*-
"""S35 - F-08 / M12: MODELLED packet-to-viewport latency with terms aligned to the code.

The authors' code (tools/run_matched_degradation_benchmark.py:399-402, :742-743, :885-887) adds, for
every delivered in-frustum update: t_inf (draw from 200 YOLOE timings on 640-px inputs of the 720p
clip, mean 47.63 ms, PC of unrecorded hardware, NOT onboard) + t_tx ~ Lognormal(ln 12 ms, 0.30)
+ t_poll ~ U(0, 100 ms) + ue_update_ms (0.0947 ms, the N=10 row of unreal_scalability_telemetry.json;
the paper text says 0.864 ms) and, for an R=2 recovered copy, + k_int * 0.206 s. The 0.42 ms JSON
serialisation of the text is not in the code.

Here (all terms explicit, each one either measured here or a declared assumption):
  t_inf  : YOLOE-26s-seg re-measured on THIS machine (AMD Ryzen 9 9950X) on CPU, 4 torch threads, on
           flight frames of M_20_1RR (every 10th 5 Hz tick), at imgsz 640 / conf 0.06 (authors' latency
           setting) and imgsz 1280 / conf 0.05 (setting of the detector that feeds the twin, S1). The
           GPU (RTX 5090) was shared with other running processes at measurement time, so GPU timings
           were NOT taken (see T/inference_cpu.json for the nvidia-smi snapshot). The authors' 200 timings
           are kept as a second variant (hardware unknown).
  t_ser  : json.dumps of every logged obstacle datagram (unstripped_lean_wire_packets.jsonl), median of
           200 repetitions per packet, this machine, single thread.
  t_tx   : Lognormal(ln 12 ms, 0.30)  - declared assumption (authors).
  t_poll : Uniform(0, 100 ms)         - declared assumption (authors).
  t_ue   : proxy state update for N=10 proxies measured in UE 5.8 (tables/t_ue58_frame_time_measured.csv,
           python_setter_update_ms_mean = 0.2774 ms); variant '+frame' adds the wait for the next frame
           U(0, FT) plus one frame FT, FT = 21.774 ms (median FrameTime, N=10, editor viewport).
Samples: one per delivered detection datagram of the dense feed (real detector), channel T, 50 CRN
rollouts per condition; R=2 adds the recovered copies (+ k_int*DT, k_int = 3).
Usage: PY s35_twin2_latency.py [--skip-inference]   (run from local_data/evidence_20261028/weights/)
Outputs: tables/t_twin2_latency_terms.csv, t_twin2_latency_modelled.csv/.tex, T/inference_cpu.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
from common import FLIGHTS, FLIGHTS_CFG, REPRO, load_traj, sha256  # noqa: E402

SEED_LAT = 35035
K_INT = 3


def cpu_name():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out or platform.processor()
    except Exception as e:  # noqa: BLE001
        return f"{platform.processor()} ({e})"


def gpu_snapshot():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip() + " | compute apps: " + \
            subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30).stdout.strip().replace("\n", "; ")
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi unavailable ({e})"


def cpu_load():
    try:
        return float(subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                                    capture_output=True, text=True, timeout=30).stdout.strip())
    except Exception:  # noqa: BLE001
        return float("nan")


LOAD_LIMIT = 50.0   # % whole-CPU load from OTHER processes above which a CPU timing is declared invalid


def measure_inference():
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    snap_before = gpu_snapshot()
    fid = "M_20_1RR"; cfg = FLIGHTS_CFG[fid]
    n_rows = len(load_traj(fid))
    frames_idx = [idx - cfg["df_sync"] for idx in range(0, n_rows, 12 * 10)]
    cap = cv2.VideoCapture(str(cfg["video"])); cur = 0; frames = []
    for f in frames_idx:
        while cur < f:
            cap.grab(); cur += 1
        ok, fr = cap.read(); cur += 1
        if ok:
            if fr.shape[0] < fr.shape[1]:
                fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)
            frames.append(fr)
    cap.release()
    model = YOLO(str(FLIGHTS / "yoloe-26s-seg.pt"), task="segment")
    model.set_classes(["power transmission tower", "electric pylon", "utility pole", "antenna tower"])
    res = {}
    loads = {"before_any": cpu_load()}
    for imgsz, conf in ((640, 0.06), (1280, 0.05)):
        loads[f"before_imgsz{imgsz}"] = cpu_load()
        for fr in frames[:3]:
            model.predict(fr, verbose=False, conf=conf, imgsz=imgsz, device="cpu")
        ts = []
        for fr in frames:
            t0 = time.perf_counter()
            model.predict(fr, verbose=False, conf=conf, imgsz=imgsz, device="cpu")
            ts.append((time.perf_counter() - t0) * 1000.0)
        res[f"imgsz{imgsz}"] = ts
        loads[f"after_imgsz{imgsz}"] = cpu_load()
    import ultralytics
    meta = {"device": "cpu", "torch_threads": 4, "cpu": cpu_name(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "n_frames": len(frames), "frame_source": f"{fid} video, pose rows 0,120,240,... (frame = row - df_sync), rotated to portrait, full 2160x3840",
            "gpu_snapshot_before": snap_before, "gpu_snapshot_after": gpu_snapshot(),
            "note": "GPU not used: other compute processes were active on the RTX 5090 at measurement time.",
            "cpu_load_pct": loads, "load_limit_pct": LOAD_LIMIT,
            "valid": bool(np.nanmax([loads["before_any"], loads["before_imgsz640"]]) < LOAD_LIMIT),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"), "times_ms": res}
    (C.TDIR / "inference_cpu.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def measure_serialisation():
    bench = REPRO / "degradation_benchmark"
    out = {}
    for name in ("unstripped_lean_wire_packets.jsonl", "unstripped_uav_pose_20hz_packets.jsonl"):
        lines = [l for l in (bench / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        pk = [json.loads(l) for l in lines]
        if "pose" in name:
            pk = pk[::10]
        per = []
        for p in pk:
            t0 = time.perf_counter_ns()
            for _ in range(200):
                json.dumps(p).encode("utf-8")
            per.append((time.perf_counter_ns() - t0) / 200 / 1e6)
        out[name] = {"sha256": sha256(bench / name), "n_packets_timed": len(per), "ms": per,
                     "bytes_mean": float(np.mean([len(json.dumps(p).encode()) for p in pk]))}
    return out


def delivered_samples(TL, p, TB):
    """Per rollout: number of delivered first copies and recovered R=2 copies of dense detections."""
    masks = C.channel_T(TL, p, TB, 1 if p <= 0 else C.N_MC)
    n1 = n2 = 0
    for m in masks:
        for tl in TL:
            F = tl["feeds"]["dense"]; c1, c2, _ = m[tl["fid"]]
            n1 += int((F & ~c1[:, None]).sum())
            rec = (c1[:-K_INT] & ~c2[K_INT:])[:, None] & F[:-K_INT]
            n2 += int(rec.sum())
    return n1, n2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-inference", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    inf_path = C.TDIR / "inference_cpu.json"
    inf = json.loads(inf_path.read_text(encoding="utf-8")) if (args.skip_inference and inf_path.exists()) else measure_inference()
    ser = measure_serialisation()
    authors_inf = json.loads((REPRO / "degradation_benchmark" / "cached_video_results_v4.json").read_text(encoding="utf-8"))["infer_times_ms"]
    ue = {r["n_proxies"]: r for r in csv.DictReader((C.TABLES / "t_ue58_frame_time_measured.csv").open(encoding="utf-8"))}
    t_ue = float(ue["10"]["python_setter_update_ms_mean"]); FT = float(ue["10"]["csv_FrameTime_median_ms"])
    terms = []

    def term(name, arr, src):
        a = np.asarray(arr, float)
        terms.append({"term": name, "n": len(a), "mean_ms": round(float(a.mean()), 4), "median_ms": round(float(np.median(a)), 4),
                      "p95_ms": round(float(np.percentile(a, 95)), 4), "min_ms": round(float(a.min()), 4), "max_ms": round(float(a.max()), 4),
                      "source": src})
    term("t_inf YOLOE-26s-seg, authors' 200 timings (imgsz 640, 720p clip)", authors_inf, "cached_video_results_v4.json; hardware not recorded; not onboard")
    valid = bool(inf.get("valid", False))
    tag = "measured" if valid else f"INVALID - CPU busy with other processes (load {inf.get('cpu_load_pct')})"
    term("t_inf YOLOE-26s-seg, CPU this machine, imgsz 640", inf["times_ms"]["imgsz640"], f"{tag}, {inf['cpu']}, 4 threads")
    term("t_inf YOLOE-26s-seg, CPU this machine, imgsz 1280 (S1 detector setting)", inf["times_ms"]["imgsz1280"], f"{tag}, {inf['cpu']}, 4 threads")
    term("t_ser json.dumps obstacle datagram", ser["unstripped_lean_wire_packets.jsonl"]["ms"], "measured, this machine, Python json")
    term("t_ser json.dumps 20 Hz pose packet (every 10th)", ser["unstripped_uav_pose_20hz_packets.jsonl"]["ms"], "measured, this machine")
    terms.append({"term": "t_tx", "source": "assumption: Lognormal(ln 12 ms, 0.30)", "median_ms": 12.0})
    terms.append({"term": "t_poll", "source": "assumption: Uniform(0, 100 ms)", "mean_ms": 50.0})
    terms.append({"term": "t_ue proxy update, N=10", "mean_ms": t_ue, "source": "t_ue58_frame_time_measured.csv (UE 5.8 editor, this machine)"})
    terms.append({"term": "t_frame (variant)", "median_ms": FT, "source": "median FrameTime N=10, same CSV; variant adds U(0,FT)+FT"})
    keys = []
    for r in terms:
        keys += [k for k in r if k not in keys]
    with (C.TABLES / "t_twin2_latency_terms.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(terms)
    TL = C.build_timelines()
    rng = np.random.default_rng(SEED_LAT)
    ser_ms = np.asarray(ser["unstripped_lean_wire_packets.jsonl"]["ms"])
    variants = {
        "authors' terms (check)": dict(inf=np.asarray(authors_inf), ser=None, ue=0.0947, frame=False),
        "A: t_inf authors (640 px, unknown PC) + measured t_ser + UE N=10": dict(inf=np.asarray(authors_inf), ser=ser_ms, ue=t_ue, frame=False),
        "B: t_inf CPU 640 px (this machine) + measured t_ser + UE N=10": dict(inf=np.asarray(inf["times_ms"]["imgsz640"]), ser=ser_ms, ue=t_ue, frame=False),
        "C: t_inf CPU 1280 px (S1 setting) + measured t_ser + UE N=10": dict(inf=np.asarray(inf["times_ms"]["imgsz1280"]), ser=ser_ms, ue=t_ue, frame=False),
        "A+frame: as A plus next-frame wait and one frame": dict(inf=np.asarray(authors_inf), ser=ser_ms, ue=t_ue, frame=True),
    }
    conds = [(0.0, 1.0)] + [(p, TB) for p in (0.05, 0.15, 0.30) for TB in (C.TB_L5, C.TB_L15)]
    out = []
    for (p, TB) in conds:
        n1, n2 = delivered_samples(TL, p, TB)
        for vname, v in variants.items():
            def draw(n, extra=0.0):
                x = rng.choice(v["inf"], n) + rng.lognormal(np.log(12.0), 0.30, n) + rng.uniform(0.0, 100.0, n) + v["ue"] + extra
                if v["ser"] is not None:
                    x = x + rng.choice(v["ser"], n)
                if v["frame"]:
                    x = x + rng.uniform(0.0, FT, n) + FT
                return x
            s1 = draw(n1)
            s2 = np.concatenate([s1, draw(n2, K_INT * C.DT * 1000.0)]) if n2 else s1
            for R, s in (("R=1", s1), ("R=2", s2)):
                out.append({"variant": vname + ("" if valid or not vname.startswith(("B:", "C:")) else " [INVALID: contended CPU]"), "p_loss": p, "T_B_s": round(TB, 4) if p > 0 else "", "R": R, "n_samples": len(s),
                            "share_recovered_copies_pct": round(100.0 * n2 / max(1, len(s2)), 2) if R == "R=2" else 0.0,
                            "median_ms": round(float(np.median(s)), 1), "p95_ms": round(float(np.percentile(s, 95)), 1),
                            "min_ms": round(float(s.min()), 1), "max_ms": round(float(s.max()), 1)})
    with (C.TABLES / "t_twin2_latency_modelled.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    L = [r"% generated by evidence_20261028/scripts/s35_twin2_latency.py", r"\begin{tabular}{@{}lllrr@{}}", r"\toprule",
         r"Inference term & Copies & Median (ms), range over conditions & p95 (ms), range & min--max sample (ms) \\", r"\midrule"]
    for vname in [v for v in list(variants)[1:] if valid or not v.startswith(("B:", "C:"))]:
        for R in ("R=1", "R=2"):
            rr = [r for r in out if r["variant"] == vname and r["R"] == R]
            L.append(f"{vname.split(':')[0]} & {R} & {min(r['median_ms'] for r in rr):.1f}--{max(r['median_ms'] for r in rr):.1f} & "
                     f"{min(r['p95_ms'] for r in rr):.1f}--{max(r['p95_ms'] for r in rr):.1f} & "
                     f"{min(r['min_ms'] for r in rr):.1f}--{max(r['max_ms'] for r in rr):.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (C.TABLES / "t_twin2_latency_modelled.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = {"script": "s35_twin2_latency.py", "seed": SEED_LAT, "k_int": K_INT, "inference_meta": {k: v for k, v in inf.items() if k != "times_ms"},
            "versions": C.env_versions(), "runtime_s": round(time.time() - t_start, 1)}
    (C.TABLES / "t_twin2_meta_latency.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for r in terms:
        print(r)
    for r in out:
        if r["variant"].startswith(("authors", "A:", "C:")) and r["p_loss"] in (0.0, 0.15, 0.30):
            print(r)


if __name__ == "__main__":
    main()
