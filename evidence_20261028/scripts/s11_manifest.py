# -*- coding: utf-8 -*-
"""S11 - SHA-256 manifest of every input used and every output produced in evidence_20261028."""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHTS, FLIGHTS_CFG, HEAVY, PAPER, REPRO, sha256  # noqa: E402

INPUTS = [REPRO / "multiflight_geolocation_errors.csv", REPRO / "multiflight_detections_lofo.jsonl",
          REPRO / "epistemic_twin_reconciliation_benchmark.csv", REPRO / "matched_video_degradation_benchmark.csv",
          REPRO / "degradation_benchmark" / "unstripped_uav_pose_20hz_packets.jsonl",
          REPRO / "degradation_benchmark" / "unstripped_lean_wire_packets.jsonl",
          REPRO / "degradation_benchmark" / "encoded_videos" / "ref_720p30_20s.mp4",
          FLIGHTS / "corridor_ground_truth.csv", FLIGHTS / "raw_candidate_boxes_619frames.json",
          FLIGHTS / "yoloe-26s-seg.pt", FLIGHTS / "yolo_tower_crossflight_no_m20_1rr.pt", FLIGHTS / "yolo_tower_real_tower_portrait_v1.pt",
          PAPER / "tools" / "geo_projector.py", PAPER / "tools" / "run_matched_degradation_benchmark.py",
          PAPER / "tools" / "run_multiflight_evaluation.py",
          PAPER / "reproducibility" / "unreal_cpp_source" / "PorceTelemetryComponent.cpp",
          PAPER / "reproducibility" / "unreal_cpp_source" / "PorceSemanticProxyActor.cpp",
          HEAVY / "weights" / "mobileclip2_b.ts"]
INPUTS += sorted((REPRO / "degradation_benchmark" / "encoded_videos").glob("h26*_4slice.h26*"))
INPUTS += [FLIGHTS_CFG[f]["traj"] for f in FLIGHTS_CFG] + [FLIGHTS_CFG[f]["video"] for f in FLIGHTS_CFG]
HEAVY_OUT = ["dense_candidates_5hz.json", "authors_frames_recheck.json", "dense_detections_geolocated.csv", "twin_all_results.csv",
             "ground_service_timelines.csv", "reenc_ref_720p30_20s.mp4", "reenc_h264_500kbps_4slice.h264", "same_instant_degraded.h264"]


def main():
    rows = []
    for p in INPUTS:
        if p.exists():
            big = p.stat().st_size > 300e6
            rows.append(["input", str(p.relative_to(PAPER)), p.stat().st_size, sha256(p)])
    for sub in ("scripts", "figures", "tables"):
        for p in sorted((EVID / sub).glob("*")):
            if p.is_file() and p.name != "MANIFEST_sha256.csv":
                rows.append(["output", str(p.relative_to(PAPER)), p.stat().st_size, sha256(p)])
    for n in HEAVY_OUT + sorted(x.name for x in HEAVY.glob("video_matched_rollouts_*.jsonl")) + sorted(x.name for x in (HEAVY / "ue").glob("*") if (HEAVY / "ue").exists()):
        p = HEAVY / n if (HEAVY / n).exists() else HEAVY / "ue" / n
        if p.exists() and p.is_file():
            rows.append(["intermediate", str(p.relative_to(PAPER)), p.stat().st_size, sha256(p)])
    with (EVID / "tables" / "MANIFEST_sha256.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["kind", "path_relative_to_paper", "bytes", "sha256"]); w.writerows(rows)
    print(len(rows), "files hashed", time.strftime("%Y-%m-%d %H:%M"))


if __name__ == "__main__":
    main()
