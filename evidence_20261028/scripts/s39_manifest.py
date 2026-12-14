# -*- coding: utf-8 -*-
"""S39 - SHA-256 manifest of the T-agent files only (inputs, scripts s30-s39, t_twin2_* tables,
fig_twin2_* figures, README_T_twin.md and the intermediates in local_data/evidence_20261028/T/).
It writes tables/MANIFEST_T_twin2_sha256.csv and leaves tables/MANIFEST_sha256.csv (S11) untouched,
because other agents write into the same folders in parallel.
Option --out NAME (agent T2): write tables/NAME instead (e.g. MANIFEST_T2_sha256.csv); the default is unchanged.
"""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHTS, FLIGHTS_CFG, HEAVY, PAPER, REPRO, sha256  # noqa: E402

INPUTS = [REPRO / "multiflight_detections_lofo.jsonl", FLIGHTS / "corridor_ground_truth.csv",
          REPRO / "degradation_benchmark" / "unstripped_lean_wire_packets.jsonl",
          REPRO / "degradation_benchmark" / "unstripped_uav_pose_20hz_packets.jsonl",
          REPRO / "degradation_benchmark" / "cached_video_results_v4.json", FLIGHTS / "yoloe-26s-seg.pt",
          PAPER / "tools" / "geo_projector.py", HEAVY / "dense_candidates_5hz.json", HEAVY / "dense_detections_geolocated.csv",
          HEAVY / "weights" / "mobileclip2_b.ts", EVID / "tables" / "t_ue58_frame_time_measured.csv",
          EVID / "tables" / "t_twin_all_results.csv", EVID / "scripts" / "common.py", EVID / "scripts" / "s2_twin_recalc.py"]
INPUTS += [FLIGHTS_CFG[f]["traj"] for f in FLIGHTS_CFG] + [FLIGHTS_CFG["M_20_1RR"]["video"]]
INPUTS += [EVID / "scripts" / "s64_channel_traces.py", EVID / "scripts" / "s69_channel_lib.py"]
INPUTS += sorted((HEAVY / "C").glob("link_trace_*.csv"))
cal = EVID / "tables" / "t_channel_calibration.json"
if cal.exists():
    INPUTS.append(cal)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="MANIFEST_T_twin2_sha256.csv")
    args = ap.parse_args()
    rows = []
    for p in INPUTS:
        if p.exists():
            rows.append(["input", str(p.relative_to(PAPER)), p.stat().st_size, sha256(p)])
    outs = sorted((EVID / "scripts").glob("s3[0-9]_*.py")) + sorted((EVID / "tables").glob("t_twin2_*")) + \
        sorted((EVID / "figures").glob("fig_twin2_*")) + [EVID / "README_T_twin.md"]
    for p in outs:
        if p.exists():
            rows.append(["output", str(p.relative_to(PAPER)), p.stat().st_size, sha256(p)])
    for p in sorted((HEAVY / "T").glob("*")):
        if p.is_file():
            rows.append(["intermediate", str(p.relative_to(PAPER)), p.stat().st_size, sha256(p)])
    with (EVID / "tables" / args.out).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["kind", "path_relative_to_paper", "bytes", "sha256"]); w.writerows(rows)
    print(len(rows), "files hashed", time.strftime("%Y-%m-%d %H:%M"))


if __name__ == "__main__":
    main()
