# -*- coding: utf-8 -*-
"""S70 - Wire-contract bit rates from the logged packets (F-22, M05).

Replaces the analytical rule of the previous version (mean size x nominal 20 Hz) by rates computed from
the logged pose packets at their real send cadence, and gives the obstacle stream for the two feeds used
in the paper: the authors' sparse log (259 datagrams) and the dense detector feed (one datagram per 5 Hz
tick with at least one accepted detection, sized with the mean logged obstacle datagram). Rates are given
without and with IPv4/UDP/RTP headers (20 + 8 + 12 = 40 B per packet), so that video and twin are counted
the same way.

Inputs : reproducibility/degradation_benchmark/unstripped_uav_pose_20hz_packets.jsonl
         reproducibility/degradation_benchmark/unstripped_lean_wire_packets.jsonl
         local_data/evidence_20261028/dense_detections_geolocated.csv (S2)
         reproducibility/flights/trajectory_*.csv (durations)
Outputs: tables/t_wire_bitrate.csv, tables/t_wire_bitrate.json
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHT_ORDER, HEAVY, REPRO, load_traj, sha256  # noqa: E402

HDR = 40  # IPv4 (20) + UDP (8) + RTP (12) bytes per packet
STEP = 12  # pose rows per 5 Hz tick (S2)


def main():
    pose_f = REPRO / "degradation_benchmark" / "unstripped_uav_pose_20hz_packets.jsonl"
    obs_f = REPRO / "degradation_benchmark" / "unstripped_lean_wire_packets.jsonl"
    dense_f = HEAVY / "dense_detections_geolocated.csv"
    pose_lines = [l for l in pose_f.read_text(encoding="utf-8").splitlines() if l.strip()]
    obs_lines = [l for l in obs_f.read_text(encoding="utf-8").splitlines() if l.strip()]
    # serialized size = bytes of the logged JSON line (UTF-8, no newline)
    pose_sizes = [len(l.encode("utf-8")) for l in pose_lines]
    obs_sizes = [len(l.encode("utf-8")) for l in obs_lines]
    # split pose log into flights at backward jumps of t_unix (as S5) and measure the real cadence
    t = [json.loads(l)["t_unix"] for l in pose_lines]
    flights, cur = [], [0]
    for i in range(1, len(t)):
        if t[i] < t[i - 1]:
            flights.append(cur); cur = []
        cur.append(i)
    flights.append(cur)
    pose_span = sum(t[f[-1]] - t[f[0]] for f in flights)
    pose_rate_hz = (len(t) - len(flights)) / pose_span
    durations = {fid: (lambda tr: tr[-1]["t_rel_s"] - tr[0]["t_rel_s"])(load_traj(fid)) for fid in FLIGHT_ORDER}
    mission_s = sum(durations.values())
    # dense feed: ticks with >= 1 accepted detection (primary observation sent once per tick)
    dense_ticks = set()
    with dense_f.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rejected"] == "":
                dense_ticks.add((r["flight_id"], r["pose_idx"]))
    n_dense = len(dense_ticks)
    mean_pose = statistics.mean(pose_sizes)
    mean_obs = statistics.mean(obs_sizes)

    def kbps(nbytes, seconds):
        return 8.0 * nbytes / seconds / 1000.0

    rows = []
    pose_bytes_per_s = mean_pose * pose_rate_hz
    for label, n_obs, size in (("sparse_log", len(obs_sizes), sum(obs_sizes)),
                               ("dense_feed", n_dense, n_dense * mean_obs)):
        for R in (1, 2):
            for hdr in (0, HDR):
                pose_kbps = 8.0 * (mean_pose + hdr) * pose_rate_hz / 1000.0
                obs_kbps_avg = kbps(R * (size + n_obs * hdr), mission_s)
                # active pass: one datagram per 5 Hz tick
                obs_kbps_active = 8.0 * R * (mean_obs + hdr) * 5.0 / 1000.0
                rows.append({"obstacle_feed": label, "R": R, "headers_B_per_packet": hdr,
                             "n_obstacle_datagrams": n_obs, "pose_rate_hz": round(pose_rate_hz, 3),
                             "mean_pose_B": round(mean_pose, 1), "mean_obstacle_B": round(mean_obs, 1),
                             "pose_kbps": round(pose_kbps, 2), "obstacle_kbps_mission_avg": round(obs_kbps_avg, 2),
                             "obstacle_kbps_active_5hz": round(obs_kbps_active, 2),
                             "total_kbps_mission_avg": round(pose_kbps + obs_kbps_avg, 2),
                             "total_kbps_active_pass": round(pose_kbps + obs_kbps_active, 2)})
    out_csv = EVID / "tables" / "t_wire_bitrate.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    meta = {"mission_s": round(mission_s, 2), "durations_s": {k: round(v, 2) for k, v in durations.items()},
            "n_pose_packets": len(pose_sizes), "pose_flights_split": [len(f) for f in flights],
            "pose_span_s": round(pose_span, 2), "pose_rate_hz": round(pose_rate_hz, 3),
            "pose_size_B": {"mean": round(mean_pose, 2), "sd": round(statistics.stdev(pose_sizes), 2)},
            "obstacle_size_B": {"mean": round(mean_obs, 2), "sd": round(statistics.stdev(obs_sizes), 2), "n": len(obs_sizes)},
            "n_dense_datagrams": n_dense, "header_B": HDR,
            "inputs": {str(p.relative_to(REPRO.parent)): sha256(p) for p in (pose_f, obs_f, dense_f)}}
    (EVID / "tables" / "t_wire_bitrate.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
