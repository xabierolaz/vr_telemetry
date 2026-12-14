# -*- coding: utf-8 -*-
"""S72 (agent T3) - Wire-contract bit rates with the dense_G datagram count (G's perception chain, no geofence).

Template: s70_wire_bitrate.py (not modified; same packet logs, same cadence measurement, same 40 B IPv4/UDP/RTP header,
same mission duration, same convention of ONE obstacle datagram per 5 Hz tick with at least one accepted detection,
sized with the mean logged obstacle datagram). Only the obstacle-datagram count changes:
  dense_G_feed      : ticks with >= 1 detection passing the authors' horizon/range gate under G's chain (flight-held-out
                      mount, GT-free dt per flight, A4 base contact for both detectors) and NO geofence - what the
                      onboard system would send without a geofence: 612 primary frames (G/geo_obs.csv, dense5hz,
                      C2_heldout, A4_full, is_primary_frame). The twin clock of s73 has 611 of them (one tick whose synced
                      pose falls beyond the end of the trajectory is dropped there, not on the wire).
  dense_G_all_boxes : upper bound, every gated box of both detectors as its own datagram (748 boxes).
  dense_G_assoc     : only the 224 datagrams associated with a surveyed support (tau = 3 deg) - what a perfect
                      identity filter would leave; for reference, it cannot be implemented onboard without the GT.
  dense_feed (s70)  : the previous count (486, authors' mount/dt with the hand-drawn ROW gate), repeated for comparison.
Inputs : as s70 + local_data/evidence_20261028/G/geo_obs.csv (agent G) + T3/dense_G_detections.csv (s73, cross-check)
Outputs: tables/t_wire_bitrate_G.csv, tables/t_wire_bitrate_G.json
Usage: PY s72_wire_bitrate_G.py   (from evidence_20261028/scripts/)
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHT_ORDER, HEAVY, REPRO, load_traj, sha256  # noqa: E402

HDR = 40


def main():
    import pandas as pd
    pose_f = REPRO / "degradation_benchmark" / "unstripped_uav_pose_20hz_packets.jsonl"
    obs_f = REPRO / "degradation_benchmark" / "unstripped_lean_wire_packets.jsonl"
    dense_f = HEAVY / "dense_detections_geolocated.csv"
    geo_f = HEAVY / "G" / "geo_obs.csv"
    t3_f = HEAVY / "T3" / "dense_G_detections.csv"
    pose_lines = [l for l in pose_f.read_text(encoding="utf-8").splitlines() if l.strip()]
    obs_lines = [l for l in obs_f.read_text(encoding="utf-8").splitlines() if l.strip()]
    pose_sizes = [len(l.encode("utf-8")) for l in pose_lines]
    obs_sizes = [len(l.encode("utf-8")) for l in obs_lines]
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
    # previous dense feed (s70 rule)
    dense_ticks = set()
    with dense_f.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rejected"] == "":
                dense_ticks.add((r["flight_id"], r["pose_idx"]))
    # dense_G (agent G's primary chain)
    o = pd.read_csv(geo_f, low_memory=False)
    o = o[(o.frameset == "dense5hz") & (o.config == "C2_heldout") & (o.geom == "A4_full") & o.hr_gate]
    n_G = int(o.is_primary_frame.sum()); n_G_all = int(len(o))
    n_G_assoc = int((o.is_primary_frame & o.id_C2.notna()).sum())
    per_flight = {fid: int((o.is_primary_frame & (o.flight_id == fid)).sum()) for fid in FLIGHT_ORDER}
    t3 = pd.read_csv(t3_f)
    n_t3 = int(t3.is_primary.sum())
    mean_pose = statistics.mean(pose_sizes); mean_obs = statistics.mean(obs_sizes)
    rows = []
    feeds = [("dense_feed_s70", len(dense_ticks)), ("dense_G_feed", n_G), ("dense_G_all_boxes", n_G_all), ("dense_G_assoc_only", n_G_assoc)]
    for label, n_obs in feeds:
        for R in (1, 2):
            for hdr in (0, HDR):
                pose_kbps = 8.0 * (mean_pose + hdr) * pose_rate_hz / 1000.0
                obs_kbps_avg = 8.0 * R * n_obs * (mean_obs + hdr) / mission_s / 1000.0
                obs_kbps_active = 8.0 * R * (mean_obs + hdr) * 5.0 / 1000.0
                rows.append({"obstacle_feed": label, "R": R, "headers_B_per_packet": hdr, "n_obstacle_datagrams": n_obs,
                             "pose_rate_hz": round(pose_rate_hz, 3), "mean_pose_B": round(mean_pose, 1), "mean_obstacle_B": round(mean_obs, 1),
                             "pose_kbps": round(pose_kbps, 2), "obstacle_kbps_mission_avg": round(obs_kbps_avg, 2),
                             "obstacle_kbps_active_5hz": round(obs_kbps_active, 2),
                             "total_kbps_mission_avg": round(pose_kbps + obs_kbps_avg, 2),
                             "total_kbps_active_pass": round(pose_kbps + obs_kbps_active, 2)})
    with (EVID / "tables" / "t_wire_bitrate_G.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    meta = {"script": "s72_wire_bitrate_G.py", "agent": "T3", "template": "s70_wire_bitrate.py (unmodified)",
            "mission_s": round(mission_s, 2), "durations_s": {k: round(v, 2) for k, v in durations.items()},
            "pose_rate_hz": round(pose_rate_hz, 3), "pose_size_B_mean": round(mean_pose, 2), "obstacle_size_B_mean": round(mean_obs, 2),
            "n_datagrams": dict(feeds), "dense_G_per_flight": per_flight, "dense_G_twin_clock_s73": n_t3,
            "note": "dense_G_feed = one datagram per tick with >= 1 horizon/range-gated box, no geofence (G primary chain)",
            "header_B": HDR,
            "inputs": {str(p.relative_to(REPRO.parent)): sha256(p) for p in (pose_f, obs_f, dense_f, geo_f, t3_f)}}
    (EVID / "tables" / "t_wire_bitrate_G.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
