# -*- coding: utf-8 -*-
"""S5 - F-06: ground-side frustum service, replayed from the logged wire streams.

The manuscript (l. 186) says the ground service evaluates Eq. (3) with the last received 20 Hz pose.
The C++ plugin does not: PorceTelemetryComponent.cpp:936/:1385 and PorceSemanticProxyActor.cpp:1466
use the `expected_visible` flag carried by the LAST obstacle packet, and the plugin destroys an entity
DespawnAfterS = 3 s (PorceTelemetryComponent.h:125, .cpp:1416-1475) after its last update.

This script is a reference ground service (pure Python, no UE) that consumes ONLY what reaches the
ground: the 20 Hz pose packets (unstripped_uav_pose_20hz_packets.jsonl) and the obstacle datagrams
(unstripped_lean_wire_packets.jsonl), plus a static calibration file (ground_calibration.json).
At a 5 Hz render clock it assigns, for every entity:
   ground : Eq. (4) with FoV computed on the ground from the last received pose and the entity's
            transmitted lat/lon (Eq. 3, GeoProjector.frustum_visibility_3d, archetype mid-height)
   plugin : what the shipped plugin logic does (expected_visible of the last packet; despawn after
            DespawnAfterS = 3 s default, and the paper's 600 s as a second emulation)
Belief: Eq. (5) as written/implemented (lambda of the CURRENT state times the whole post-tau_s age)
and the piecewise hazard integral exp(-int lambda(sigma(s)) ds) for comparison (F-09).
Replays: lossless, and one shared physical-time GE realisation (p=0.15, T_B=1.03 s, seed 4242)
applied to pose and obstacle packets by send time.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, HEAVY, REPRO, GeoProjector, TimeGE, sha256  # noqa: E402

BENCH = REPRO / "degradation_benchmark"
POSE_LOG = BENCH / "unstripped_uav_pose_20hz_packets.jsonl"
OBS_LOG = BENCH / "unstripped_lean_wire_packets.jsonl"
CAL = json.loads((Path(__file__).resolve().parent / "ground_calibration.json").read_text(encoding="utf-8"))
T_BASE = 1783330728.0  # base used by the authors for both logs (run_matched_degradation_benchmark.py:175, :255)
LAM = {"LIVE": 0.08, "OOF": 0.017, "IFU": 0.37}


def split_pose_log():
    rows = [json.loads(l) for l in POSE_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    cuts = [0] + [i for i in range(1, len(rows)) if rows[i]["t_unix"] < rows[i - 1]["t_unix"]] + [len(rows)]
    order = CAL["pose_log_flight_order"]
    assert len(cuts) - 1 == len(order), cuts
    return {order[k]: rows[cuts[k]:cuts[k + 1]] for k in range(len(order))}


class GroundService:
    def __init__(self, fid):
        self.fid = fid; self.cal = CAL["flights"][fid]; self.pose = None; self.ent = {}

    def on_pose(self, pkt):
        self.pose = pkt

    def fov(self, lat, lon, arch):
        if self.pose is None:
            return False
        p = self.pose
        vis, _ = GeoProjector.frustum_visibility_3d(
            p["lat"], p["lon"], p["alt_msl"] - self.cal["terrain_msl"], p["yaw"], p["pitch"], p["roll"],
            lat, lon, 0.5 * CAL["archetype_height_m"][arch],
            mount_yaw_deg=self.cal["mount_yaw_deg"], mount_pitch_deg=self.cal["mount_pitch_deg"],
            mount_roll_deg=self.cal["mount_roll_deg"], **CAL["frustum"])
        return bool(vis)

    def on_obstacles(self, pkt):
        for o in pkt["obstacles"]:
            e = self.ent.setdefault(o["entity_id"], {"hist": [], "integral": 0.0, "last_t": None})
            e.update(lat=o["lat"], lon=o["lon"], arch=o["sppa_archetype"], last_seen=o["source_timestamp_s"] - T_BASE,
                     ev=bool(o.get("expected_visible")), has_ev="expected_visible" in o, r95=o["uncertainty"]["radius_95_m"])
            e["integral"] = 0.0; e["last_t"] = None

    def render(self, now, dt):
        out = []
        tau = CAL["tau_s"]
        for eid, e in self.ent.items():
            age = now - e["last_seen"]
            f = self.fov(e["lat"], e["lon"], e["arch"])
            g = "LIVE" if age <= tau else ("OOF" if not f else "IFU")
            p = "LIVE" if age <= tau else ("OOF" if (e["has_ev"] and not e["ev"]) else "IFU")
            b_paper = math.exp(-LAM["LIVE"] * min(age, tau) - LAM[g] * max(0.0, age - tau))
            # piecewise integral of the hazard actually experienced since the last confirmation
            if e["last_t"] is None:
                e["integral"] = LAM["LIVE"] * min(age, tau) + LAM[g] * max(0.0, age - tau); e["last_t"] = now
            else:
                a0 = age - (now - e["last_t"])
                seg_live = max(0.0, min(age, tau) - min(a0, tau)); seg_post = max(0.0, max(0.0, age - tau) - max(0.0, a0 - tau))
                e["integral"] += LAM["LIVE"] * seg_live + LAM[g] * seg_post; e["last_t"] = now
            out.append(dict(entity=eid, age=age, fov_ground=f, ev_last=e["ev"], state_ground=g, state_plugin=p,
                            belief_eq5=b_paper, belief_piecewise=math.exp(-e["integral"])))
        return out


def replay(fid, poses, obs_pkts, channel=None):
    svc = GroundService(fid)
    t_pose = np.array([p["t_unix"] - T_BASE for p in poses]); t_obs = np.array([o["t_rel_s"] for o in obs_pkts])
    lost_pose = channel.lost(t_pose) if channel else np.zeros(len(poses), bool)
    lost_obs = channel.lost(t_obs) if channel else np.zeros(len(obs_pkts), bool)
    events = [(t, 0, i) for i, t in enumerate(t_pose) if not lost_pose[i]] + [(t, 1, i) for i, t in enumerate(t_obs) if not lost_obs[i]]
    events.sort()
    clock = np.arange(t_pose[0], t_pose[-1], 0.2)
    ev_i = 0; rows = []; agree = []
    last_render = {}
    for now in clock:
        while ev_i < len(events) and events[ev_i][0] <= now:
            t, kind, i = events[ev_i]
            if kind == 0:
                svc.on_pose(poses[i])
            else:
                for o in obs_pkts[i]["obstacles"]:  # does the ground frustum agree with the onboard flag at arrival?
                    agree.append((svc.fov(o["lat"], o["lon"], o["sppa_archetype"]), bool(o["expected_visible"])))
                svc.on_obstacles(obs_pkts[i])
            ev_i += 1
        for r in svc.render(now, 0.2):
            r.update(flight_id=fid, t=round(float(now), 3)); rows.append(r)
    return rows, agree


def plugin_despawn(rows, keep_s):
    """Plugin state with entity destruction once age > DespawnAfterS (state 'GONE')."""
    return ["GONE" if r["age"] > keep_s else r["state_plugin"] for r in rows]


def build_dense_wire(poses):
    """Obstacle datagrams from the dense real-detector run (S1/S2: dense_detections_geolocated.csv):
    one primary accepted detection per 5 Hz tick (YOLOE preferred, as the authors), entity identity =
    nearest GT support (best-case identity, labelled 'gt:'), expected_visible computed onboard with the
    synced pose of that tick (as the authors' onboard flag)."""
    from common import FLIGHTS_CFG, frustum, load_traj
    rows = list(csv.DictReader((HEAVY / "dense_detections_geolocated.csv").open(encoding="utf-8")))
    rows = [r for r in rows if r["rejected"] == ""]
    by_tick = defaultdict(list)
    for r in rows:
        by_tick[(r["flight_id"], int(r["pose_idx"]))].append(r)
    out = defaultdict(list)
    trajs = {}
    for (fid, pidx), rs in sorted(by_tick.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        cfg = FLIGHTS_CFG[fid]
        if fid not in trajs:
            trajs[fid] = load_traj(fid)
        ye = [r for r in rs if r["detector"].startswith("YOLOE")]
        r = ye[0] if ye else rs[0]
        arch = "mv_distribution_pole" if cfg["corridor"] == "A" else "hv_lattice_tower"
        pose = trajs[fid][pidx]
        ev = frustum(pose, cfg["terrain_msl"], cfg["mount"], float(r["lat"]), float(r["lon"]), 0.5 * CAL["archetype_height_m"][arch])
        out[fid].append({"flight_id": fid, "frame_idx": pidx, "t_rel_s": float(r["t_rel_s"]), "obstacles": [{
            "entity_id": "gt:" + r["pole_id"], "lat": round(float(r["lat"]), 6), "lon": round(float(r["lon"]), 6),
            "sppa_archetype": arch, "source_timestamp_s": round(T_BASE + float(r["t_rel_s"]), 3), "expected_visible": bool(ev),
            "uncertainty": {"radius_95_m": float(r["r95"])}}]})
    return out


def main():
    poses = split_pose_log()
    obs = [json.loads(l) for l in OBS_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_f_auth = defaultdict(list)
    for o in obs:
        by_f_auth[o["flight_id"]].append(o)
    by_f_dense = build_dense_wire(poses)
    HEAVY.mkdir(parents=True, exist_ok=True)
    summary = []
    all_rows = {}
    for scen, ch_args, by_f in (("authors_wire_lossless", None, by_f_auth),
                                ("authors_wire_GE_p15_TB1.03s_seed4242", (0.15, 1.0286, 4242), by_f_auth),
                                ("dense_detector_wire_lossless", None, by_f_dense),
                                ("dense_detector_wire_GE_p15_TB1.03s_seed4242", (0.15, 1.0286, 4242), by_f_dense)):
        for fid in CAL["pose_log_flight_order"]:
            if fid not in by_f:
                summary.append({"scenario": scen, "flight_id": fid, "note": "no obstacle packets on the wire for this flight"})
                continue
            ch = None
            if ch_args:
                ch = TimeGE(-1.0, 400.0, ch_args[0], ch_args[1], np.random.default_rng(ch_args[2] + CAL["pose_log_flight_order"].index(fid)))
            rows, agree = replay(fid, poses[fid], by_f[fid], ch)
            all_rows[(scen, fid)] = rows
            g = Counter(r["state_ground"] for r in rows); p = Counter(r["state_plugin"] for r in rows)
            p3 = Counter(plugin_despawn(rows, CAL["plugin_DespawnAfterS_default"]))
            n = len(rows)
            mismatch = sum(1 for r in rows if r["state_ground"] != r["state_plugin"])
            ag = sum(1 for a, b in agree if a == b)
            summary.append({
                "scenario": scen, "flight_id": fid, "render_ticks_x_entities": n, "n_entities": len({r["entity"] for r in rows}),
                "ground_LIVE_pct": round(100 * g["LIVE"] / n, 2), "ground_OOF_pct": round(100 * g["OOF"] / n, 2), "ground_IFU_pct": round(100 * g["IFU"] / n, 2),
                "plugin_LIVE_pct": round(100 * p["LIVE"] / n, 2), "plugin_OOF_pct": round(100 * p["OOF"] / n, 2), "plugin_IFU_pct": round(100 * p["IFU"] / n, 2),
                "plugin_3s_despawn_GONE_pct": round(100 * p3["GONE"] / n, 2),
                "state_mismatch_ground_vs_plugin_pct": round(100 * mismatch / n, 2),
                "fov_at_arrival_agrees_with_expected_visible": f"{ag}/{len(agree)}",
                "max_abs_belief_eq5_minus_piecewise": round(max(abs(r["belief_eq5"] - r["belief_piecewise"]) for r in rows), 3),
            })
    tdir = EVID / "tables"
    keys = []
    for s in summary:
        for k in s:
            if k not in keys:
                keys.append(k)
    with (tdir / "t_ground_service_vs_plugin.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(summary)
    # per-tick timelines (heavy) + compact version for the figure
    with (HEAVY / "ground_service_timelines.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "flight_id", "t", "entity", "age", "fov_ground", "ev_last", "state_ground", "state_plugin",
                    "state_plugin_despawn3s", "belief_eq5", "belief_piecewise"])
        for (scen, fid), rows in all_rows.items():
            p3 = plugin_despawn(rows, CAL["plugin_DespawnAfterS_default"])
            for r, s3 in zip(rows, p3):
                w.writerow([scen, fid, r["t"], r["entity"], round(r["age"], 3), int(r["fov_ground"]), int(r["ev_last"]),
                            r["state_ground"], r["state_plugin"], s3, round(r["belief_eq5"], 4), round(r["belief_piecewise"], 4)])
    meta = {"inputs": {POSE_LOG.name: sha256(POSE_LOG), OBS_LOG.name: sha256(OBS_LOG),
                       "ground_calibration.json": sha256(Path(__file__).resolve().parent / "ground_calibration.json")},
            "n_pose_packets": {k: len(v) for k, v in poses.items()}}
    (tdir / "t_ground_service_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
