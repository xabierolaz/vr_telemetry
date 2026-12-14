# -*- coding: utf-8 -*-
"""S50 - F-06: real-time replay server for the UE plugin (PorceTelemetryComponent polls /api/ui/data).

Plays back what reaches the ground: the 20 Hz pose packets (unstripped_uav_pose_20hz_packets.jsonl)
and the 5 Hz obstacle datagrams (unstripped_lean_wire_packets.jsonl = authors' wire), or the dense
detector wire rebuilt by s5_ground_frustum_service.build_dense_wire. Packets are released in wall
time at their send time (t_unix - T_BASE for pose, t_rel_s for datagrams). An optional seeded
physical-time Gilbert-Elliott realisation drops packets exactly as the Python reference does
(s5_ground_frustum_service.main: TimeGE(-1, 400, p, T_B, default_rng(seed + flight index)),
applied to pose and datagram send times), so UE and reference traces are comparable tick by tick.

Payload served on GET /api/ui/data (format parsed by PorceTelemetryComponent.cpp):
  {"uav_pose": {lat, lon, alt_msl, yaw, pitch, roll, t_unix(rewritten to wall clock)},
   "obstacles": [last received datagram content per entity, plus freshness_known=true, stale=false,
                 measurement_age_s = replay_now - source time, source_timestamp_s rewritten to wall clock],
   "replay": {flight_id, scenario, t_rel_s, wall_unix}}
The plugin computes the age as (its monotonic now) - measurement_age_s - HTTP round trip, i.e. on the
wall clock, so all timestamps are rewritten: wall = wall_start + (t_rel - t_rel_start).

Control (used by the in-editor driver s52):
  GET /api/replay/start?flight=M_20_1RR&scenario=authors_wire_lossless   -> starts the clock now
  GET /api/replay/status
Each run logs every served response to local_data/evidence_20261028/U/serve_<scenario>_<flight>.jsonl
and its clock anchor to .../U/anchor_<scenario>_<flight>.json.
Usage: python s50_replay_server.py [--port 8080]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import HEAVY, TimeGE  # noqa: E402
import s5_ground_frustum_service as s5  # noqa: E402  (read-only reuse: log splitter, T_BASE, dense wire)

OUT = HEAVY / "U"
OUT.mkdir(parents=True, exist_ok=True)
SCENARIOS = {
    "authors_wire_lossless": ("authors", None),
    "authors_wire_GE_p15_TB1.03s_seed4242": ("authors", (0.15, 1.0286, 4242)),
    "dense_detector_wire_lossless": ("dense", None),
    "dense_detector_wire_GE_p15_TB1.03s_seed4242": ("dense", (0.15, 1.0286, 4242)),
}


def load_inputs():
    poses = s5.split_pose_log()
    obs = [json.loads(l) for l in s5.OBS_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    auth = {}
    for o in obs:
        auth.setdefault(o["flight_id"], []).append(o)
    return poses, {"authors": auth, "dense": None}


class Replay:
    def __init__(self, poses, wires):
        self.poses = poses; self.wires = wires; self.lock = threading.Lock(); self.run = None

    def start(self, fid, scen):
        kind, ch_args = SCENARIOS[scen]
        if kind == "dense" and self.wires["dense"] is None:
            self.wires["dense"] = s5.build_dense_wire(self.poses)
        wire = self.wires[kind].get(fid, [])
        poses = self.poses[fid]
        t_pose = np.array([p["t_unix"] - s5.T_BASE for p in poses]); t_obs = np.array([o["t_rel_s"] for o in wire])
        if ch_args:
            ch = TimeGE(-1.0, 400.0, ch_args[0], ch_args[1],
                        np.random.default_rng(ch_args[2] + s5.CAL["pose_log_flight_order"].index(fid)))
            lost_pose = ch.lost(t_pose); lost_obs = ch.lost(t_obs) if len(t_obs) else np.zeros(0, bool)
        else:
            lost_pose = np.zeros(len(poses), bool); lost_obs = np.zeros(len(wire), bool)
        events = [(t, 0, i) for i, t in enumerate(t_pose) if not lost_pose[i]] + \
                 [(t, 1, i) for i, t in enumerate(t_obs) if not lost_obs[i]]
        events.sort()
        with self.lock:
            if self.run and self.run.get("log"):
                self.run["log"].close()
            wall0 = time.time()
            self.run = dict(fid=fid, scen=scen, poses=poses, wire=wire, events=events, ev_i=0, t0=float(t_pose[0]),
                            t_end=float(t_pose[-1]), wall0=wall0, pose=None, table={}, n_served=0,
                            log=(OUT / f"serve_{scen}_{fid}.jsonl").open("w", encoding="utf-8"))
            anchor = {"flight_id": fid, "scenario": scen, "wall_unix_at_t0": wall0, "t_rel_start": float(t_pose[0]),
                      "t_rel_end": float(t_pose[-1]), "n_pose": len(poses), "n_pose_lost": int(lost_pose.sum()),
                      "n_datagrams": len(wire), "n_datagrams_lost": int(lost_obs.sum()), "T_BASE": s5.T_BASE}
            (OUT / f"anchor_{scen}_{fid}.json").write_text(json.dumps(anchor, indent=2), encoding="utf-8")
        return anchor

    def to_wall(self, r, t_rel):
        return r["wall0"] + (t_rel - r["t0"])

    def payload(self):
        with self.lock:
            r = self.run
            if r is None:
                return {"obstacles": []}
            wall = time.time()
            now = r["t0"] + (wall - r["wall0"])
            ev = r["events"]
            while r["ev_i"] < len(ev) and ev[r["ev_i"]][0] <= now:
                _, kind, i = ev[r["ev_i"]]
                if kind == 0:
                    r["pose"] = r["poses"][i]
                else:
                    for o in r["wire"][i]["obstacles"]:
                        r["table"][o["entity_id"]] = o
                r["ev_i"] += 1
            out = {"replay": {"flight_id": r["fid"], "scenario": r["scen"], "t_rel_s": round(now, 4), "wall_unix": wall,
                              "finished": now > r["t_end"]}}
            if r["pose"] is not None:
                p = r["pose"]
                out["uav_pose"] = {"lat": p["lat"], "lon": p["lon"], "alt_msl": p["alt_msl"], "yaw": p["yaw"],
                                   "pitch": p["pitch"], "roll": p["roll"],
                                   "t_unix": round(self.to_wall(r, p["t_unix"] - s5.T_BASE), 4),
                                   "t_rel_s": round(p["t_unix"] - s5.T_BASE, 4)}
            obs = []
            for eid, o in r["table"].items():
                src_rel = o["source_timestamp_s"] - s5.T_BASE
                q = dict(o)
                q["source_timestamp_s"] = round(self.to_wall(r, src_rel), 4)
                q["measurement_age_s"] = round(max(0.0, now - src_rel), 4)
                q["freshness_known"] = True
                q["stale"] = False
                q["clock_domain"] = "replay_wall"
                obs.append(q)
            out["obstacles"] = obs
            r["n_served"] += 1
            r["log"].write(json.dumps({"wall": wall, "t_rel": round(now, 4),
                                       "pose_t_rel": out.get("uav_pose", {}).get("t_rel_s"),
                                       "ents": {q["entity_id"]: [q["source_timestamp_s"], q["measurement_age_s"]] for q in obs}}) + "\n")
            r["log"].flush()
            return out

    def status(self):
        with self.lock:
            r = self.run
            if r is None:
                return {"running": False}
            now = r["t0"] + (time.time() - r["wall0"])
            return {"running": True, "flight_id": r["fid"], "scenario": r["scen"], "t_rel_s": now, "t_end": r["t_end"],
                    "finished": now > r["t_end"], "n_served": r["n_served"]}


def make_handler(rep):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            b = json.dumps(obj).encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            try:
                if u.path == "/api/ui/data":
                    self._send(rep.payload())
                elif u.path == "/api/replay/start":
                    self._send(rep.start(q["flight"][0], q["scenario"][0]))
                elif u.path == "/api/replay/status":
                    self._send(rep.status())
                else:
                    self._send({"error": "not found"}, 404)
            except Exception as e:  # noqa: BLE001
                self._send({"error": repr(e)}, 500)
    return H


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8080); a = ap.parse_args()
    poses, wires = load_inputs()
    rep = Replay(poses, wires)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(rep))
    print(f"replay server on 127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
