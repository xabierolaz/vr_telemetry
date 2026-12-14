# -*- coding: utf-8 -*-
"""S43 (agent G) - camera-mount calibration: in-sample vs FLIGHT-HELD-OUT (F-10, F-31).

Objective (declared before evaluation): for every zero-shot YOLOE-26s-seg box of the dense 5 Hz
stream (s1; YOLOE is never trained on any of these flights, so no detector leakage) whose bottom
edge is inside the image, the residual is the angle between the box bottom-centre pixel and the
nearest REPROJECTED support base (s40.project_supports), truncated at 4 deg (robust to false
positives). Loss = mean truncated residual. Grid: mount yaw -10..60 deg, pitch -50..-15 deg,
0.25 deg steps. The pose for video frame f is row f + dt_frames, with dt_frames the
ground-truth-free estimate from s42 (one value per flight, used everywhere - F-32).

Calibrations written to G/calib/mount_calib.json:
  insample[f]  : fitted on flight f itself (what the authors did; optimistic).
  heldout[f]   : fitted on all OTHER flights with in-view supports (f never seen). For corridor B
                 (one flight, different payload) this is a cross-payload transfer from corridor A.
  heldout_corr[f]: other flights of the same corridor only (None for M_1_LiDAR+RGB: impossible).
  heldout_yaw_hz[f]: PRIMARY. Pitch = ground-truth-free horizon estimate of each flight (s44);
                 yaw fitted ONLY on the other flights' boxes (each with its own horizon pitch);
                 flight f never used. Cross-payload for corridor B (declared).
  joint_insample_dt[f]: in-sample mount AND dt (coordinate descent, dt in [-1.5, 2.5] s), to
                 compare the GT-tuned dt with the GT-free dt.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s40_geo_core import (FLIGHT_ORDER, FLIGHTS_CFG, G, GT_BY_CORR, HEAVY, R_ALIGN, R_EARTH, _ry, _rz, _rx,  # noqa: E402
                          focal_px, traj_arrays)

TRUNC = 4.0
YAWS = np.arange(-10.0, 60.0001, 0.25)
PITCHES = np.arange(-50.0, -14.9999, 0.25)


def gtfree_dt():
    return {f: json.loads((G / "sync" / f"sync_{f}.json").read_text())["dt_frames_gtfree"] for f in FLIGHT_ORDER}


def yoloe_boxes(fid):
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[fid]
    out = []
    for fr, rec in dense.items():
        for c in rec["candidates"]:
            if "YOLOE" in c[0] and c[5] < rec["H"] - 2:
                out.append((int(fr), c[2], c[3], c[4], c[5], rec["H"], rec["W"]))
    return out


def body_vectors(fid, boxes, dt_frames):
    """b[i, j] = R_nb(pose_i)^T * NED vector to support j base; plus target pixel (u, v)."""
    a = traj_arrays(fid)
    sup = GT_BY_CORR[FLIGHTS_CFG[fid]["corridor"]]
    B = np.zeros((len(boxes), len(sup), 3)); uv = np.zeros((len(boxes), 2))
    for i, (fr, x1, y1, x2, y2, H, W) in enumerate(boxes):
        k = int(max(0, min(a["n"] - 1, fr + dt_frames)))
        R_nb = _rz(a["yaw"][k]) @ _ry(a["pitch"][k]) @ _rx(a["roll"][k])
        for j, g in enumerate(sup):
            dn = math.radians(g["lat"] - a["lat"][k]) * R_EARTH
            de = math.radians(g["lon"] - a["lon"][k]) * R_EARTH * math.cos(math.radians(a["lat"][k]))
            dd = a["alt_msl"][k] - g["terrain_msl"]
            B[i, j] = R_nb.T @ np.array([dn, de, dd])
        uv[i] = (0.5 * (x1 + x2) - W / 2.0, y2 - H / 2.0)
    return B, uv


def loss_grid(sets, yaws=YAWS, pitches=PITCHES):
    """sets: list of (B, uv). Returns grid of mean truncated residual (deg) and n boxes."""
    f = focal_px(3840)
    L = np.zeros((len(yaws), len(pitches))); n = sum(len(s[1]) for s in sets)
    for iy, yw in enumerate(yaws):
        for ip, pt in enumerate(pitches):
            M = R_ALIGN.T @ (_rz(yw) @ _ry(pt)).T
            tot = 0.0
            for B, uv in sets:
                if len(uv) == 0:
                    continue
                c = B @ M.T
                z = c[..., 2]
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = f * c[..., 0] / z; v = f * c[..., 1] / z
                d = np.hypot(u - uv[:, None, 0], v - uv[:, None, 1]) / (f * math.pi / 180.0)
                d = np.where(z > 0.5, d, np.inf)
                tot += np.minimum(d.min(1), TRUNC).sum()
            L[iy, ip] = tot / max(n, 1)
    return L, n


def argmin(L):
    iy, ip = np.unravel_index(np.argmin(L), L.shape)
    return float(YAWS[iy]), float(PITCHES[ip]), float(L[iy, ip])


def fit(sets):
    L, n = loss_grid(sets)
    yw, pt, l = argmin(L)
    return {"mount_yaw": yw, "mount_pitch": pt, "loss_deg": l, "n_boxes": n}, L


def main():
    out = G / "calib"; out.mkdir(parents=True, exist_ok=True)
    dts = gtfree_dt()
    boxes = {f: yoloe_boxes(f) for f in FLIGHT_ORDER}
    sets = {f: body_vectors(f, boxes[f], dts[f]) for f in FLIGHT_ORDER}
    # flights with at least one box within TRUNC of a projected support under a generous search are informative;
    # we simply let the loss decide (M_20_1 boxes are all false positives -> constant TRUNC contribution).
    res = {"dt_frames_gtfree": dts, "trunc_deg": TRUNC, "grid": {"yaw": [YAWS[0], YAWS[-1], 0.25], "pitch": [PITCHES[0], PITCHES[-1], 0.25]},
           "n_yoloe_boxes": {f: len(boxes[f]) for f in FLIGHT_ORDER}, "insample": {}, "heldout": {}, "heldout_corr": {},
           "joint_insample_dt": {}, "authors": {f: list(FLIGHTS_CFG[f]["mount"][:2]) for f in FLIGHT_ORDER}}
    grids = {}
    for f in FLIGHT_ORDER:
        r, L = fit([sets[f]]); res["insample"][f] = r; grids[f"in_{f}"] = L
        others = [g for g in FLIGHT_ORDER if g != f]
        r, L = fit([sets[g] for g in others]); r["calibrated_on"] = others; res["heldout"][f] = r; grids[f"ho_{f}"] = L
        same = [g for g in others if FLIGHTS_CFG[g]["corridor"] == FLIGHTS_CFG[f]["corridor"]]
        if same:
            r, L = fit([sets[g] for g in same]); r["calibrated_on"] = same; res["heldout_corr"][f] = r
        else:
            res["heldout_corr"][f] = None
        # loss of the authors' mount under the same objective (for reference)
        La, _ = loss_grid([sets[f]], np.array([FLIGHTS_CFG[f]["mount"][0]]), np.array([FLIGHTS_CFG[f]["mount"][1]]))
        res["insample"][f]["loss_at_authors_mount_deg"] = float(La[0, 0])
        print(f, "in", res["insample"][f], "| ho", {k: res["heldout"][f][k] for k in ("mount_yaw", "mount_pitch", "loss_deg")})
    # PRIMARY: horizon pitch (GT-free) + held-out yaw
    hz = json.loads((G / "horizon" / "horizon_pitch.json").read_text())
    hpitch = {f: hz[f]["yaw_authors"]["mount_pitch_hat"] for f in FLIGHT_ORDER}
    res["horizon_pitch"] = hpitch
    res["heldout_yaw_hz"] = {}
    for f in FLIGHT_ORDER:
        others = [g for g in FLIGHT_ORDER if g != f and len(sets[g][1]) > 0]
        tot = np.zeros(len(YAWS)); n = 0
        for g in others:
            Lg, ng = loss_grid([sets[g]], YAWS, np.array([hpitch[g]]))
            tot += Lg[:, 0] * ng; n += ng
        same = [g for g in others if FLIGHTS_CFG[g]["corridor"] == FLIGHTS_CFG[f]["corridor"]]
        tot_s = np.zeros(len(YAWS)); n_s = 0
        for g in same:
            Lg, ng = loss_grid([sets[g]], YAWS, np.array([hpitch[g]]))
            tot_s += Lg[:, 0] * ng; n_s += ng
        yaw_all = float(YAWS[int(np.argmin(tot))])
        yaw_same = float(YAWS[int(np.argmin(tot_s))]) if n_s else None
        # primary: same-corridor (same payload) when available, else all other flights (cross-payload)
        prim = yaw_same if yaw_same is not None else yaw_all
        res["heldout_yaw_hz"][f] = {"mount_yaw": prim, "mount_pitch": hpitch[f], "yaw_from": same if yaw_same is not None else others,
                                    "yaw_all_others": yaw_all, "yaw_same_corridor": yaw_same, "n_boxes_yaw_fit": n_s if yaw_same is not None else n,
                                    "cross_payload": yaw_same is None}
        print(f, "heldout_yaw_hz", res["heldout_yaw_hz"][f])
    # joint in-sample (mount, dt) by coordinate descent, dt grid in frames
    for f in FLIGHT_ORDER:
        fps = traj_arrays(f)["fps"]
        dt = dts[f]; m = res["insample"][f]
        for _ in range(3):
            cand = list(range(int(-1.5 * fps), int(2.5 * fps) + 1, 2))
            best = (np.inf, dt)
            for d in cand:
                La, _ = loss_grid([body_vectors(f, boxes[f], d)], np.array([m["mount_yaw"]]), np.array([m["mount_pitch"]]))
                if La[0, 0] < best[0]:
                    best = (float(La[0, 0]), d)
            dt = best[1]
            m, _ = fit([body_vectors(f, boxes[f], dt)])
        res["joint_insample_dt"][f] = {**m, "dt_frames": dt, "dt_s": dt / fps}
        print(f, "joint", res["joint_insample_dt"][f])
    (out / "mount_calib.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(out / "loss_grids.npz", yaws=YAWS, pitches=PITCHES, **grids)


if __name__ == "__main__":
    main()
