# -*- coding: utf-8 -*-
"""S44 (agent G) - Ground-truth-free camera-mount PITCH from the visible horizon (F-10, F-31).

Why: s43's in-sample box-to-support fit is ambiguous along the line of collinear poles (a pitch
change slides P1 onto P2). The visible sky/terrain boundary gives the camera depression angle
without any support coordinate. For frames where the top of the (upright portrait) image is sky,
the sky/ground boundary row is found per column (blue-sky colour mask, first non-sky row), a
line is fitted, and its row at the centre column v_obs is compared with the row where the
camera ray at u = W/2 becomes horizontal (down component = 0) for a candidate mount pitch,
given the logged attitude at row f + dt_gtfree (s42). Mount yaw is fixed at the s43/authors
value (its influence on the horizon row is second order, checked by reporting both).
Bias, declared: the visible boundary is the skyline of distant terrain, ABOVE the geometric
horizon (hills ~0.5-1.5 deg at 10-20 km), so the estimated depression is biased by that amount.

Usage: PY s44_horizon_pitch.py      (ffmpeg NVDEC decode at 1/8, every 6th frame). Run after s42, before s43.
Output: G/horizon/horizon_<fid>.csv, G/horizon/horizon_pitch.json, tables/t_geo_horizon_pitch.csv
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s40_geo_core import FLIGHT_ORDER, FLIGHTS_CFG, G, R_ALIGN, TABLES, _rx, _ry, _rz, focal_px, traj_arrays  # noqa: E402
from common import SITE  # noqa: E402  (site configuration: the skyline notes name places)

OUT = G / "horizon"
S = 8
STEP = 6


def frames(path):
    w, h = 3840 // S, 2160 // S
    cmd = ["ffmpeg", "-v", "fatal", "-noautorotate", "-hwaccel", "cuda", "-i", str(path), "-fps_mode", "passthrough",
           "-vf", f"select=not(mod(n\\,{STEP})),scale={w}:{h}:flags=area", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h * 3; k = 0
    while True:
        buf = pr.stdout.read(n)
        if len(buf) < n:
            break
        yield k * STEP, np.rot90(np.frombuffer(buf, np.uint8).reshape(h, w, 3), k=1)
        k += 1
    pr.wait()


def horizon_row(img):
    """Return (v_center_fullres, n_cols_valid, rms_px) or None. img: portrait RGB at 1/S."""
    f = img.astype(np.float32)
    R, Gc, B = f[..., 0], f[..., 1], f[..., 2]
    sky = (B > 120) & (B >= Gc - 5) & (B > R + 8)
    H, W = sky.shape
    if sky[:6].mean() < 0.85:  # top of image must be sky
        return None
    rows = []
    for c in range(W):
        col = sky[:, c]
        nz = np.where(~col)[0]
        if len(nz) == 0 or nz[0] < 4 or nz[0] > H * 0.75:
            rows.append(np.nan); continue
        rows.append(nz[0])
    rows = np.array(rows, float)
    ok = np.isfinite(rows)
    if ok.mean() < 0.6:
        return None
    x = np.arange(W)[ok]; y = rows[ok]
    a, b = np.polyfit(x, y, 1)
    res = y - (a * x + b)
    keep = np.abs(res) < 3 * max(1.0, np.median(np.abs(res)))
    a, b = np.polyfit(x[keep], y[keep], 1)
    rms = float(np.sqrt(np.mean((y[keep] - (a * x[keep] + b)) ** 2)))
    vc = (a * (W / 2.0) + b + 0.5) * S
    return float(vc), int(keep.sum()), rms * S


def predicted_row(roll, pitch, yaw, m_yaw, m_pitch, H=3840):
    """Row v at the centre column where the camera ray is horizontal (down = 0)."""
    f = focal_px(H)
    M = (_rz(yaw) @ _ry(pitch) @ _rx(roll)) @ (_rz(m_yaw) @ _ry(m_pitch)) @ R_ALIGN
    # ray_cam = [0, y, 1] ; down = M[2,1]*y + M[2,2] = 0
    if abs(M[2, 1]) < 1e-9:
        return np.nan
    y = -M[2, 2] / M[2, 1]
    return H / 2.0 + f * y


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dts = {f: json.loads((G / "sync" / f"sync_{f}.json").read_text())["dt_frames_gtfree"] for f in FLIGHT_ORDER}
    summary = {}
    for fid in FLIGHT_ORDER:
        a = traj_arrays(fid)
        rows = []
        for fr, img in frames(FLIGHTS_CFG[fid]["video"]):
            r = horizon_row(img)
            if r is None or r[2] > 25:
                continue
            k = int(max(0, min(a["n"] - 1, fr + dts[fid])))
            rows.append({"frame": fr, "v_obs": r[0], "n_cols": r[1], "rms_px": r[2], "roll": a["roll"][k], "pitch": a["pitch"][k], "yaw": a["yaw"][k]})
        with (OUT / f"horizon_{fid}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["frame", "v_obs", "n_cols", "rms_px", "roll", "pitch", "yaw"]); w.writeheader(); w.writerows(rows)
        res = {"n_frames_with_horizon": len(rows)}
        if len(rows) >= 10:
            grid = np.arange(-45.0, -15.0, 0.05)
            for tag, myaw in (("yaw_authors", FLIGHTS_CFG[fid]["mount"][0]), ("yaw_0", 0.0), ("yaw_35", 35.0)):
                med = []
                for mp in grid:
                    pr = np.array([predicted_row(r["roll"], r["pitch"], r["yaw"], myaw, mp) for r in rows])
                    med.append(np.median(np.abs(pr - np.array([r["v_obs"] for r in rows]))))
                med = np.array(med); i = int(np.argmin(med))
                # bootstrap over 5 s blocks of frames
                rng = np.random.default_rng(7)
                blk = np.array([r["frame"] // int(5 * a["fps"]) for r in rows]); ub = np.unique(blk)
                vo = np.array([r["v_obs"] for r in rows])
                P = np.array([[predicted_row(r["roll"], r["pitch"], r["yaw"], myaw, mp) for r in rows] for mp in grid[max(0, i - 120):i + 120]])
                gsub = grid[max(0, i - 120):i + 120]
                bs = []
                for _ in range(300):
                    pick = rng.choice(ub, len(ub)); idx = np.concatenate([np.where(blk == b)[0] for b in pick])
                    bs.append(gsub[int(np.argmin(np.median(np.abs(P[:, idx] - vo[idx]), axis=1)))])
                res[tag] = {"mount_yaw": myaw, "mount_pitch_hat": float(grid[i]), "median_abs_resid_px": float(med[i]),
                            "boot95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_blocks": int(len(ub))}
        summary[fid] = res
        print(fid, json.dumps(res))
    (OUT / "horizon_pitch.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (TABLES / "t_geo_horizon_pitch.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["flight_id", "n_frames_with_horizon", "mount_yaw_used", "mount_pitch_horizon", "boot95_lo", "boot95_hi",
                    "median_abs_resid_px", "mount_pitch_authors", "skyline_note"])
        for fid in FLIGHT_ORDER:
            r = summary[fid]; t = r.get("yaw_authors")
            w.writerow([fid, r["n_frames_with_horizon"], t and t["mount_yaw"], t and t["mount_pitch_hat"], t and t["boot95"][0],
                        t and t["boot95"][1], t and t["median_abs_resid_px"], FLIGHTS_CFG[fid]["mount"][1],
                        SITE["notes"]["s44_skyline_corridor_B"]
                        if FLIGHTS_CFG[fid]["corridor"] == "B" else SITE["notes"]["s44_skyline_other"]])


if __name__ == "__main__":
    main()
