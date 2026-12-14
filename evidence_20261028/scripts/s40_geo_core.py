# -*- coding: utf-8 -*-
"""S40 (agent G) - shared geometry / association / statistics core for s41-s49.

Read-only with respect to the paper package. Imports common.py (agent-shared helpers, not
modified) and tools/geo_projector.py (authors' camera model, not modified).

What is new here (and why), relative to tools/run_multiflight_evaluation.py:
  * project_supports(): the inverse of GeoProjector.pixel_to_ray_ned, i.e. the GT support
    (base at terrain, top at terrain+h_top) projected into the portrait image with the same
    pinhole / mount / attitude convention (R_align^T R_mount^T R_nb^T). Verified numerically
    against pixel_to_ray_ned in self_test().
  * associate_reprojection(): identity association by REPROJECTION, not by nearest GT on the
    ground. A box is associated with support j iff the horizontal angular offset between the
    box centre column and the projected support axis is <= tau_h AND the vertical extent of the
    box overlaps the projected [top, base] extent of the support within tau_v. Thresholds are
    declared constants (TAU_H_DEG, TAU_V_DEG), fixed before looking at errors. If >1 support
    passes, the association is flagged 'ambiguous' and the lowest-score support is kept.
    Boxes with no passing support are UNASSOCIATED and are reported, never forced.
  * consolidate_tracks(): copy of the authors' blind 35 m online clustering
    (run_multiflight_evaluation.py:333-406), followed by a one-to-one Hungarian assignment of
    track medoids to supports with a declared 35 m gate (scipy linear_sum_assignment).
  * osm_gate(): lateral distance to an OpenStreetMap power-line polyline (independent GIS source).
  * cluster bootstrap helpers (seeded).
"""
from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EVID, FLIGHT_ORDER, FLIGHTS, FLIGHTS_CFG, HEAVY, PAPER, R_EARTH, REPRO,  # noqa: E402,F401
                    GeoProjector, dist_2d_m, load_gt, onboard_corridor_prior_gate, sha256)

G = HEAVY / "G"
TABLES = EVID / "tables"
FIGS = EVID / "figures"
SEED = 20261028

VFOV_DEG = 77.0
TAU_H_DEG = 3.0   # declared a priori: ~1 deg mount + ~1 deg attitude + ~1 deg sync/yaw-rate budget
TAU_V_DEG = 3.0
TRACK_GATE_M = 35.0  # authors' own consolidation gate, reused for the Hungarian track->support gate

# Mount declared by the authors per flight (run_multiflight_evaluation.py:432-490)
MOUNT_AUTHORS = {k: (v["mount"][0], v["mount"][1]) for k, v in FLIGHTS_CFG.items()}
DF_SYNC_AUTHORS = {k: int(v["df_sync"]) for k, v in FLIGHTS_CFG.items()}
MOUNT_INVERTED_LEGACY = (155.0, -37.0)  # authors' "A1" (run_multiflight_evaluation.py:441)
MOUNT_NOMINAL_FORWARD = (0.0, -30.0)    # realistic uncalibrated nominal: forward-looking, ~30 deg depression

GT = load_gt()
GT_BY_CORR = {c: [g for g in GT if g["corridor"] == c] for c in ("A", "B")}


# ----------------------------------------------------------------------------------------------
# trajectories
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def traj_arrays(fid: str) -> dict:
    import csv
    rows = list(csv.DictReader(FLIGHTS_CFG[fid]["traj"].open(encoding="utf-8")))
    a = {k: np.array([float(r[k]) for r in rows]) for k in ("t_rel_s", "t_unix", "lat", "lon", "alt_msl", "rel_alt", "roll", "pitch", "yaw")}
    meta = json.loads(FLIGHTS_CFG[fid]["traj"].with_suffix(".meta.json").read_text(encoding="utf-8"))
    a["fps"] = float(meta["fps"]); a["n"] = len(rows); a["meta"] = meta
    return a


def pose(fid: str, frame: int, dt_frames: int) -> dict:
    """Pose row used for video frame `frame` with a single per-flight offset dt_frames
    (authors' convention t_idx = fidx + df_sync, clamped; run_multiflight_evaluation.py:592)."""
    a = traj_arrays(fid)
    i = int(max(0, min(a["n"] - 1, frame + dt_frames)))
    return {k: float(a[k][i]) for k in ("t_rel_s", "lat", "lon", "alt_msl", "roll", "pitch", "yaw")} | {"idx": i}


# ----------------------------------------------------------------------------------------------
# camera model (same convention as tools/geo_projector.py)
# ----------------------------------------------------------------------------------------------
R_ALIGN = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _rz(d):
    r = math.radians(d); c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(d):
    r = math.radians(d); c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(d):
    r = math.radians(d); c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def cam_from_ned(p: dict, mount) -> np.ndarray:
    R_nb = _rz(p["yaw"]) @ _ry(p["pitch"]) @ _rx(p["roll"])
    R_m = _rz(mount[0]) @ _ry(mount[1]) @ _rx(0.0)
    return R_ALIGN.T @ R_m.T @ R_nb.T


def focal_px(H: int) -> float:
    return (H / 2.0) / math.tan(math.radians(VFOV_DEG) / 2.0)


def project_supports(p: dict, mount, supports, H=3840, W=2160):
    """Return list of dicts with base/top pixel of each support (None if behind camera)."""
    M = cam_from_ned(p, mount)
    f = focal_px(H); cx, cy = W / 2.0, H / 2.0
    out = []
    for g in supports:
        dn = math.radians(g["lat"] - p["lat"]) * R_EARTH
        de = math.radians(g["lon"] - p["lon"]) * R_EARTH * math.cos(math.radians(p["lat"]))
        res = {"id": g["id"], "range_h": math.hypot(dn, de)}
        for tag, h in (("base", 0.0), ("top", g["h_top_m"])):
            dd = p["alt_msl"] - g["terrain_msl"] - h
            c = M @ np.array([dn, de, dd])
            if c[2] <= 0.5:
                res[tag] = None
            else:
                res[tag] = (cx + f * c[0] / c[2], cy + f * c[1] / c[2])
        out.append(res)
    return out


def associate_reprojection(xyxy, proj, H=3840, tau_h=TAU_H_DEG, tau_v=TAU_V_DEG):
    """Identity association of one box with the projected supports (see module docstring)."""
    f = focal_px(H); px_per_deg = f * math.pi / 180.0
    x1, y1, x2, y2 = xyxy
    uc, vc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    cands = []
    for s in proj:
        if s["base"] is None or s["top"] is None:
            continue
        (ub, vb), (ut, vt) = s["base"], s["top"]
        lo, hi = min(vt, vb), max(vt, vb)
        # axis column at the box's vertical position (clamped to the projected segment)
        vq = min(max(vc, lo), hi)
        tt = 0.0 if abs(vb - vt) < 1e-6 else (vq - vt) / (vb - vt)
        u_axis = ut + tt * (ub - ut)
        dh = abs(uc - u_axis) / px_per_deg
        gap = max(0.0, lo - y2, y1 - hi) / px_per_deg
        score = math.hypot(dh, gap)
        cands.append((score, dh, gap, s["id"], s["range_h"]))
    cands.sort()
    passing = [c for c in cands if c[1] <= tau_h and c[2] <= tau_v]
    best_any = cands[0] if cands else None
    if not passing:
        return {"assoc_id": "", "assoc_score_deg": np.nan, "n_pass": 0,
                "nearest_proj_id": best_any[3] if best_any else "", "nearest_proj_score_deg": best_any[0] if best_any else np.nan,
                "ambiguous": False}
    b = passing[0]
    return {"assoc_id": b[3], "assoc_score_deg": b[0], "assoc_dh_deg": b[1], "assoc_gap_deg": b[2], "n_pass": len(passing),
            "nearest_proj_id": best_any[3], "nearest_proj_score_deg": best_any[0], "ambiguous": len(passing) > 1,
            "assoc_range_h_true": b[4]}


# ----------------------------------------------------------------------------------------------
# geolocation (copied rules; mount and dt are parameters)
# ----------------------------------------------------------------------------------------------
def box_type_rule(rule: str, detector: str, xyxy, H: int) -> str:
    """'authors' : YOLOE always full_box; LOFO full_box iff h/H > 0.16 (run_multiflight_evaluation.py:580-585).
    'hfrac'   : the h/H > 0.16 rule applied to BOTH detectors.
    'full'    : full_box (bottom edge = base contact) for BOTH detectors."""
    h = (xyxy[3] - xyxy[1]) / H
    if rule == "full":
        return "full_box"
    if rule == "hfrac" or (rule == "authors" and "YOLOE" not in detector):
        return "full_box" if h > 0.16 else "head_box"
    return "full_box"


def geolocate(xyxy, btype, p, mount, terrain_msl, h_top, H=3840, W=2160, stage="A4"):
    """stage 'A4': base-contact ray (full_box -> box bottom, z=0; head_box -> box centre, z=h_top)
       stage 'A3': box centre, z=0 (naive). Same horizon/range gate as the authors for both."""
    x1, y1, x2, y2 = xyxy
    u_c, v_c = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    if stage == "A4":
        v_use, h_eff = (y2, 0.0) if btype == "full_box" else (v_c, h_top)
        max_r = 220.0
    else:
        v_use, h_eff, max_r = v_c, 0.0, 280.0
    alt_agl = p["alt_msl"] - terrain_msl
    r = GeoProjector.pixel_to_ground_offset_m(
        v_use, u_c, image_height=H, image_width=W, drone_yaw_deg=p["yaw"], drone_pitch_deg=p["pitch"],
        drone_roll_deg=p["roll"], alt_agl_m=max(2.0, alt_agl - h_eff), camera_vfov_deg=VFOV_DEG,
        mount_roll_deg=0.0, mount_pitch_deg=mount[1], mount_yaw_deg=mount[0], max_range_m=max_r)
    if r is None:
        return None
    lat = p["lat"] + math.degrees(r["north_m"] / R_EARTH)
    lon = p["lon"] + math.degrees(r["east_m"] / (R_EARTH * math.cos(math.radians(p["lat"]))))
    gate_ok = (float(r["ray_down"]) >= 0.18) and (18.0 <= float(r["distance_m"]) <= 215.0)
    return {"lat": lat, "lon": lon, "d_h": float(r["distance_m"]), "ray_down": float(r["ray_down"]), "hr_gate": gate_ok}


def nearest_gt(lat, lon, corr):
    best = min(((dist_2d_m(lat, lon, g["lat"], g["lon"])[0], g["id"]) for g in GT_BY_CORR[corr]))
    return best[1], best[0]


def err_to(lat, lon, sid):
    g = next(x for x in GT if x["id"] == sid)
    return dist_2d_m(lat, lon, g["lat"], g["lon"])[0]


def r95_authors(d):
    return min(42.0, 15.0 + 0.13 * d)


# ----------------------------------------------------------------------------------------------
# independent GIS (OSM) gate
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def osm_lines(corr: str):
    p = G / "osm_parsed" / f"osm_power_{corr}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return [np.array(w["coords"], dtype=float) for w in d["ways"]] or None


def dist_to_polyline_m(lat, lon, coords: np.ndarray) -> float:
    lat0 = math.radians(lat)
    n = np.radians(coords[:, 0] - lat) * R_EARTH
    e = np.radians(coords[:, 1] - lon) * R_EARTH * math.cos(lat0)
    a = np.stack([n[:-1], e[:-1]], 1); b = np.stack([n[1:], e[1:]], 1)
    ab = b - a
    t = np.clip(-(a * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    q = a + t[:, None] * ab
    return float(np.min(np.hypot(q[:, 0], q[:, 1])))


def osm_gate(lat, lon, corr, width=36.0):
    """True/False if an OSM line exists for the corridor, None if OSM has no line there."""
    lines = osm_lines(corr)
    if not lines:
        return None
    return min(dist_to_polyline_m(lat, lon, c) for c in lines) <= width


# ----------------------------------------------------------------------------------------------
# track consolidation (authors' blind clustering) + Hungarian assignment
# ----------------------------------------------------------------------------------------------
def consolidate_tracks(obs: list[dict], gate_radius_m=35.0, min_obs=3):
    """obs: dicts with corridor, flight_id, frame, detector, lat, lon, r95. Copy of
    run_multiflight_evaluation.py:333-406 (clustering + weighted medoid), minus GT lookup."""
    tracks = {"A": [], "B": []}
    for o in sorted(obs, key=lambda r: (r["corridor"], r["flight_id"], r["frame"])):
        best, bd = None, float("inf")
        for trk in tracks[o["corridor"]]:
            tl = float(np.median([x["lat"] for x in trk])); tn = float(np.median([x["lon"] for x in trk]))
            d = dist_2d_m(o["lat"], o["lon"], tl, tn)[0]
            if d < bd:
                bd, best = d, trk
        if best is not None and bd <= gate_radius_m:
            best.append(o)
        else:
            tracks[o["corridor"]].append([o])
    out = []
    for corr, tl in tracks.items():
        for i, trk in enumerate(tl):
            if len(trk) < min_obs:
                continue
            seen = {}
            for x in trk:
                k = (x["flight_id"], x["frame"])
                if k not in seen or "YOLOE" in x["detector"]:
                    seen[k] = x
            ded = list(seen.values())
            w = np.array([1.0 / max(4.0, x["r95"]) ** 2 for x in ded]); w /= w.sum()
            lats = np.array([x["lat"] for x in ded]); lons = np.array([x["lon"] for x in ded])
            if len(ded) >= 5:
                cl = np.append(lats, [np.sum(w * lats), np.median(lats)]); cn = np.append(lons, [np.sum(w * lons), np.median(lons)])
                best_c, ml, mn = float("inf"), float(np.median(lats)), float(np.median(lons))
                for a, b in zip(cl, cn):
                    dn = np.radians(lats - a) * R_EARTH; de = np.radians(lons - b) * R_EARTH * math.cos(math.radians(a))
                    c = float(np.sum(w * np.hypot(dn, de)))
                    if c < best_c:
                        best_c, ml, mn = c, float(a), float(b)
            else:
                ml, mn = float(np.median(lats)), float(np.median(lons))
            out.append({"track_id": f"TRK_{corr}_{i + 1:02d}", "corridor": corr, "lat": ml, "lon": mn, "n_obs": len(trk),
                        "n_unique_frames": len(ded), "flights": sorted({x["flight_id"] for x in trk}), "members": trk})
    return out


def hungarian_tracks(tracks, gate_m=TRACK_GATE_M):
    from scipy.optimize import linear_sum_assignment
    res = []
    for corr in ("A", "B"):
        T = [t for t in tracks if t["corridor"] == corr]
        S = GT_BY_CORR[corr]
        if not T:
            continue
        C = np.array([[dist_2d_m(t["lat"], t["lon"], s["lat"], s["lon"])[0] for s in S] for t in T])
        Cg = np.where(C <= gate_m, C, 1e6)
        ri, ci = linear_sum_assignment(Cg)
        assigned = {r: c for r, c in zip(ri, ci) if Cg[r, c] < 1e6}
        for i, t in enumerate(T):
            nn = int(np.argmin(C[i]))
            res.append({**{k: v for k, v in t.items() if k != "members"},
                        "hungarian_support": S[assigned[i]]["id"] if i in assigned else "",
                        "hungarian_err_m": float(C[i, assigned[i]]) if i in assigned else np.nan,
                        "nearest_support": S[nn]["id"], "nearest_err_m": float(C[i, nn])})
    return res


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------
def cluster_boot_ci(values, clusters, stat=np.median, B=4000, seed=SEED, alpha=0.05):
    """Percentile CI resampling whole clusters (e.g. flight x support pass, or 5 s block)."""
    v = np.asarray(values, float); c = np.asarray(clusters)
    if len(v) == 0:
        return (np.nan, np.nan)
    keys = np.unique(c)
    idx = {k: np.where(c == k)[0] for k in keys}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        pick = rng.choice(keys, size=len(keys), replace=True)
        bs.append(stat(np.concatenate([v[idx[k]] for k in pick])))
    return (float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2))))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def self_test():
    """Round trip: pixel -> ground (GeoProjector) -> reprojection (ours) must return the pixel.
    Test pose and terrain height: site configuration, "s40_self_test"."""
    from common import SITE
    st = SITE["s40_self_test"]
    p = dict(st["pose"]); terr = float(st["terrain_msl"])
    mount = (24.0, -31.0)
    for (v, u) in ((2500.0, 900.0), (3300.0, 1500.0), (2100.0, 300.0)):
        r = GeoProjector.pixel_to_ground_offset_m(v, u, image_height=3840, image_width=2160, drone_yaw_deg=p["yaw"],
                                                  drone_pitch_deg=p["pitch"], drone_roll_deg=p["roll"], alt_agl_m=p["alt_msl"] - terr,
                                                  camera_vfov_deg=77.0, mount_roll_deg=0.0, mount_pitch_deg=mount[1],
                                                  mount_yaw_deg=mount[0], max_range_m=1e6)
        lat = p["lat"] + math.degrees(r["north_m"] / R_EARTH)
        lon = p["lon"] + math.degrees(r["east_m"] / (R_EARTH * math.cos(math.radians(p["lat"]))))
        pr = project_supports(p, mount, [{"id": "x", "lat": lat, "lon": lon, "terrain_msl": terr, "h_top_m": 10.0}])[0]
        assert abs(pr["base"][0] - u) < 0.5 and abs(pr["base"][1] - v) < 0.5, (pr, u, v)
    return True


if __name__ == "__main__":
    print("self_test", self_test())
