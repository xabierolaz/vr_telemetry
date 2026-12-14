# -*- coding: utf-8 -*-
"""Shared, read-only helpers for the 2026-10-28 evidence package (vrih_pipeline_b).

Nothing here writes into the paper package. GeoProjector is imported read-only from
<paper>/tools/geo_projector.py. Logic copied from the authors' scripts is marked with the
source file and line numbers so it can be audited line by line.

Site-specific values (per-flight configuration, corridor gate, private input paths) are not in this
file: they are read from the site configuration, see tools/site_config.py. In order:
  $PB_SITE_CONFIG  ->  local_data/site_config.json (private, the real site)
                   ->  evidence_20261028/config/site_config.example.json (public, synthetic site).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[2]          # repository root
EVID = PAPER / "evidence_20261028"
REPRO = PAPER / "reproducibility"
sys.path.insert(0, str(PAPER / "tools"))
from geo_projector import GeoProjector  # noqa: E402  (read-only import)
import site_config as _site_config  # noqa: E402  (site configuration loader)

SITE = _site_config.load()
SITE_CONFIG_PATH = Path(SITE["_path"])
SITE_IS_EXAMPLE = SITE["_is_example"]
_P = lambda rel: _site_config.repo_path(rel)  # noqa: E731
HEAVY = _P(SITE["paths"]["heavy"])                   # private intermediate data (local_data/evidence_20261028)
FLIGHTS = _P(SITE["paths"]["flights"])               # trajectories, surveyed supports (reproducibility/flights)
LOCAL = _P(SITE["paths"]["local"])                   # raw logs and videos (local_data)

R_EARTH = 6371000.0

# Per-flight configuration (originally copied from tools/run_multiflight_evaluation.py:432-490 and
# tools/run_matched_degradation_benchmark.py:684-689); values in the site configuration, "flights".
FLIGHTS_CFG = {
    fid: dict(corridor=f["corridor"], traj=_P(f["traj"]), terrain_msl=float(f["terrain_msl"]), h_top_m=float(f["h_top_m"]),
              mount=tuple(float(x) for x in f["mount"]), df_sync=int(f["df_sync"]), video=_P(f["video"]), lofo=_P(f["lofo"]))
    for fid, f in SITE["flights"].items()
}
FLIGHT_ORDER = list(SITE["flight_order"])
_GATE = SITE["corridor_gate"]

# Frustum calibration used everywhere by the authors (run_matched_degradation_benchmark.py:724-731)
FRUSTUM_KW = dict(vfov_deg=77.0, aspect=2160.0 / 3840.0, d_min_m=18.0, d_max_m=215.0, margin_deg=4.0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_traj(fid: str) -> list[dict]:
    rows = list(csv.DictReader(FLIGHTS_CFG[fid]["traj"].open(encoding="utf-8")))
    out = []
    for r in rows:
        out.append({k: float(v) for k, v in r.items()})
    return out


def load_gt() -> list[dict]:
    rows = list(csv.DictReader((FLIGHTS / "corridor_ground_truth.csv").open(encoding="utf-8")))
    for r in rows:
        for k in ("lat", "lon", "terrain_msl", "h_top_m"):
            r[k] = float(r[k])
    return rows


def dist_2d_m(lat1, lon1, lat2, lon2):
    # tools/run_multiflight_evaluation.py:83-86
    dn = math.radians(lat2 - lat1) * R_EARTH
    de = math.radians(lon2 - lon1) * R_EARTH * math.cos(math.radians(lat1))
    return math.hypot(dn, de), dn, de


def onboard_corridor_prior_gate(lat_pred, lon_pred, corridor):
    # tools/run_multiflight_evaluation.py:308-330 (ROW end points, +/-36 m; site configuration, "corridor_gate")
    g = _GATE["A"] if corridor == "A" else _GATE["B"]
    lat0, lon0, lat1, lon1 = g["lat0"], g["lon0"], g["lat1"], g["lon1"]
    _, dn_p, de_p = dist_2d_m(lat0, lon0, lat_pred, lon_pred)
    seg_len, dn_s, de_s = dist_2d_m(lat0, lon0, lat1, lon1)
    t_proj = (dn_p * dn_s + de_p * de_s) / (seg_len * seg_len)
    if t_proj < -0.02 or t_proj > 1.02:
        return False
    return abs(dn_p * de_s - de_p * dn_s) / seg_len <= g["half_width_m"]


def frustum(pose: dict, terr_msl: float, mount, obs_lat, obs_lon, obs_h):
    """Eq. (3) via the authors' GeoProjector; pose dict has lat, lon, alt_msl, yaw, pitch, roll."""
    vis, _ = GeoProjector.frustum_visibility_3d(
        pose["lat"], pose["lon"], pose["alt_msl"] - terr_msl, pose["yaw"], pose["pitch"], pose["roll"],
        obs_lat, obs_lon, obs_h, mount_yaw_deg=mount[0], mount_pitch_deg=mount[1], mount_roll_deg=mount[2],
        **FRUSTUM_KW)
    return bool(vis)


def geolocate_a4(cand, H, W, pose, cfg):
    """A4 base-contact geolocation of one candidate box, copied from
    tools/run_multiflight_evaluation.py:571-603 + ROW gate :643-645. Returns dict or None (rejected)."""
    det_model, conf, x1, y1, x2, y2, btype = cand
    u_c = (x1 + x2) / 2.0
    v_c = (y1 + y2) / 2.0
    if btype == "full_box":
        v_use, h_eff = y2, 0.0
    else:
        v_use, h_eff = v_c, cfg["h_top_m"]
    alt_agl = pose["alt_msl"] - cfg["terrain_msl"]
    p = GeoProjector.pixel_to_ground_offset_m(
        v_use, u_c, image_height=H, image_width=W,
        drone_yaw_deg=pose["yaw"], drone_pitch_deg=pose["pitch"], drone_roll_deg=pose["roll"],
        alt_agl_m=max(2.0, alt_agl - h_eff), camera_vfov_deg=77.0,
        mount_roll_deg=0.0, mount_pitch_deg=cfg["mount"][1], mount_yaw_deg=cfg["mount"][0], max_range_m=220.0)
    if p is None:
        return {"rejected": "horizon_or_range"}
    slant = float(p["distance_m"])
    if float(p["ray_down"]) < 0.18 or slant < 18.0 or slant > 215.0:
        return {"rejected": "horizon_or_range"}
    lat4 = pose["lat"] + math.degrees(p["north_m"] / R_EARTH)
    lon4 = pose["lon"] + math.degrees(p["east_m"] / (R_EARTH * math.cos(math.radians(pose["lat"]))))
    if not onboard_corridor_prior_gate(lat4, lon4, cfg["corridor"]):
        return {"rejected": "row_gate", "lat": lat4, "lon": lon4, "slant": slant}
    return {"rejected": "", "lat": lat4, "lon": lon4, "slant": slant,
            "r95": round(min(42.0, 15.0 + 0.13 * slant), 2),
            "detector": "YOLOE-26s-seg" if "YOLOE" in det_model else "YOLOv11n-LOFO",
            "conf": float(conf), "box_type": btype, "xyxy": [x1, y1, x2, y2]}


# ----------------------------------------------------------------------------------------------
# Gilbert-Elliott channels
# ----------------------------------------------------------------------------------------------
def ge_mask_authors(n_packets, p_loss, mean_burst_len, rng):
    """Verbatim copy of tools/run_matched_degradation_benchmark.py:59-83 (per-packet GE)."""
    if p_loss <= 0.0:
        return np.zeros(n_packets, dtype=bool)
    if p_loss >= 1.0:
        return np.ones(n_packets, dtype=bool)
    if mean_burst_len <= 1.01:
        return rng.random(n_packets) < p_loss
    q = 1.0 / float(mean_burst_len)
    p = min(0.99, q * float(p_loss) / max(1e-6, 1.0 - float(p_loss)))
    mask = np.zeros(n_packets, dtype=bool)
    state = 1 if rng.random() < p_loss else 0
    u = rng.random(n_packets)
    for i in range(n_packets):
        if state == 0:
            if u[i] < p:
                state = 1
        else:
            if u[i] < q:
                state = 0
        mask[i] = (state == 1)
    return mask


class TimeGE:
    """Continuous-time two-state Gilbert-Elliott channel defined in PHYSICAL time.

    Bad-state sojourns ~ Exp(mean T_B seconds); Good sojourns ~ Exp(mean T_G) with
    T_G = T_B (1-p)/p so that the stationary loss probability is p. A packet sent at time t is
    lost iff the chain is in Bad at t. One realization is shared by every stream (video RTP,
    20 Hz pose, 5 Hz obstacle datagrams, R=2 copies), indexed by send timestamp.
    """

    def __init__(self, t0, t1, p_loss, T_B, rng):
        self.p = p_loss
        if p_loss <= 0:
            self.edges = np.array([t0, t1]); self.bad = np.array([False]); return
        T_G = T_B * (1.0 - p_loss) / p_loss
        t = t0
        state = rng.random() < p_loss  # stationary start
        edges = [t0]; states = []
        while t < t1:
            dur = rng.exponential(T_B if state else T_G)
            states.append(state)
            t += dur
            edges.append(min(t, t1))
            state = not state
        self.edges = np.asarray(edges); self.bad = np.asarray(states, dtype=bool)

    def lost(self, times):
        times = np.asarray(times, dtype=float)
        if self.p <= 0:
            return np.zeros(times.shape, dtype=bool)
        idx = np.searchsorted(self.edges, times, side="right") - 1
        idx = np.clip(idx, 0, len(self.bad) - 1)
        return self.bad[idx]

    def bursts(self):
        """List of (start, end) Bad intervals."""
        return [(self.edges[i], self.edges[i + 1]) for i in range(len(self.bad)) if self.bad[i]]
