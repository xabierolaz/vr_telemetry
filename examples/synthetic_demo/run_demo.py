# -*- coding: utf-8 -*-
"""Synthetic end-to-end demo of the analysis chain of vrih_pipeline_b. THE OUTPUT IS NOT A RESULT OF THE PAPER.

It runs, on a made-up site and made-up flights (no FuVeX data of any kind), the package's own code:
  1. site, flights, detector  : synthetic (this file): surveyed supports from the example site configuration
                                (evidence_20261028/config/site_config.example.json), one pose per video frame at the
                                cadence of the real logs (58.49 Hz), and per-5-Hz-tick detector boxes drawn from a noise
                                and failure model (range-dependent P_D, false positives, box-bottom truncation, mount and
                                synchronisation errors of the ground calibration);
  2. perception feed          : s73.build_timelines_G (A4 base-contact geolocation with s40, horizon/range gate, primary
                                observation per tick, reprojection identity, true frustum Eq. 3);
  3. blind tracks and scoring : s83.load_blind -> s40.consolidate_tracks (35 m online consolidation, online medoid) and
                                s83.hungarian_two_stage (one-to-one Hungarian assignment within 35 m, scoring only);
                                s83.verify_against_s30 (blind simulator vs the s30 simulator, must be 0);
  4. channels                 : physical-time Gilbert-Elliott (common.TimeGE through s30.channel_T / s83.conditions:
                                C0 lossless, Ccal p = 0.058 / T_B = 2.39 s from tables/t_channel_calibration.json, C1
                                p = 0.15 / T_B = 1.03 s) and an LTE trace condition (Ccell): s99.CellTraceChannel replaying
                                windows of a DUCC-derived trace bank (data/ducc_lte_bank_extract.npz, CC BY-NC-SA 4.0),
                                through s110.twin_masks (twin) and s110.video_channel_factory (video), same realisation;
  5. display policies         : s84.run_all -> s83.sim_blind (hold-last, AoI timeouts 2/5/10/30 s, three-state rule
                                R = 1 and R = 2, Bernoulli, persistence, Epistemic-PD) and s83.score / per_rollout
                                (UNW, UNW_loss, NUIS, OOFA, DEL, ...), 50 CRN rollouts per condition;
  6. video (optional)         : a rendered 20 s, 720x1280, 30 fps clip of one synthetic flight (dark bars = supports on a
                                textured background), encoded with s21.enc_cmd (libx264, 500 kbps, 4 slices, GOP 30),
                                packetised (s21.packetize), lost on the SAME channels and decoded with libavcodec through
                                s22.rollout. The detector of the video arm is a dark-bar detector written here (the paper
                                uses YOLOE-26s-seg): it stands in for s21.detect so that recall can be computed.

Usage (from the repository root or from this folder):
    python examples/synthetic_demo/run_demo.py [--no-video] [--video-mc 8] [--seed 7]
Outputs: examples/synthetic_demo/output/ (summary.json, blind_tracks.csv, policies.csv, video.csv);
intermediates: examples/synthetic_demo/work/ (deleted and rebuilt at every run).
Outputs: summary.json (all headline numbers, noise model, versions), blind_tracks.csv (s83 track table: role, support,
position error), policies.csv (condition x policy, mean and t-based 95 % CI over the 50 rollouts, between-pass bootstrap
of UNW), video.csv (condition means over the video rollouts).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXAMPLE_CFG = REPO / "evidence_20261028" / "config" / "site_config.example.json"
os.environ["PB_SITE_CONFIG"] = str(EXAMPLE_CFG)          # never the private site, even on the authors' machine
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(REPO / "evidence_20261028" / "scripts"))

import numpy as np  # noqa: E402

import common  # noqa: E402

assert common.SITE_IS_EXAMPLE and Path(common.SITE_CONFIG_PATH) == EXAMPLE_CFG, "the demo must run on the synthetic site"
SITE = common.SITE
WORK = common.HEAVY.parent                                # examples/synthetic_demo/work
OUT = HERE / "output"
DUCC_EXTRACT = HERE / "data" / "ducc_lte_bank_extract.npz"

R_EARTH = common.R_EARTH
H_IMG, W_IMG = 3840, 2160                                 # portrait 4K frame of the real camera
FPS_TRAJ = 58.49336266467041                              # pose rows per second (one per video frame), as the real logs
STEP = 12                                                 # detector tick every 12 frames (~4.87 Hz), as s1
T_UNIX0 = 1.9e9                                           # synthetic clock origin

# ---------------------------------------------------------------- noise and failure model (synthetic)
PD_LOGIT = (1.2, -1.6)          # P_D(d) = logistic(a + b d/100): 0.70 at 20 m, 0.40 at 100 m, 0.12 at 200 m
LAMBDA_FP = 0.15                # false-positive boxes per tick (Poisson)
P_HEAD = 0.25                   # share of boxes that cover only the head of the support (bottom edge at
HEAD_FRAC = (0.15, 0.45)        #   U(HEAD_FRAC) x support height below its top); they are geolocated as if the bottom
                                #   edge touched the ground, i.e. too far away (the main error mode of the real feed)
TRUNC_MAX = 0.10                # full boxes: bottom edge U(0, TRUNC_MAX) x support height above the foot
SIG_BOTTOM_PX = 12.0            # extra Gaussian noise of the box bottom edge (pixels, 4K frame)
SIG_MOUNT_DEG = (2.0, 1.2)      # ground-calibration error of the mount (yaw, pitch), per flight
SIG_DT_FRAMES = 3.0             # ground-calibration error of the video/pose offset, per flight
ALT_BIAS_M = (10.0, 16.0)       # GNSS altitude error of the LOGGED pose, |bias| ~ U(ALT_BIAS_M), random sign, per flight:
                                #   boxes are drawn from the true pose, the twin geolocates with the logged one
WIDTH_M = {"A": 2.4, "B": 8.0}  # apparent width of a pole (cross-arm) / lattice tower

# flight plans: pass along the corridor axis with the line on the camera side
PLANS = {"SYN_A1": dict(direction=+1, offset_m=32.0, agl_m=45.0, speed=8.0, lead_m=120.0, tail_m=80.0),
         "SYN_A2": dict(direction=-1, offset_m=40.0, agl_m=50.0, speed=7.0, lead_m=100.0, tail_m=100.0),
         "SYN_B1": dict(direction=+1, offset_m=60.0, agl_m=70.0, speed=10.0, lead_m=150.0, tail_m=100.0)}


def log(*a):
    print(f"[{time.time() - T_START:6.1f} s]", *a, flush=True)


# ---------------------------------------------------------------- geometry helpers
def ne_of(lat0, lon0, lat, lon):
    return (math.radians(lat - lat0) * R_EARTH, math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0)))


def ll_of(lat0, lon0, n, e):
    return (lat0 + math.degrees(n / R_EARTH), lon0 + math.degrees(e / (R_EARTH * math.cos(math.radians(lat0)))))


def supports(corr):
    return [s for s in SITE["supports"] if s["corridor"] == corr]


# ---------------------------------------------------------------- 1. site, flights, detector
def write_site():
    common.FLIGHTS.mkdir(parents=True, exist_ok=True)
    with (common.FLIGHTS / "corridor_ground_truth.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "corridor", "lat", "lon", "terrain_msl", "h_top_m", "type", "notes"])
        w.writeheader(); w.writerows(SITE["supports"])


def make_trajectory(fid, rng):
    cfg = common.FLIGHTS_CFG[fid]; plan = PLANS[fid]; sup = supports(cfg["corridor"])
    lat0, lon0 = sup[0]["lat"], sup[0]["lon"]
    pts = np.array([ne_of(lat0, lon0, s["lat"], s["lon"]) for s in sup])
    a0, a1 = (pts[0], pts[-1]) if plan["direction"] > 0 else (pts[-1], pts[0])
    L = float(np.hypot(*(a1 - a0))); u = (a1 - a0) / L
    psi = math.degrees(math.atan2(u[1], u[0])) % 360.0
    right = np.array([-math.sin(math.radians(psi)), math.cos(math.radians(psi))])
    t_end = (plan["lead_m"] + L + plan["tail_m"]) / plan["speed"]
    n = int(t_end * FPS_TRAJ)
    t = np.arange(n) / FPS_TRAJ
    s = -plan["lead_m"] + plan["speed"] * t
    off = plan["offset_m"] + 3.0 * np.sin(2 * np.pi * t / 23.0)
    ne = a0[None, :] + s[:, None] * u[None, :] - off[:, None] * right[None, :]
    alt = cfg["terrain_msl"] + plan["agl_m"] + 1.5 * np.sin(2 * np.pi * t / 31.0)
    yaw = (psi + 2.5 * np.sin(2 * np.pi * t / 17.0) + rng.normal(0, 0.3, n)) % 360.0
    pitch = -3.5 + 1.2 * np.sin(2 * np.pi * t / 11.0) + rng.normal(0, 0.2, n)
    roll = 1.5 * np.sin(2 * np.pi * t / 13.0) + rng.normal(0, 0.2, n)
    rows = []
    for k in range(n):
        la, lo = ll_of(lat0, lon0, ne[k, 0], ne[k, 1])
        rows.append({"frame_idx": k, "t_rel_s": float(t[k]), "t_unix": T_UNIX0 + float(t[k]), "lat": la, "lon": lo,
                     "alt_msl": float(alt[k]), "rel_alt": float(alt[k] - cfg["terrain_msl"]), "roll": float(roll[k]),
                     "pitch": float(pitch[k]), "yaw": float(yaw[k])})
    with cfg["traj"].open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n_video = n - cfg["df_sync"]                            # video frame f <-> pose row f + df_sync (true offset)
    meta = {"synthetic": True, "fps": FPS_TRAJ, "frames": n_video, "width": W_IMG, "height": H_IMG, "rotation_deg": 270.0,
            "video_window_unix": [T_UNIX0, T_UNIX0 + float(t[-1])], "log_window_unix": [T_UNIX0, T_UNIX0 + float(t[-1])],
            "terrain_ref_msl": cfg["terrain_msl"], "rows_written": n, "plan": plan}
    cfg["traj"].with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return n, n_video


def pd_true(d):
    return 1.0 / (1.0 + math.exp(-(PD_LOGIT[0] + PD_LOGIT[1] * d / 100.0)))


def make_detections(rng):
    """dense_candidates_5hz.json in the format of s1 (one record per 5 Hz tick: H, W, pose_idx, candidates
    [model, conf, x1, y1, x2, y2, box_type]), plus the ground calibration G/calib/mount_calib.json (with errors)."""
    import s30_twin2_core as C
    import s40_geo_core as G40
    dense, calib = {}, {"synthetic": True, "dt_frames_gtfree": {}, "heldout_yaw_hz": {}}
    truth = {}
    for fid in common.FLIGHT_ORDER:
        cfg = common.FLIGHTS_CFG[fid]; corr = cfg["corridor"]; sup = supports(corr)
        n_rows, n_video = make_trajectory(fid, rng)
        bias = float(rng.uniform(*ALT_BIAS_M) * rng.choice([-1.0, 1.0]))
        traj = [dict(r, alt_msl=r["alt_msl"] - bias) for r in common.load_traj(fid)]   # true pose = logged - bias
        frames = list(range(0, n_video, STEP))
        rows = np.array([f + cfg["df_sync"] for f in frames])
        geo = C.cam_geometry(traj, rows, sup, cfg)                       # true pose, true mount
        V = C.vis_from_geom(geo, 0.0)
        fpx = G40.focal_px(H_IMG)
        recs, n_tp, n_fp = {}, 0, 0
        for si, fr in enumerate(frames):
            p = traj[rows[si]]
            proj = G40.project_supports(p, cfg["mount"][:2], sup, H_IMG, W_IMG)
            cands = []
            for j, pr in enumerate(proj):
                if not V[si, j] or pr["base"] is None or pr["top"] is None or rng.random() >= pd_true(geo["D2"][si, j]):
                    continue
                (ub, vb), (ut, vt) = pr["base"], pr["top"]
                hpx = vb - vt
                if hpx < 8.0:
                    continue
                wpx = max(8.0, fpx * WIDTH_M[corr] / float(geo["slant"][si, j]))
                xc = 0.5 * (ub + ut) + rng.normal(0, 0.05 * wpx)
                y1 = vt - 0.03 * hpx + rng.normal(0, 0.03 * hpx)
                if rng.random() < P_HEAD:
                    y2 = vt + rng.uniform(*HEAD_FRAC) * hpx + rng.normal(0, SIG_BOTTOM_PX)
                else:
                    y2 = vb - rng.uniform(0, TRUNC_MAX) * hpx + rng.normal(0, SIG_BOTTOM_PX)
                x1, x2 = xc - 0.5 * wpx - 0.5 * abs(ub - ut), xc + 0.5 * wpx + 0.5 * abs(ub - ut)
                x1, x2 = max(0.0, x1), min(float(W_IMG), x2); y1, y2 = max(0.0, y1), min(float(H_IMG), y2)
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                cands.append(box(rng, x1, y1, x2, y2)); n_tp += 1
            for _ in range(rng.poisson(LAMBDA_FP)):                           # false positives anywhere on the ground
                hh, ww = rng.uniform(120, 600), rng.uniform(40, 200)
                xc, yb = rng.uniform(ww / 2, W_IMG - ww / 2), rng.uniform(0.55 * H_IMG, 0.98 * H_IMG)
                cands.append(box(rng, xc - ww / 2, yb - hh, xc + ww / 2, yb, conf=(0.06, 0.35))); n_fp += 1
            rng.shuffle(cands)
            recs[str(fr)] = {"H": H_IMG, "W": W_IMG, "pose_idx": int(rows[si]), "candidates": cands}
        dense[fid] = recs
        dy, dp = rng.normal(0, SIG_MOUNT_DEG[0]), rng.normal(0, SIG_MOUNT_DEG[1])
        ddt = int(round(rng.normal(0, SIG_DT_FRAMES)))
        calib["heldout_yaw_hz"][fid] = {"mount_yaw": round(cfg["mount"][0] + dy, 2), "mount_pitch": round(cfg["mount"][1] + dp, 2)}
        calib["dt_frames_gtfree"][fid] = int(cfg["df_sync"] + ddt)
        truth[fid] = {"rows": n_rows, "video_frames": n_video, "ticks": len(frames), "true_boxes": n_tp, "false_positive_boxes": n_fp,
                      "tick_support_pairs_in_true_frustum": int(V.sum()), "mount_true": list(cfg["mount"][:2]),
                      "mount_calibrated": [calib["heldout_yaw_hz"][fid]["mount_yaw"], calib["heldout_yaw_hz"][fid]["mount_pitch"]],
                      "dt_true_frames": cfg["df_sync"], "dt_calibrated_frames": calib["dt_frames_gtfree"][fid],
                      "logged_altitude_bias_m": round(bias, 2)}
        log(f"{fid}: {n_rows} pose rows ({n_rows / FPS_TRAJ:.0f} s), {len(frames)} ticks, {int(V.sum())} tick x support pairs in view, "
            f"{n_tp} true boxes, {n_fp} false positives")
    common.HEAVY.mkdir(parents=True, exist_ok=True)
    (common.HEAVY / "dense_candidates_5hz.json").write_text(json.dumps(dense), encoding="utf-8")
    (common.HEAVY / "G" / "calib").mkdir(parents=True, exist_ok=True)
    (common.HEAVY / "G" / "calib" / "mount_calib.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")
    return truth


def box(rng, x1, y1, x2, y2, conf=(0.15, 0.85)):
    yoloe = rng.random() < 0.55
    name = "YOLOE-26s-seg (Zero-Shot)" if yoloe else "YOLOv11n-LOFO (Fold 1)"
    bt = "full_box" if (y2 - y1) / H_IMG > 0.16 else "head_box"
    return [name, float(rng.uniform(*conf)), float(x1), float(y1), float(x2), float(y2), bt]


# ---------------------------------------------------------------- 2-5. twin
def run_twin(n_mc_check=True):
    import pandas as pd
    import s30_twin2_core as C
    import s40_geo_core as G40
    import s83_twinB_core as B
    import s84_twinB_main as M84
    import s99_cell_trace_channel as S99
    import s110_cell_channels as CC
    TL, rows = B.load_blind("dt0", force=True, log=log)
    det = pd.read_csv(B.T4 / "feed_dt0" / "dense_G_detections.csv")
    prim = det[det.is_primary]
    ass = prim[prim.id_reproj_tau3.notna() & (prim.id_reproj_tau3 != "")]
    near = [min(common.dist_2d_m(r.lat, r.lon, g["lat"], g["lon"])[0] for g in G40.GT_BY_CORR[common.FLIGHTS_CFG[r.flight_id]["corridor"]])
            for r in prim.itertuples()]
    geo = {"primary_obs": int(len(prim)), "primary_obs_associated_by_reprojection": int(len(ass)),
           "err_assoc_median_m": float(ass.err_id_m.median()), "err_assoc_q25_m": float(ass.err_id_m.quantile(.25)),
           "err_assoc_q75_m": float(ass.err_id_m.quantile(.75)),
           "dist_primary_to_nearest_support_median_m": float(np.median(near)),
           "tracks": {k: sum(1 for r in rows if r["role"] == k) for k in ("assigned", "duplicate", "phantom")},
           "tracks_per_flight": {tl["fid"]: {"n": tl["n_tr"], "assigned": tl["role"].count("assigned"),
                                             "duplicate": tl["role"].count("duplicate"), "phantom": tl["role"].count("phantom")} for tl in TL},
           "ticks": int(sum(len(tl["t"]) for tl in TL))}
    log(f"feed: {geo['primary_obs']} primary observations, {geo['primary_obs_associated_by_reprojection']} associated; "
        f"geolocation error median {geo['err_assoc_median_m']:.1f} m (IQR {geo['err_assoc_q25_m']:.1f}-{geo['err_assoc_q75_m']:.1f}); "
        f"blind tracks {geo['tracks']}")
    with (OUT / "blind_tracks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    cal = B.calibration(log)
    verify = B.verify_against_s30(TL, cal, log) if n_mc_check else None
    TLs = B.support_feed_TL(TL)
    pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
    log(f"P_D of the blind support feed: global {PDg:.3f}")
    conds = B.conditions(TL, cal, ("C0", "Ccal", "C1"))
    # LTE trace condition: the DUCC-derived extract replaces the full bank; one pre-drawn window per flight and replicate
    S99.BANK = DUCC_EXTRACT; S99._BANK = None
    for i, tl in enumerate(TL):
        dur = float(tl["t"][-1]) + 1.0
        for r in range(C.N_MC):
            seed = 99000 + 1000 * i + r                                   # s99.seed_of(flight, r, "pooled") pattern
            CC._CACHE[(tl["fid"], r, "pooled", 0.0)] = S99.CellTraceChannel(0.0, dur, np.random.default_rng(seed), source="pooled")
    m_cell, pe_cell = CC.twin_masks(TL, "Ccell", C.N_MC)
    conds.append(("Ccell", pe_cell, float("nan"), m_cell))
    cfg = dict(C.BASE_CFG)
    res, _ = M84.run_all(TL, conds, cfg, pdp, PDg, log)
    lab_pass = np.array([f"{a}|{b}" for a, b in B.clusters(TL)])
    prow = []
    for lab, R_ in res.items():
        loss = float(np.mean([m[f][0].mean() for m in R_["masks"] for f in m]))
        for pol in C.POLICIES:
            row = {"synthetic_demo_not_paper_results": True, "condition": lab, "p_loss": R_["p"], "T_B_s": R_["TB"],
                   "datagram_loss_realised": round(loss, 5), "policy": pol, "label": C.POL_LABEL[pol]}
            for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "live_F_post"):
                c = C.ci_mean(R_["pr"][pol][k])
                row[k + "_mean"] = round(c["mean"], 3) if np.isfinite(c["mean"]) else ""
                row[k + "_ci95"] = f"[{c['lo']:.3f}, {c['hi']:.3f}]" if c["n"] > 1 and np.isfinite(c["mean"]) else ""
            pt, lo, hi, K = B.cluster_boot(R_["acc"][pol], "UNW_all", lab_pass)
            row["UNW_all_pass_boot95"] = f"[{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else ""
            prow.append(row)
    with (OUT / "policies.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prow[0])); w.writeheader(); w.writerows(prow)
    return TL, cal, geo, verify, PDg, prow


# ---------------------------------------------------------------- 6. video
def bar_detector(frames, top1=False):
    """Stand-in for s21.detect on the rendered clip: dark, tall connected components (BGR frames)."""
    import cv2
    out = []
    for fr in frames:
        g = cv2.cvtColor(np.asarray(fr), cv2.COLOR_BGR2GRAY)
        m = (g < 60).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
        bx = [[float(x), float(y), float(x + w), float(y + h)] for x, y, w, h, a in st[1:] if h >= 12 and a >= 40 and h >= 1.2 * w]
        if top1:
            out.append(max(bx, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if bx else None)
        else:
            out.append(bx)
    return out


def render_clip(fid, d, rng):
    """20 s, 30 fps, 720x1280 portrait clip seen from the TRUE pose and mount of `fid`: dark bars at the projected
    supports over a scrolling textured ground. Returns (ref.mp4 path, physical time of each frame)."""
    import cv2
    import s20_select_clips as S20
    import s30_twin2_core as C
    import s40_geo_core as G40
    cfg = common.FLIGHTS_CFG[fid]; sup = supports(cfg["corridor"]); traj = common.load_traj(fid)
    tr = np.array([r["t_rel_s"] for r in traj])
    # clip start: the 20 s window (step 1 s) with the most tick x support pairs in view
    best = (-1, 0.0)
    for t0 in np.arange(0.0, tr[-1] - S20.CLIP_LEN - 1.0, 1.0):
        rows = np.searchsorted(tr, t0 + np.arange(0, S20.NF, 15) / S20.FPS)
        v = int(C.vis_from_geom(C.cam_geometry(traj, rows, sup, cfg), 0.0).sum())
        best = max(best, (v, float(t0)))
    t0 = best[1]
    t_frame = t0 + np.arange(S20.NF) / S20.FPS
    rows = np.clip(np.searchsorted(tr, t_frame), 0, len(traj) - 1)
    tex = cv2.GaussianBlur(rng.uniform(90, 200, (3000, 900)).astype(np.float32), (0, 0), 6)
    tex = cv2.normalize(tex, None, 95, 205, cv2.NORM_MINMAX).astype(np.uint8)
    ff = shutil.which("ffmpeg")
    ref = d / "ref.mp4"
    enc = subprocess.Popen([ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "720x1280", "-r", "30", "-i", "-",
                            "-frames:v", str(S20.NF), "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p",
                            "-an", str(ref)], stdin=subprocess.PIPE)
    s = 1.0 / 3.0                                                         # 2160x3840 -> 720x1280
    for k in range(S20.NF):
        off = int(k * 6) % (tex.shape[0] - 1280)
        g = tex[off:off + 1280, 90:810]
        img = cv2.merge([g, (g * 0.95).astype(np.uint8), (g * 0.85).astype(np.uint8)])
        img[:180] = (235, 215, 190)                                       # sky band
        p = traj[rows[k]]
        for pr, sp in zip(G40.project_supports(p, cfg["mount"][:2], sup, H_IMG, W_IMG), sup):
            if pr["base"] is None or pr["top"] is None:
                continue
            (ub, vb), (ut, vt) = pr["base"], pr["top"]
            slant = max(1.0, math.hypot(pr["range_h"], p["alt_msl"] - sp["terrain_msl"]))
            wpx = max(2, int(round(s * G40.focal_px(H_IMG) * (0.5 if sp["corridor"] == "A" else 3.0) / slant)))
            a, b = (int(round(ub * s)), int(round(vb * s))), (int(round(ut * s)), int(round(vt * s)))
            if not (-200 < a[0] < 920 and -200 < b[1] < 1480):
                continue
            cv2.line(img, a, b, (28, 28, 28), wpx)
            arm = max(4, 3 * wpx)
            cv2.line(img, (b[0] - arm, b[1] + wpx), (b[0] + arm, b[1] + wpx), (28, 28, 28), max(1, wpx // 2))
        enc.stdin.write(np.ascontiguousarray(img).tobytes())
    enc.stdin.close(); enc.wait()
    if enc.returncode != 0:
        raise RuntimeError("ffmpeg failed to write the reference clip")
    return ref, t_frame, t0


def run_video(fid, cal, n_mc, rng):
    import s20_select_clips as S20
    import s21_encode as S21
    import s22_video_mc as S22
    import s110_cell_channels as CC
    try:
        S21.av.logging.set_level(S21.av.logging.PANIC)
    except Exception:  # noqa: BLE001
        pass
    d = S20.VDIR / "DEMO1"; d.mkdir(parents=True, exist_ok=True)
    ref, t_frame, t0 = render_clip(fid, d, rng)
    ff, ffver = S21.ffmpeg()
    out = d / "h264_500.h264"
    subprocess.run(S21.enc_cmd(ff, ref, "h264", 500, out), capture_output=True, check=True)
    st = S21.load_stream(out)
    bgr_ref, y_ref = S21.decode_file(ref)
    refY = np.stack([y_ref[i] for i in S21.SAMP]); ref_box = bar_detector([bgr_ref[i] for i in S21.SAMP], top1=True)
    del bgr_ref, y_ref
    dec = S21.AUDecoder(st)
    cy = d / "cleanY_h264_500.npy"
    cleanY = np.lib.format.open_memmap(cy, mode="w+", dtype=np.uint8, shape=(S20.NF,) + refY.shape[1:])
    clean_boxes = []
    for k in range(S20.NF):
        fr = dec.decode(k)
        cleanY[k] = S21.y_of(fr); clean_boxes.append(bar_detector([S21.bgr_of(fr)])[0])
    cleanY.flush(); del cleanY, dec
    S22.detect = bar_detector                                             # stand-in detector (see module docstring)
    ctx = {"clip": "DEMO1", "flight": fid, "config": "h264", "kbps": 500, "st": st, "fec": False,
           "pk": S21.packetize(st, t_frame, False), "clean_boxes": clean_boxes, "ref_box": ref_box,
           "pos_set": {si for si, b in enumerate(ref_box) if b is not None}, "refY": refY, "cleanY": np.load(cy, mmap_mode="r")}
    log(f"video: clip of {fid} from t = {t0:.0f} s, {len(ctx['pk']['t'])} RTP packets, {len(ctx['pos_set'])}/{len(S21.SAMP)} "
        f"sampled frames with a support in the reference")
    recs = []
    orig_channel = S22.channel
    for cond, p, tb, reps in (("C0", 0.0, 0.0, 1), ("Ccal", cal["p"], cal["TB"], n_mc), ("Ccell", CC.P_CODE["Ccell"], 0.0, n_mc)):
        S22.channel = CC.video_channel_factory("Ccell") if cond == "Ccell" else orig_channel
        for mc in range(reps):
            r = S22.rollout(ctx, p, tb, mc); r["condition"] = cond; recs.append(r)
        log(f"video {cond}: {reps} rollout(s) done")
    S22.channel = orig_channel
    keys = ("pkt_loss_realised", "slice_loss_pct", "frozen_pct", "corrupt30_pct", "psnr_vs_ref_db", "stale_new_pct",
            "recall_disp_pct", "recall_fresh_pct")
    vrows = []
    for cond in ("C0", "Ccal", "Ccell"):
        rr = [r for r in recs if r["condition"] == cond]
        vrows.append({"synthetic_demo_not_paper_results": True, "condition": cond, "config": "h264", "kbps": 500, "n_rollouts": len(rr),
                      **{k + "_mean": round(float(np.mean([r[k] for r in rr if r[k] is not None])), 3) for k in keys}})
    with (OUT / "video.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(vrows[0])); w.writeheader(); w.writerows(vrows)
    del ctx, recs
    import gc
    gc.collect()
    try:
        cy.unlink()                                                     # 550 MB of decoded luma; not needed after the run
    except OSError as ex:
        log(f"could not delete {cy.name} ({ex}); it is in the work folder, which the next run deletes")
    return {"clip_flight": fid, "clip_t0_s": t0, "ffmpeg": ffver, "rows": vrows}


def video_prerequisites():
    """'' if the video arm can run, else the reason (PyAV and opencv importable, ffmpeg with libx264 on PATH)."""
    try:
        import cv2  # noqa: F401
        import s21_encode  # noqa: F401  (imports PyAV; adds the authors' local PyAV folder to sys.path when it exists)
    except ImportError as ex:
        return f"Python package missing ({ex}); pip install av opencv-python-headless"
    ff = shutil.which("ffmpeg")
    if not ff:
        return "ffmpeg not found on PATH"
    enc = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "" if "libx264" in enc else "ffmpeg has no libx264 encoder"


# ---------------------------------------------------------------- main
def main():
    global T_START
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-video", action="store_true", help="skip the video arm (needs ffmpeg with libx264 and PyAV)")
    ap.add_argument("--video-mc", type=int, default=8, help="video rollouts per lossy condition (default 8)")
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--no-verify", action="store_true", help="skip s83.verify_against_s30")
    a = ap.parse_args()
    T_START = time.time()
    if WORK.exists():
        shutil.rmtree(WORK)
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob("*"):
        p.unlink()
    rng = np.random.default_rng(a.seed)
    log(f"site configuration: {common.SITE_CONFIG_PATH.relative_to(REPO)} (synthetic: {common.SITE_IS_EXAMPLE})")
    write_site()
    truth = make_detections(rng)
    TL, cal, geo, verify, PDg, prow = run_twin(not a.no_verify)
    video = None
    if not a.no_video:
        missing = video_prerequisites()
        if missing:
            log(f"video arm SKIPPED: {missing}")
            video = {"skipped": missing}
        else:
            video = run_video("SYN_A1", cal, a.video_mc, rng)
    summary = {
        "WARNING": "SYNTHETIC DEMO. Made-up site, flights and detector. These numbers are NOT results of the paper and must not "
                   "be compared with it; they only show that the chain runs end to end on the package's own code.",
        "seed": a.seed, "runtime_s": round(time.time() - T_START, 1),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "noise_model": {"PD_logit": PD_LOGIT, "lambda_fp_per_tick": LAMBDA_FP, "p_head_box": P_HEAD, "head_frac": HEAD_FRAC, "trunc_max": TRUNC_MAX,
                        "sigma_bottom_px": SIG_BOTTOM_PX, "sigma_mount_deg": SIG_MOUNT_DEG, "sigma_dt_frames": SIG_DT_FRAMES,
                        "logged_altitude_bias_abs_m": ALT_BIAS_M},
        "flights": truth, "perception_and_tracks": geo, "P_D_global_blind_support_feed": PDg,
        "verify_sim_blind_vs_s30_max_abs_diff": verify, "channel_calibration_used": {k: cal[k] for k in ("p", "TB")},
        "policies_csv": "policies.csv", "video": video}
    try:
        import scipy, pandas  # noqa: E401
        summary["environment"].update(scipy=scipy.__version__, pandas=pandas.__version__)
        if video:
            import cv2, s21_encode
            summary["environment"].update(opencv=cv2.__version__, pyav=s21_encode.av.__version__)
    except Exception:  # noqa: BLE001
        pass
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    sel = [r for r in prow if r["policy"] in ("HoldLast", "EpiR1", "AoI5", "EpiPD")]
    print("\nSYNTHETIC DEMO - NOT RESULTS OF THE PAPER")
    print(f"{'condition':10s} {'policy':10s} {'loss':>7s} {'UNW_all %':>10s} {'UNW_loss %':>10s} {'NUIS_F %':>9s} {'DEL %':>7s}")
    for r in sel:
        print(f"{r['condition']:10s} {r['policy']:10s} {r['datagram_loss_realised']:7.4f} {r['UNW_all_mean']!s:>10s} "
              f"{r['UNW_loss_mean']!s:>10s} {r['NUIS_F_mean']!s:>9s} {r['DEL_mean']!s:>7s}")
    if video:
        for r in video["rows"]:
            print(f"video {r['condition']:6s} frozen {r['frozen_pct_mean']:6.2f} %  stale>1s {r['stale_new_pct_mean']:6.2f} %  "
                  f"recall {r['recall_disp_pct_mean']:6.2f} %  fresh recall {r['recall_fresh_pct_mean']:6.2f} %")
    log(f"done; outputs in {OUT.relative_to(REPO)}")


T_START = time.time()
if __name__ == "__main__":
    main()
