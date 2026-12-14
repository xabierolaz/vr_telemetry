# -*- coding: utf-8 -*-
"""S131 (agent V4) - Shared library of the MATCHED common task (video vs twin). Imported by s132-s135; no side effects.

Matched design (fixed here before any V4 output was computed; the definitions are the same for both arms):
  Detector (both arms)   : the twin's onboard configuration of S1 (s1_dense_detector.py:76-77): YOLOv11n-LOFO (the
                           flight's fold, FLIGHTS_CFG[fid]['lofo'], conf 0.12) + YOLOE-26s-seg (conf 0.05), both at
                           imgsz = 1280, top-1 box of each. Primary observation = G's rule (s73): among the boxes that pass
                           the horizon/range gate after A4 base-contact geolocation (ray_down >= 0.18, 18-215 m), the
                           YOLOE box if any, else the LOFO box. Twin arm: the S1 candidates of every 5 Hz tick (4K frames,
                           on board). Video arm: the same two models and thresholds on the picture displayed at the ground.
  Detection rate         : 5 Hz in both arms (twin ticks; video: the displayed picture at every other sampled instant,
                           output frames 0, 6, 12, ...). The 10 Hz video detector is a sensitivity.
  Pose / geolocation     : G's GT-free sync (row f + dt_G), G's flight-held-out mount, A4 full-box contact ray, for the
                           twin tick's source frame and for the displayed picture's source frame (pose carried in band).
  Identity (2 modes)     : 'R3'/'R8' reprojection gate (s40.associate_reprojection, tau = 3 / 8 deg) of the primary box;
                           'B' blind tracks: s40.consolidate_tracks (35 m, min_obs = 1, arrival order) of the primary
                           observations of the window, scored by s83.hungarian_two_stage (35 m, tracks >= 3 members first)
                           -> assigned / duplicate (<= 35 m of a support) / phantom. Twin: consolidation on board over all
                           primary observations of the window (channel-independent, as T4). Video: consolidation at the
                           ground over the received pictures (distinct displayed frames, in display order), per rollout.
                           History: the 20 s window only, for BOTH arms (the video has no picture outside the window).
  Memory (2 modes)       : 'W0' current: the latest received observation (twin: latest delivered tick <= t; video: the
                           picture displayed at the latest detection instant <= t), shown only if it is <= 1 s old;
                           'W1' 1 s: every received observation with age <= 1 s (twin: s95c LIVE; video: s95c mem1s).
  Reference              : 200 instants per clip (output frames 0, 3, ..., 597); support j in view iff Eq. (3) with
                           delta = 0 deg (delta = 4 deg: sensitivity), G's synced pose and mount, support at mid-height.
  Per instant counts     : tp = supports in view shown; ov = supports out of view shown (real, not false alarms);
                           fa = shown items that correspond to no support (R: unassociated primary observations, one per
                           shown observation; B: phantom tracks); dup = surplus items of a support (B: >1 track);
                           shown = all items. Recall = sum tp / sum pairs; precision = sum(tp + ov) / sum shown;
                           F1 = 2PR/(P+R); net = (sum tp - sum fa) / sum pairs; fa_inst = share of instants with fa > 0.
Channels (CRN: the same realisation for both arms of one (clip, condition, replicate)):
  lossless; Ccal s20.channel(p = 0.0579, T_B = 2.3919); C1 s20.channel(0.15, 1.0286); Ctrace_shift s20.channel(-2, 0)
  (C2-uplink trace, circular shift); Ccell s110.cell(flight, mc, 'pooled') (DUCC LTE trace; clips of one flight share it).
"""
from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHTS, FLIGHTS_CFG, HEAVY, load_gt, load_traj  # noqa: E402
import s40_geo_core as G40  # noqa: E402

V4 = HEAVY / "V4"
TABLES = EVID / "tables"
NF = 600
SAMP = list(range(0, NF, 3))
TAU_S = 1.0
EPS = 1e-9
CONDS = {"lossless": (0.0, 0.0), "Ccal": (0.0579, 2.3919), "Ctrace_shift": (-2.0, 0.0), "Ccell": (-10.0, 0.0), "C1": (0.15, 1.0286)}
N_MC = 50
YOLOE_NAME = "YOLOE-26s-seg (Zero-Shot)"
CLASSES = ["power transmission tower", "electric pylon", "utility pole", "antenna tower"]


# ----------------------------------------------------------------------------------------------- clips
def clips(kind="all"):
    out = []
    if kind in ("all", "neutral"):
        for c in json.loads((TABLES / "t_v4_clips.json").read_text(encoding="utf-8"))["clips"]:
            d = V4 / "clips" / c["clip"]
            out.append(dict(c, kind="neutral", src_dir=d, out_dir=d))
    if kind in ("all", "secondary"):
        from s20_select_clips import VDIR, load_clips
        for c in load_clips():
            out.append(dict(c, corridor=FLIGHTS_CFG[c["flight"]]["corridor"], kind="secondary", src_dir=VDIR / c["clip"],
                            out_dir=V4 / "clips" / c["clip"]))
    return out


def clip(cid):
    return next(c for c in clips() if c["clip"] == cid)


def t_frame(c):
    return np.load(c["src_dir"] / "t_frame.npy")


def src_f(c):
    import s130_v4_select_clips as S130
    return S130.src_frames(S130.video_pts(c["flight"]), c["t0_video_s"])


def streams(c):
    """(config, kbps, conditions) of the video Monte Carlo of a clip."""
    allc = list(CONDS)
    if c["kind"] == "neutral":
        return [(cfg, k, allc if k == 500 else ["lossless", "Ccal"]) for k in (500, 250, 1000) for cfg in ("h264", "h265")]
    return [(cfg, 500, allc) for cfg in ("h264", "h265")]


def stream_path(c, cfg, kbps):
    return c["src_dir"] / f"{cfg}_{kbps}.{'h265' if cfg == 'h265' else 'h264'}"


# ----------------------------------------------------------------------------------------------- channels
class _NoLoss:
    p = 0.0

    def lost(self, t):
        return np.zeros(np.shape(t), bool)


def channel(cond, c, mc):
    if cond == "lossless":
        return _NoLoss()
    if cond == "Ccell":
        import s110_cell_channels as CC
        return CC.cell(c["flight"], mc, "pooled")
    from s20_select_clips import channel as ch20
    p, tb = CONDS[cond]
    return ch20(c["clip"], c["flight"], p, tb, mc)


def n_rep(cond):
    return 1 if cond == "lossless" else N_MC


# ----------------------------------------------------------------------------------------------- geometry
@lru_cache(maxsize=None)
def gcal():
    from s73_twinG_feed import g_calibration
    mount, dt, _ = g_calibration()
    return mount, dt


def supports(corr, h_top_B=None):
    g = [dict(x) for x in G40.GT_BY_CORR[corr]]
    if h_top_B is not None and corr == "B":
        for x in g:
            x["h_top_m"] = float(h_top_B)
    return g


def frustum(c, margin=0.0, dt_shift=0, h_top_B=None):
    import s130_v4_select_clips as S130
    h = h_top_B if c["corridor"] == "B" else None
    V, pids = S130.geometry(c["flight"], src_f(c)[SAMP], margin, dt_shift, h)
    return V, pids


@lru_cache(maxsize=200000)
def _proj(fid, frame, dt_shift, h_top_B, H, W):
    mount, dt = gcal()
    p = G40.pose(fid, int(frame), dt[fid] + int(dt_shift))
    return G40.project_supports(p, mount[fid], supports(FLIGHTS_CFG[fid]["corridor"], h_top_B), H, W)


def primary(fid, frame, cands, H, W, dt_shift=0):
    """G's primary observation (s73): A4 full-box geolocation, horizon/range gate, YOLOE preferred. None if no gated box."""
    if not cands:
        return None
    mount, dt = gcal()
    cfg = FLIGHTS_CFG[fid]
    p = G40.pose(fid, int(frame), dt[fid] + int(dt_shift))
    gated = []
    for cd in cands:
        xyxy = [float(v) for v in cd[2:6]]
        geo = G40.geolocate(xyxy, "full_box", p, mount[fid], cfg["terrain_msl"], cfg["h_top_m"], H, W, "A4")
        if geo is None or not geo["hr_gate"]:
            continue
        gated.append({"det": "YOLOE-26s-seg" if "YOLOE" in cd[0] else "YOLOv11n-LOFO", "conf": float(cd[1]), "xyxy": xyxy,
                      "lat": geo["lat"], "lon": geo["lon"], "d_h": geo["d_h"]})
    if not gated:
        return None
    ye = [x for x in gated if x["det"] == "YOLOE-26s-seg"]
    return ye[0] if ye else gated[0]


def assoc(fid, frame, xyxy, H, W, tau, dt_shift=0, h_top_B=None):
    a = G40.associate_reprojection(xyxy, _proj(fid, int(frame), int(dt_shift), h_top_B, H, W), H, tau, tau)
    return a["assoc_id"]


# ----------------------------------------------------------------------------------------------- blind tracks
def blind(obs, fid):
    """obs: list of (key, prim) in arrival order (prim from primary()). Returns ({key: track index}, role list, support-of
    list): s40.consolidate_tracks (35 m, min_obs 1) + s83.hungarian_two_stage; duplicate = unassigned track within 35 m of
    a support (assigned in excess to the nearest), phantom = farther than 35 m from every support."""
    import s83_twinB_core as B
    corr = FLIGHTS_CFG[fid]["corridor"]
    o = [{"corridor": corr, "flight_id": fid, "frame": i, "detector": pr["det"], "lat": pr["lat"], "lon": pr["lon"],
          "r95": G40.r95_authors(pr["d_h"]), "key": key} for i, (key, pr) in enumerate(obs)]
    if not o:
        return {}, [], []
    trk = G40.consolidate_tracks(o, gate_radius_m=35.0, min_obs=1)
    tracks = [{"lat": t["lat"], "lon": t["lon"], "n_obs": t["n_obs"]} for t in trk]
    sup = G40.GT_BY_CORR[corr]
    assign, D = B.hungarian_two_stage(tracks, sup)
    role, of = [], []
    for j in range(len(tracks)):
        if j in assign:
            role.append("assigned"); of.append(sup[assign[j]]["id"])
        else:
            k = int(np.argmin(D[j]))
            if D[j, k] <= 35.0:
                role.append("duplicate"); of.append(sup[k]["id"])
            else:
                role.append("phantom"); of.append("")
    key2t = {m["key"]: j for j, t in enumerate(trk) for m in t["members"]}
    return key2t, role, of


# ----------------------------------------------------------------------------------------------- scoring
def items_counts(shown_items, Vq_row, pids_idx):
    """shown_items: set of items ('S', support id) / ('F', obs key) / ('D', support id, track) ; returns tp, ov, fa, dup, n."""
    sup = {}
    fa = 0
    for it in shown_items:
        if it[0] == "F":
            fa += 1
        else:
            sup[it[1]] = sup.get(it[1], 0) + 1
    tp = sum(1 for s in sup if Vq_row[pids_idx[s]])
    ov = len(sup) - tp
    dup = sum(v - 1 for v in sup.values())
    return tp, ov, fa, dup, len(shown_items)


def shown_sets(avail_t, src_t, item_of, t_q, mem):
    """Per evaluation instant, the set of shown observation indices.
    avail_t[o]: time the observation became available at the ground (inf if never); src_t[o]: its source time (age
    reference); observations sorted by avail_t. mem: 'W0' (latest available, if <= 1 s old) or 'W1' (all available with
    age <= 1 s). Returns list (Q) of lists of observation indices."""
    out = []
    order = np.argsort(avail_t, kind="stable")
    at = np.asarray(avail_t)[order]
    for tq in t_q:
        n = int(np.searchsorted(at, tq + EPS, side="right"))
        if n == 0:
            out.append([]); continue
        if mem == "W0":
            o = order[n - 1]
            out.append([o] if tq - src_t[o] <= TAU_S + EPS else [])
        else:
            out.append([o for o in order[:n] if tq - src_t[o] <= TAU_S + EPS])
    return out


def score_instants(S, item_of, Vq, pids):
    """S: per instant list of shown observation indices; item_of: obs index -> item tuple or None (no primary).
    Returns dict of per-instant arrays (tp, ov, fa, dup, n) and the (Q, P) 'shown support' matrix."""
    pidx = {p: j for j, p in enumerate(pids)}
    Q, P = Vq.shape
    A = {k: np.zeros(Q, int) for k in ("tp", "ov", "fa", "dup", "n")}
    SH = np.zeros((Q, P), bool)
    for q in range(Q):
        its = {item_of[o] for o in S[q] if item_of[o] is not None}
        tp, ov, fa, dup, n = items_counts(its, Vq[q], pidx)
        A["tp"][q] = tp; A["ov"][q] = ov; A["fa"][q] = fa; A["dup"][q] = dup; A["n"][q] = n
        for it in its:
            if it[0] != "F":
                SH[q, pidx[it[1]]] = True
    return A, SH


def item_maps(obs_keys, prims, fid, H_of, W_of, frame_of, modes, dt_shift=0, h_top_B=None, key2t_role=None):
    """item per observation for every identity mode. prims[o]: primary dict or None. key2t_role: (key2t, role, of) of the
    blind consolidation (mode 'B'). Returns {mode: list of item tuples / None}."""
    out = {}
    for m in modes:
        it = []
        for o, (k, pr) in enumerate(zip(obs_keys, prims)):
            if pr is None:
                it.append(None); continue
            if m == "B":
                key2t, role, of = key2t_role
                j = key2t[k]
                it.append(("F", ("T", j)) if role[j] == "phantom" else ("S", of[j], j))
            else:
                tau = float(m[1:])
                sid = assoc(fid, frame_of[o], pr["xyxy"], H_of[o], W_of[o], tau, dt_shift, h_top_B)
                it.append(("S", sid) if sid else ("F", ("O", k)))
        out[m] = it
    return out


def stale_stats(SH, Vq, SH0=None):
    """Staleness of the shown semantic content (W1), s88 definitions on one arm: discovered = shown at some instant <= q
    of the window; m = in view & discovered; stale pair = m & not shown; none_live instant = any(m) & no m-support shown.
    Link-caused: the lossless counterpart (SH0, its own discovery) shows that support / some in-view support live."""
    disc = np.maximum.accumulate(SH, axis=0)
    m = Vq & disc
    stale = m & ~SH
    anym = m.any(1)
    none_live = anym & ~(m & SH).any(1)
    r = {"m_pairs": int(m.sum()), "stale_pairs": int(stale.sum()), "anym": anym, "none_live": none_live}
    if SH0 is not None:
        m0 = Vq & np.maximum.accumulate(SH0, axis=0)
        live0 = SH0 & m0
        r["stale_pairs_link"] = int((stale & live0).sum())
        r["none_live_link"] = none_live & live0.any(1)
    return r


# ----------------------------------------------------------------------------------------------- detectors (GPU)
class Detector:
    def __init__(self, fid):
        import torch
        from ultralytics import YOLO
        self.dev = 0 if torch.cuda.is_available() else "cpu"
        self.yoloe = YOLO(str(FLIGHTS / "yoloe-26s-seg.pt"), task="segment")
        self.yoloe.set_classes(CLASSES)
        self.lofo = YOLO(str(FLIGHTS_CFG[fid]["lofo"]))
        self.lofo_name = "YOLOv11n-LOFO (Fold 1)" if fid == "M_20_1RR" else "YOLOv11n-LOFO (Fold 2)"

    @staticmethod
    def _top1(r):
        if r.boxes is None or len(r.boxes) == 0:
            return None
        b = max(r.boxes, key=lambda x: float(x.conf))
        return float(b.conf), [float(v) for v in b.xyxy[0].tolist()]

    def matched(self, frames):
        """s1 configuration (batches of 16, imgsz 1280): list of candidate lists in the S1 format."""
        out = []
        for i in range(0, len(frames), 16):
            fb = frames[i:i + 16]
            r_l = self.lofo.predict(fb, verbose=False, conf=0.12, imgsz=1280, device=self.dev)
            r_e = self.yoloe.predict(fb, verbose=False, conf=0.05, imgsz=1280, device=self.dev)
            for rl, re in zip(r_l, r_e):
                c = []
                te = self._top1(re)
                if te:
                    c.append([YOLOE_NAME, te[0], *te[1], "full_box"])
                tl = self._top1(rl)
                if tl:
                    c.append([self.lofo_name, tl[0], *tl[1], "full_box"])
                out.append(c)
        return out

    def v3(self, frames):
        """agent V/V3 video configuration (s21.detect): YOLOE only, conf 0.06, imgsz 640, all boxes, batches of 32."""
        out = []
        for i in range(0, len(frames), 32):
            for r in self.yoloe.predict(frames[i:i + 32], verbose=False, conf=0.06, imgsz=640, device=self.dev):
                out.append([] if r.boxes is None or len(r.boxes) == 0 else [[float(v) for v in b.xyxy[0].tolist()] for b in r.boxes])
        return out


def fhash(bgr):
    import hashlib
    return hashlib.blake2b(np.ascontiguousarray(bgr).tobytes(), digest_size=16).hexdigest()
