# -*- coding: utf-8 -*-
"""S83 (agent T4) - Core library of the twin with BLIND TRACK IDENTITY ('pistas ciegas'); used by s84-s89.

Why. In dense_G (agent T3, s73) the twin decided which proxy a detection updates by REPROJECTING THE SURVEYED SUPPORTS
into the image (s40.associate_reprojection, tau_id = 3 deg). That uses the ground-truth inventory of the evaluated
flight at run time (reviewers REVB-04, REVC-04, REVD-04). Here the twin only uses what a deployed system would have.

Identity model (fixed before running anything that produces a twin metric):
  * Input stream: every PRIMARY detection of dense_G that passes the authors' horizon/range gate (ray_down >= 0.18,
    18-215 m), NO geofence, associated or not (611 ticks; the reprojection label is NOT read by the twin).
    Geolocation, mount, dt_sync, clock and true frustum are exactly G's / T3's (s73.build_timelines_G, unmodified,
    re-run through a monkeypatched calibration for the dt_sync variants of s87).
  * Blind online consolidation ON BOARD, per flight, in time order, with G's rule (s40.consolidate_tracks: an
    observation joins the existing track whose median position is nearest if it is within 35 m, otherwise opens a new
    track; min_obs = 1, so a track exists from its first detection). The consolidation runs before the link, so it
    does not depend on the channel; each datagram carries the track id and the CURRENT track position, i.e. the
    medoid rule of s40.consolidate_tracks (weighted medoid if >= 5 members, else median) applied to the members
    received by the track so far ('online medoid'; checked to equal s40's final medoid after the last member).
  * Each track is one twin entity. The ground side keeps, per entity, the position of the newest DELIVERED datagram
    and the newest delivered pose; the ground-side frustum (Eq. 3, margin delta) is evaluated on that position (at
    the corridor's mid-support height, as in s75) with that pose. The detection-probability model of Epistemic-PD
    is evaluated at the 2D range of that position.
  * Ground truth is used ONLY TO SCORE: one-to-one Hungarian assignment (scipy linear_sum_assignment, s40 rule) of the
    flight's tracks (final medoid of the lossless, i.e. on-board, track) to the surveyed supports of the corridor
    within 35 m; computed once and kept fixed for every rollout and policy. Tracks with fewer than MIN_OBS_SCORE = 3
    members enter the Hungarian only for supports left unassigned by the tracks with >= 3 members (two-stage
    assignment, declared a priori so that a one-detection track cannot take the support of a 60-detection track).
      - DUPLICATE: a track left unassigned by the Hungarian whose final medoid lies within 35 m of a surveyed support:
        it is assigned 'in excess' to its nearest support (a support displayed more than once);
      - PHANTOM: a track farther than 35 m from every surveyed support;
      - a support is scored with the detections of ALL its tracks (Hungarian track + duplicates): at every tick it is
        represented by the member track with the newest delivered detection (ties -> Hungarian track), whose state,
        age and ground frustum are the support's; the other displayed members are surplus 'duplicate' proxies;
      - support with no track: never discovered (ABSENT; still counts in the denominators).
  * Per-support metrics: exactly the definitions of s30.metrics (UNW, UNW_loss, NUIS, OOFA, DEL, AoII, live
    confirmation, episodes) on the support x 5 Hz tick domain within 215 m of the 13 surveyed supports, reference =
    true frustum on the synced pose and surveyed position. The lossless counterfactual is the same policy with the
    same feed on a perfect link. tau_id plays no role in the twin any more; reprojection remains only in G's
    geolocation scoring (not touched here).
P_D model: Epistemic-PD's logistic P_D(d) is fitted leaving the evaluated flight out, and the Bernoulli/persistence
scalar P_D on all flights (as in s30), both on the support feed DEFINED BY THE SCORING (detections of the assigned
track inside the true frustum after discovery): calibration data of other flights, never of the evaluated one for
Epistemic-PD.

Main API: build_feed(tag, shift_frames) -> list of flight timelines with tracks;  sim_blind(...) ;  score(...)
Intermediates: local_data/evidence_20261028/T4/feed_<tag>/ (s73 outputs re-generated there), T4/tracks_<tag>.pkl.
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import s30_twin2_core as C  # noqa: E402
import s40_geo_core as G40  # noqa: E402
import s73_twinG_feed as T3F  # noqa: E402
from common import EVID, FLIGHT_ORDER, FLIGHTS_CFG, HEAVY, dist_2d_m, load_traj, sha256  # noqa: E402

T4 = HEAVY / "T4"
TABLES = EVID / "tables"
FIGS = EVID / "figures"
GATE = 35.0
MIN_OBS_SCORE = 3
LIVE, RET, WARN, DROP, PEND, ABSENT = C.LIVE, C.RET, C.WARN, C.DROP, C.PEND, C.ABSENT
POLICIES = C.POLICIES
DT = C.DT
_ORIG_T3 = (T3F.T3, T3F.CACHE, T3F.g_calibration)


# ----------------------------------------------------------------------------------------------
# Feed: s73 (unmodified) re-run in a private directory, optionally with shifted dt_sync
# ----------------------------------------------------------------------------------------------
def fps_of(fid):
    return float(json.loads(FLIGHTS_CFG[fid]["traj"].with_suffix(".meta.json").read_text(encoding="utf-8"))["fps"])


def build_feed(tag="dt0", shift_frames=None, force=False, log=print):
    """Run s73.build_timelines_G with dt_G + shift_frames[fid] (trajectory rows) into T4/feed_<tag>/.
    Returns (TL, detections DataFrame)."""
    import pandas as pd
    shift_frames = shift_frames or {}
    d = T4 / f"feed_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    mount, dt, cal = _ORIG_T3[2]()
    dt2 = {f: dt[f] + int(shift_frames.get(f, 0)) for f in dt}
    heavy0 = T3F.HEAVY
    if any(v < 0 for v in dt2.values()):
        # s73 drops ticks whose pose row f + dt falls beyond the END of the trajectory; with a negative offset the same
        # rule is needed at the START (row < 0): those frames are removed from a private copy of the S1 candidates.
        hd = d / "heavy"; hd.mkdir(exist_ok=True)
        js = json.loads((heavy0 / "dense_candidates_5hz.json").read_text(encoding="utf-8"))
        for f, v in dt2.items():
            if v < 0 and f in js:
                js[f] = {k: x for k, x in js[f].items() if int(k) + v >= 0}
        (hd / "dense_candidates_5hz.json").write_text(json.dumps(js), encoding="utf-8")
        T3F.HEAVY = hd
    T3F.T3, T3F.CACHE = d, d / "timelines_G.pkl"
    T3F.g_calibration = lambda: (mount, dt2, cal)
    try:
        TL = T3F.build_timelines_G(force=force, log=log)
    finally:
        T3F.T3, T3F.CACHE, T3F.g_calibration = _ORIG_T3
        T3F.HEAVY = heavy0
    det = pd.read_csv(d / "dense_G_detections.csv")
    (d / "feed_meta.json").write_text(json.dumps({"tag": tag, "dt_frames": dt2, "shift_frames": shift_frames,
                                                  "dt_G_frames": dt}, indent=2), encoding="utf-8")
    return TL, det


# ----------------------------------------------------------------------------------------------
# Blind tracks
# ----------------------------------------------------------------------------------------------
def medoid(members):
    """Position rule of s40.consolidate_tracks (lines 'seen' ... 'ml, mn'), applied to a member list."""
    seen = {}
    for x in members:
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
            dn = np.radians(lats - a) * C.R_EARTH; de = np.radians(lons - b) * C.R_EARTH * math.cos(math.radians(a))
            c = float(np.sum(w * np.hypot(dn, de)))
            if c < best_c:
                best_c, ml, mn = c, float(a), float(b)
    else:
        ml, mn = float(np.median(lats)), float(np.median(lons))
    return ml, mn


def hungarian_two_stage(tracks, sup):
    """One-to-one assignment track -> support within GATE (scipy), first with tracks of >= MIN_OBS_SCORE members, then
    the remaining tracks on the still unassigned supports. Returns {track index: support index}."""
    from scipy.optimize import linear_sum_assignment
    D = np.array([[dist_2d_m(t["lat"], t["lon"], s["lat"], s["lon"])[0] for s in sup] for t in tracks]) if tracks else np.zeros((0, len(sup)))
    out = {}
    for stage in (0, 1):
        ti = [i for i, t in enumerate(tracks) if ((t["n_obs"] >= MIN_OBS_SCORE) if stage == 0 else (i not in out))]
        si = [k for k in range(len(sup)) if k not in out.values()]
        if not ti or not si:
            continue
        Cm = D[np.ix_(ti, si)]
        Cg = np.where(Cm <= GATE, Cm, 1e6)
        r, c = linear_sum_assignment(Cg)
        for a, b in zip(r, c):
            if Cg[a, b] < 1e6:
                out[ti[a]] = si[b]
    return out, D


def build_tracks(TL, det, log=print):
    """Add blind-track structures to each flight timeline (in place) and return the per-track table."""
    rows = []
    for tl in TL:
        fid = tl["fid"]; corr = tl["corridor"]
        fr2si = {int(f): i for i, f in enumerate(tl["frames"])}
        sub = det[(det.flight_id == fid) & det.is_primary]
        obs = []
        for r in sub.itertuples():
            if int(r.frame) not in fr2si:            # tick dropped at the end of the trajectory (s73)
                continue
            obs.append({"corridor": corr, "flight_id": fid, "frame": int(r.frame), "si": fr2si[int(r.frame)], "detector": r.detector,
                        "lat": float(r.lat), "lon": float(r.lon), "d_h": float(r.d_h), "r95": G40.r95_authors(float(r.d_h)),
                        "reproj_id": (r.id_reproj_tau3 if isinstance(r.id_reproj_tau3, str) else "")})
        trk = G40.consolidate_tracks(obs, gate_radius_m=GATE, min_obs=1)
        n = len(tl["t"]); T = len(trk)
        Ftr = np.zeros((n, T), bool); VER = np.full((n, T), -1, np.int32)
        vpos = []                                     # version id -> (lat, lon, track)
        tracks = []
        for j, t in enumerate(trk):
            mem = sorted(t["members"], key=lambda x: x["frame"])
            for k in range(len(mem)):
                lat, lon = medoid(mem[:k + 1])
                VER[mem[k]["si"], j] = len(vpos); Ftr[mem[k]["si"], j] = True
                vpos.append((lat, lon, j))
            fl, fn = vpos[-1][0], vpos[-1][1]
            assert abs(fl - t["lat"]) < 1e-12 and abs(fn - t["lon"]) < 1e-12, (fid, j)   # online medoid == s40 final medoid
            tracks.append({"lat": t["lat"], "lon": t["lon"], "n_obs": t["n_obs"], "members": mem})
        assert int(Ftr.sum()) == len(obs) and (Ftr.sum(1) <= 1).all()
        sup = G40.GT_BY_CORR[corr]
        assign, Dts = hungarian_two_stage(tracks, sup)
        prim = np.full(len(sup), -1, int)
        for j, k in assign.items():
            prim[k] = j
        role, of = [], []
        for j, t in enumerate(tracks):
            if j in assign:
                role.append("assigned"); of.append(sup[assign[j]]["id"])
            else:
                kmin = int(np.argmin(Dts[j])) if len(sup) else -1
                if len(sup) and Dts[j, kmin] <= GATE:
                    role.append("duplicate"); of.append(sup[kmin]["id"])
                else:
                    role.append("phantom"); of.append("")
        # geometry of every track version (ground-side frustum and range) at every tick's pose
        fcfg = dict(FLIGHTS_CFG[fid], mount=(tl["mount_G"][0], tl["mount_G"][1], 0.0))
        traj = load_traj(fid)
        pseudo = [{"id": f"v{i}", "lat": a, "lon": b, "h_top_m": tl["h_top_m"]} for i, (a, b, _) in enumerate(vpos)]
        gv = C.cam_geometry(traj, tl["rows"], pseudo, fcfg) if vpos else None
        tl.update(Ftr=Ftr, VER=VER, vpos=np.array([(a, b) for a, b, _ in vpos]) if vpos else np.zeros((0, 2)),
                  vtrack=np.array([j for *_, j in vpos], int), geomV=gv, DV=(gv["D2"] if gv is not None else np.zeros((n, 0))),
                  tracks=tracks, prim=prim, role=role, role_of=of, n_tr=T, D_track_sup=Dts,
                  sup_set=[([int(prim[k])] if prim[k] >= 0 else []) +
                           [j for j in range(T) if role[j] == "duplicate" and of[j] == sup[k]["id"]] for k in range(len(sup))])
        tl["_visV"] = {}
        for j, t in enumerate(tracks):
            rid = [m["reproj_id"] for m in t["members"]]
            rows.append({"flight_id": fid, "track": f"TRK_{fid}_{j + 1:02d}", "role": role[j], "support": of[j],
                         "n_obs": t["n_obs"], "lat": round(t["lat"], 7), "lon": round(t["lon"], 7),
                         "dist_to_support_m": round(float(Dts[j].min()), 2) if len(sup) else "",
                         "nearest_support": sup[int(np.argmin(Dts[j]))]["id"] if len(sup) else "",
                         "t_first_s": round(float(tl["t"][t["members"][0]["si"]]), 3), "t_last_s": round(float(tl["t"][t["members"][-1]["si"]]), 3),
                         "n_reproj_associated": sum(1 for x in rid if x), "reproj_ids": "|".join(sorted({x for x in rid if x}))})
        log(f"{fid}: {len(obs)} primary obs -> {T} blind tracks; assigned {sum(r == 'assigned' for r in role)} "
            f"({', '.join(sup[k]['id'] for k in range(len(sup)) if prim[k] >= 0)}), duplicates {role.count('duplicate')}, "
            f"phantoms {role.count('phantom')}")
    return rows


def vis_versions(tl, margin):
    if margin not in tl["_visV"]:
        tl["_visV"][margin] = C.vis_from_geom(tl["geomV"], margin) if tl["geomV"] is not None else np.zeros((len(tl["t"]), 0), bool)
    return tl["_visV"][margin]


def support_feed_TL(TL):
    """TL-like list whose 'dense' feed is the detection stream of the tracks assigned to each support (assigned + its
    duplicates) - for the P_D fits and the policy-free checks."""
    out = []
    for tl in TL:
        n, P = tl["V"].shape
        F = np.zeros((n, P), bool)
        for k, js in enumerate(tl["sup_set"]):
            for j in js:
                F[:, k] |= tl["Ftr"][:, j]
        out.append(dict(fid=tl["fid"], V=tl["V"], D=tl["D"], feeds={"dense": F}))
    return out


def load_blind(tag="dt0", shift_frames=None, force=False, log=print):
    """Feed + tracks, cached in T4/tracks_<tag>.pkl."""
    cache = T4 / f"tracks_{tag}.pkl"
    if cache.exists() and not force:
        with cache.open("rb") as f:
            TL, rows = pickle.load(f)
        for tl in TL:
            tl["_visV"] = {}
        return TL, rows
    TL, det = build_feed(tag, shift_frames, force=force, log=log)
    rows = build_tracks(TL, det, log=log)
    for tl in TL:
        tl["_visV"] = {}
    with cache.open("wb") as f:
        pickle.dump((TL, rows), f)
    return TL, rows


# ----------------------------------------------------------------------------------------------
# Simulator over track entities (s30.simulate logic, verbatim except: entities = tracks, per-rollout feed,
# ground frustum on the held track position)
# ----------------------------------------------------------------------------------------------
def sim_blind(TL, masks, cfg, pdp, PDg, alphas=(0.05,), Fr=None, keep_hv=True):
    """masks: list (R) of {fid: (c1, c2, pose)}; Fr: optional {fid: (R, n, T) bool} per-rollout feed (retirements).
    Returns per flight dict with S[pol] (R, n, T) int8, A1, A2 (R, n, T), HV1 (R, n, T) int32 (held version), t."""
    cfg = {**C.BASE_CFG, **cfg}
    R = len(masks)
    tau_s, k_int = cfg["tau_s"], cfg["k_int"]
    pols = C.NINE + ["EpiPD"] + [f"EpiPD_a{a:g}" for a in alphas]
    out = []
    for tl in TL:
        fid = tl["fid"]; t = tl["t"]; n = len(t); T = tl["n_tr"]
        F = Fr[fid] if Fr is not None else np.broadcast_to(tl["Ftr"][None], (R, n, T))
        VER = tl["VER"]
        VISV = vis_versions(tl, cfg["margin"]); DV = tl["DV"]
        par = pdp[fid] if cfg["pd_mode"] == "lofo" else pdp["_all"]
        LMV = np.log1p(-C.pd_curve(par, DV)) if DV.size else DV          # (n, NV)
        C1 = np.stack([m[fid][0] for m in masks]); C2 = np.stack([m[fid][1] for m in masks])
        PS = np.stack([m[fid][2] for m in masks])
        S = {p: np.empty((R, n, T), np.int8) for p in pols}
        A1 = np.empty((R, n, T), np.float32); A2 = np.empty((R, n, T), np.float32)
        HV1 = np.empty((R, n, T), np.int32) if keep_hv else None
        last_pose = np.zeros(R, int)
        ls1 = np.full((R, T), -np.inf); ls2 = np.full((R, T), -np.inf)
        ev1 = np.zeros((R, T), bool); ev2 = np.zeros((R, T), bool)
        hv1 = np.full((R, T), -1, np.int64); hv2 = np.full((R, T), -1, np.int64)
        r_b = np.zeros((R, T))
        pf_logL = np.zeros((R, T)); pf_A = np.zeros((R, T)); pf_tl = np.zeros((R, T)); pf_on = np.zeros((R, T), bool)
        Lm = np.zeros((R, T))
        lam = cfg["lam_surv"]; PD = PDg; PFA = C.s2.P_FA
        rr = np.arange(R)[:, None]
        for si in range(n):
            ts = t[si]
            pose_ok = ~np.all(PS[:, si, :], axis=1)
            last_pose = np.where(pose_ok, si, last_pose)
            hit1 = F[:, si, :] & ~C1[:, si][:, None]
            ls1 = np.where(hit1, ts, ls1); ev1 |= hit1
            hv1 = np.where(hit1, VER[si][None, :], hv1)
            ls2 = np.where(hit1, ts, ls2); ev2 |= hit1
            hv2 = np.where(hit1, VER[si][None, :], hv2)
            if si >= k_int:
                rec = (C1[:, si - k_int] & ~C2[:, si])[:, None] & F[:, si - k_int, :]
                tp = t[si - k_int]
                upd = rec & (tp > ls2)
                ls2 = np.where(upd, tp, ls2); ev2 |= rec
                hv2 = np.where(upd, VER[si - k_int][None, :], hv2)
            if T:
                lp = last_pose[:, None]
                vis_gs = (hv1 >= 0) & VISV[lp, np.maximum(hv1, 0)]
                vis_gs2 = (hv2 >= 0) & VISV[lp, np.maximum(hv2, 0)]
                lmiss = np.where(hv1 >= 0, LMV[si][np.maximum(hv1, 0)], 0.0)
            else:
                vis_gs = vis_gs2 = np.zeros((R, 0), bool); lmiss = np.zeros((R, 0))
            # Bernoulli existence filter (s30/S2 logic)
            obs = pose_ok[:, None] & vis_gs & ev1
            new = hit1 & (r_b == 0)
            r_b = np.where(new, 0.5, r_b)
            r_b = r_b * math.exp(-DT * lam)
            r_b = np.where(obs & hit1, r_b * PD / (r_b * PD + (1 - r_b) * PFA + 1e-300), r_b)
            r_b = np.where(obs & ~hit1, r_b * (1 - PD) / (r_b * (1 - PD) + (1 - r_b) * (1 - PFA) + 1e-300), r_b)
            # Persistence filter (s30/S2 logic)
            born = hit1 & ~pf_on
            pf_on |= born
            pf_tl = np.where(born, ts, pf_tl); pf_logL = np.where(born, 0.0, pf_logL); pf_A = np.where(born, 0.0, pf_A)
            o = (obs & pf_on) & ~born
            if o.any():
                y = hit1
                lp1 = np.where(y, np.log(PD), np.log(1 - PD)); lp0 = np.where(y, np.log(PFA), np.log(1 - PFA))
                S_last = np.exp(-lam * pf_tl); S_now = np.exp(-lam * ts)
                newA = (pf_A + np.exp(pf_logL) * (S_last - S_now)) * np.exp(lp0)
                newL = pf_logL + lp1
                pf_A = np.where(o, newA, pf_A); pf_logL = np.where(o, newL, pf_logL); pf_tl = np.where(o, ts, pf_tl)
                sc = np.maximum(pf_A, np.exp(pf_logL)); sc = np.where(o & (sc > 0), sc, 1.0)
                pf_A = pf_A / sc; pf_logL = pf_logL - np.log(sc)
            post = np.where(pf_on, np.exp(pf_logL) * np.exp(-lam * ts) / (pf_A + np.exp(pf_logL) * np.exp(-lam * pf_tl) + 1e-300), 0.0)
            Lm = np.where(hit1, 0.0, Lm + np.where(vis_gs, lmiss, 0.0))
            age1 = ts - ls1; age2 = ts - ls2
            A1[:, si] = age1; A2[:, si] = age2
            if keep_hv:
                HV1[:, si] = hv1
            fresh = age1 <= tau_s
            S["HoldLast"][:, si] = np.where(ev1, LIVE, ABSENT)
            for tau in (2, 5, 10, 30):
                S[f"AoI{tau}"][:, si] = np.where(~ev1, ABSENT, np.where(age1 > tau, DROP, np.where(fresh, LIVE, WARN)))
            epi = np.where(fresh, LIVE, np.where(~vis_gs, RET, WARN))
            S["EpiR1"][:, si] = np.where(~ev1, ABSENT, np.where(age1 > cfg["ret_s"], DROP, epi))
            epi2 = np.where(age2 <= tau_s, LIVE, np.where(~vis_gs2, RET, WARN))
            S["EpiR2"][:, si] = np.where(~ev2, ABSENT, np.where(age2 > cfg["ret_s"], DROP, epi2))
            for nm, pr in (("Bernoulli", r_b), ("Persistence", post)):
                st = np.where(fresh, LIVE, np.where(pr < cfg["gamma_drop"], DROP, np.where(pr < cfg["gamma_warn"], WARN, RET)))
                S[nm][:, si] = np.where(~ev1, ABSENT, st)
            for a in sorted({cfg["alpha"], *alphas}):
                st = np.where(fresh, LIVE, np.where(~vis_gs, RET, np.where(Lm < math.log(a), WARN, PEND)))
                st = np.where(~ev1, ABSENT, st)
                if a == cfg["alpha"]:
                    S["EpiPD"][:, si] = st
                if a in alphas:
                    S[f"EpiPD_a{a:g}"][:, si] = st
        out.append(dict(fid=fid, S=S, A1=A1, A2=A2, HV1=HV1, t=t))
    return out


# ----------------------------------------------------------------------------------------------
# Scoring: per support (assigned track), per-cluster accumulators
# ----------------------------------------------------------------------------------------------
ACC_KEYS = ("n_F", "n_O", "n_U", "n_Fpost", "live_post", "live_all", "warn_post", "FF", "UNW_all", "UNW_loss", "WARN_F", "NUIS_F",
            "JUST_F", "OOFA", "DEL", "DEL_F", "DEL_O", "UNDISC", "AOII", "ep_n", "ep_w", "ttw", "epl_n", "epl_w", "ttwl")


def support_view(f, tl, p):
    """(R, n, P) displayed state and age of every surveyed support. A support is represented by the tracks assigned to
    it (its Hungarian track and its duplicates); at every tick and rollout the representative is the member track with
    the newest delivered detection (smallest age; ties -> the Hungarian track). Supports without tracks: ABSENT, age inf.
    Also returns the representative's position in tl['sup_set'][k] (-1: no member)."""
    S = f["S"][p]; R, n = S.shape[0], S.shape[1]; P = len(tl["sup_set"])
    Ss = np.full((R, n, P), ABSENT, np.int8); A = np.full((R, n, P), np.inf, np.float32); REP = np.full((R, n, P), -1, np.int8)
    Aw = f["A2"] if p == "EpiR2" else f["A1"]
    for k, js in enumerate(tl["sup_set"]):
        if not js:
            continue
        Ak = Aw[:, :, js]
        ix = np.argmin(Ak, axis=2)[..., None]
        A[:, :, k] = np.take_along_axis(Ak, ix, 2)[..., 0]
        Ss[:, :, k] = np.take_along_axis(S[:, :, js], ix, 2)[..., 0]
        REP[:, :, k] = ix[..., 0]
    return Ss, A, REP


def clusters(TL):
    return [(tl["fid"], pid) for tl in TL for pid in tl["pids"]]


def score(TL, sim, sim0, pols=None, incl=None):
    """Per-rollout, per-cluster (flight x support) accumulators of every s30 metric.
    incl: optional {fid: (R, n, P) bool} support-tick inclusion mask (retired supports excluded).
    sim0: lossless counterfactual with R0 = 1 (broadcast) or R0 = R rollouts (same per-rollout feed)."""
    pols = pols or list(sim[0]["S"].keys())
    R = sim[0]["S"][pols[0]].shape[0]
    res = {p: {k: [] for k in ACC_KEYS} for p in pols}
    for tl, f, f0 in zip(TL, sim, sim0):
        near = tl["D"] <= C.D_NEAR; inF0 = tl["V"] & near; outF0 = ~tl["V"] & near
        t = tl["t"]; n, P = tl["V"].shape
        inc = incl[tl["fid"]] if incl is not None else np.ones((R, n, P), bool)
        iF = inF0[None] & inc; oF = outF0[None] & inc; nr = near[None] & inc
        for p in pols:
            S, A, _ = support_view(f, tl, p)
            S0 = support_view(f0, tl, p)[0]
            A0 = support_view(f0, tl, "EpiR1")[1]          # lossless single-copy age for every policy (as s30.metrics)
            a = {k: np.zeros((R, P)) for k in ACC_KEYS}
            disc = S != ABSENT
            stale = A > C.TAU_REF
            fresh0 = A0 <= C.TAU_REF                      # (R0, n, P)
            warn = S == WARN
            sm = lambda m: m.sum(axis=1)  # noqa: E731
            a["n_F"] += sm(iF); a["n_O"] += sm(oF); a["n_U"] += sm(nr)
            a["n_Fpost"] += sm(iF & disc)
            a["live_post"] += sm(iF & disc & ~stale); a["live_all"] += sm(iF & disc & ~stale)
            a["warn_post"] += sm(iF & disc & warn)
            ff = iF & (S == LIVE) & stale
            unw = iF & ((S == LIVE) | (S == RET) | (S == PEND)) & stale
            unwl = unw & fresh0
            a["FF"] += sm(ff); a["UNW_all"] += sm(unw); a["UNW_loss"] += sm(unwl)
            a["WARN_F"] += sm(iF & warn)
            a["NUIS_F"] += sm(iF & warn & (S0 == WARN)); a["JUST_F"] += sm(iF & warn & (S0 != WARN))
            a["OOFA"] += sm(oF & warn)
            drop = S == DROP
            a["DEL"] += sm(nr & drop); a["DEL_F"] += sm(iF & drop); a["DEL_O"] += sm(oF & drop)
            a["UNDISC"] += sm(nr & ~disc)
            a["AOII"] += sm(nr & (ff | unwl | (oF & warn) | drop))
            E = iF & disc & stale
            on = np.zeros((R, P), bool); t0 = np.zeros((R, P)); w = np.zeros((R, P), bool); lossep = np.zeros((R, P), bool)
            fr0 = np.broadcast_to(fresh0, (R, n, P))
            for si in range(n):
                e = E[:, si]
                start = e & ~on
                t0 = np.where(start, t[si], t0); w = np.where(start, False, w)
                lossep = np.where(start, fr0[:, si], lossep)
                a["ep_n"] += start; a["epl_n"] += start & lossep
                hitw = e & warn[:, si] & ~w
                dt_ = np.where(hitw, t[si] - t0, 0.0)
                a["ep_w"] += hitw; a["ttw"] += dt_
                a["epl_w"] += hitw & lossep; a["ttwl"] += np.where(hitw & lossep, dt_, 0.0)
                w = w | hitw
                on = e
            for k in ACC_KEYS:
                res[p][k].append(a[k])
    return {p: {k: np.concatenate(v, axis=1) for k, v in d.items()} for p, d in res.items()}


RATIO = {"live_F_post": ("live_post", "n_Fpost"), "live_F_all": ("live_all", "n_F"), "warn_F_post": ("warn_post", "n_Fpost"),
         "FF": ("FF", "n_F"), "UNW_all": ("UNW_all", "n_F"), "UNW_loss": ("UNW_loss", "n_F"), "WARN_F": ("WARN_F", "n_F"),
         "NUIS_F": ("NUIS_F", "n_F"), "JUST_F": ("JUST_F", "n_F"), "OOFA": ("OOFA", "n_O"), "DEL": ("DEL", "n_U"),
         "DEL_F": ("DEL_F", "n_F"), "DEL_O": ("DEL_O", "n_O"), "UNDISC": ("UNDISC", "n_U"), "AOII": ("AOII", "n_U"),
         "ep_warned_pct": ("ep_w", "ep_n"), "ep_loss_warned_pct": ("epl_w", "epl_n")}
MEANS = {"TTW_mean_s": ("ttw", "ep_w"), "TTW_loss_mean_s": ("ttwl", "epl_w")}


def per_rollout(acc, cols=None):
    """{metric: (R,) array} from cluster accumulators (cols: optional cluster subset / bootstrap index)."""
    out = {}
    pick = (lambda x: x) if cols is None else (lambda x: x[:, cols])
    for m, (a, b) in RATIO.items():
        num = pick(acc[a]).sum(1); den = pick(acc[b]).sum(1)
        out[m] = np.where(den > 0, 100.0 * num / np.maximum(den, 1e-12), np.nan)
    for m, (a, b) in MEANS.items():
        num = pick(acc[a]).sum(1); den = pick(acc[b]).sum(1)
        out[m] = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    out["ep_loss_n"] = pick(acc["epl_n"]).sum(1); out["ep_n"] = pick(acc["ep_n"]).sum(1)
    return out


def pooled_ratio(acc, metric, cols=None, rollouts=None):
    a, b = RATIO.get(metric) or MEANS[metric]
    X, Y = acc[a], acc[b]
    if cols is not None:
        X, Y = X[:, cols], Y[:, cols]
    if rollouts is not None:
        X, Y = X[rollouts], Y[rollouts]
    den = Y.sum()
    if den <= 0:
        return np.nan
    return (100.0 if metric in RATIO else 1.0) * X.sum() / den


def cluster_boot(acc, metric, cl_ids, B=2000, seed=84084, conf=0.95):
    """Two-stage percentile bootstrap: in every draw, resample whole clusters (flight x support, or flight) with
    replacement AND the 50 channel rollouts with replacement (the same rollouts for every cluster of a draw, so the CRN
    structure is kept); the statistic is the ratio of the sums pooled over the drawn clusters and rollouts. Returns
    (point, lo, hi, K).
    cl_ids: (K,) cluster label of each accumulator column; columns with the same label move together."""
    a, b = RATIO.get(metric) or MEANS[metric]
    X, Y = acc[a], acc[b]
    R = X.shape[0]
    labs = np.unique(cl_ids)
    Xc = np.stack([X[:, cl_ids == L].sum(1) for L in labs], 1); Yc = np.stack([Y[:, cl_ids == L].sum(1) for L in labs], 1)
    keep = Yc.sum(0) > 0                                          # clusters that contribute to the denominator
    Xc, Yc = Xc[:, keep], Yc[:, keep]
    K = Xc.shape[1]
    sc = 100.0 if metric in RATIO else 1.0
    point = sc * Xc.sum() / max(Yc.sum(), 1e-12)
    if K < 2:
        return point, np.nan, np.nan, K
    rng = np.random.default_rng(seed)
    WC = rng.multinomial(K, np.full(K, 1.0 / K), size=B).astype(float)      # cluster draw counts (B, K)
    WR = rng.multinomial(R, np.full(R, 1.0 / R), size=B).astype(float)      # rollout draw counts (B, R)
    num = np.einsum("br,rk,bk->b", WR, Xc, WC); den = np.einsum("br,rk,bk->b", WR, Yc, WC)
    bs = np.where(den > 0, sc * num / np.maximum(den, 1e-12), np.nan)
    lo, hi = np.nanpercentile(bs, [100 * (1 - conf) / 2, 100 * (1 + conf) / 2])
    return point, float(lo), float(hi), K


# ----------------------------------------------------------------------------------------------
# Non-assigned tracks (duplicates / phantoms) and display time
# ----------------------------------------------------------------------------------------------
def display_tracks(TL, sim, pols):
    """Display time per class of displayed proxy:
      'assigned'  : the proxy that represents a surveyed support (its freshest member track, see support_view);
      'duplicate' : every OTHER displayed member track of a support (surplus proxies of a real support);
      'phantom'   : tracks matched to no support within 35 m.
    Range = 2D distance from the drone to the held (last delivered) track position. {pol: {cls: {key: (R,) array}}}."""
    out = {}
    for p in pols:
        acc = {}
        for tl, f in zip(TL, sim):
            S = f["S"][p]
            R, n, T = S.shape
            for cls in ("assigned", "duplicate", "phantom"):
                acc.setdefault(cls, {k: np.zeros(R) for k in ("n_tracks", "n_shown", "proxy_s", "proxy_s_215", "LIVE", "WARN", "RET",
                                                              "PEND", "DROP_s", "LIVE_215", "WARN_215", "RET_215", "PEND_215")})
            if T == 0:
                continue
            dt = np.diff(tl["t"], append=tl["t"][-1] + DT)[None, :, None]
            HV = f["HV1"]
            Dh = np.where(HV >= 0, tl["DV"][np.arange(n)[None, :, None], np.maximum(HV, 0)], np.inf)
            near = Dh <= C.D_NEAR
            shown = (S != ABSENT) & (S != DROP)
            cls_mask = {c: np.zeros((R, n, T), bool) for c in ("assigned", "duplicate", "phantom")}
            _, _, REP = support_view(f, tl, p)
            for k, js in enumerate(tl["sup_set"]):
                for m, j in enumerate(js):
                    isrep = REP[:, :, k] == m
                    cls_mask["assigned"][:, :, j] = isrep
                    cls_mask["duplicate"][:, :, j] = ~isrep
            for j in range(T):
                if tl["role"][j] == "phantom":
                    cls_mask["phantom"][:, :, j] = True
            for cls, M in cls_mask.items():
                a = acc[cls]
                a["n_tracks"] += sum(1 for j in range(T) if tl["role"][j] == cls)
                a["n_shown"] += ((S != ABSENT) & M).any(1).sum(1)
                sh = shown & M
                a["proxy_s"] += (sh * dt).sum((1, 2)); a["proxy_s_215"] += ((sh & near) * dt).sum((1, 2))
                for nm, code in (("LIVE", LIVE), ("WARN", WARN), ("RET", RET), ("PEND", PEND)):
                    mk = (S == code) & M
                    a[nm] += (mk * dt).sum((1, 2)); a[nm + "_215"] += ((mk & near) * dt).sum((1, 2))
                a["DROP_s"] += (((S == DROP) & M) * dt).sum((1, 2))
        tot215 = sum(acc[c]["proxy_s_215"] for c in acc)
        for c in acc:
            tt = np.maximum(acc[c]["proxy_s"], 1e-9)
            for nm in ("LIVE", "WARN", "RET", "PEND"):
                acc[c]["share_" + nm] = 100 * acc[c][nm] / tt
            acc[c]["share_of_displayed_215"] = 100 * acc[c]["proxy_s_215"] / np.maximum(tot215, 1e-9)
        out[p] = acc
    return out


def env_versions():
    return C.env_versions()


def ci(x):
    return C.ci_mean(x)


def fmt(x, nd=2):
    return C.fmt_ci(x, nd)


def sha(p):
    return sha256(p)


def calibration(log=print):
    from types import SimpleNamespace
    import s31_twin2_main as S31
    return S31.load_calibration(SimpleNamespace(calib=None), log)


def conditions(TL, cal, which=("C0", "Ccal", "Ctrace_shift", "C1", "Cstress")):
    """Channel realisations with the SAME seeds and clock as s74 (T3): CRN with the dense_G run."""
    out = []
    for lab in which:
        if lab == "C0":
            out.append((lab, 0.0, 1.0, C.channel_T(TL, 0.0, 1.0, 1)))
        elif lab == "Ccal":
            out.append((lab, cal["p"], cal["TB"], C.channel_T(TL, cal["p"], cal["TB"], C.N_MC)))
        elif lab == "Ctrace_shift":
            mk, _, pe = C.channel_trace(TL, C.N_MC, "shifted", keep_bursts=True)
            out.append((lab, pe, float("nan"), mk))
        elif lab == "Ctrace":
            mk, _, pe = C.channel_trace(TL, C.N_MC, "aligned", keep_bursts=True)
            out.append((lab, pe, float("nan"), mk))
        elif lab == "C1":
            out.append((lab, 0.15, C.TB_L5, C.channel_T(TL, 0.15, C.TB_L5, C.N_MC)))
        elif lab == "Cstress":
            out.append((lab, cal["stress"]["p"], cal["stress"]["TB"], C.channel_T(TL, cal["stress"]["p"], cal["stress"]["TB"], C.N_MC)))
    return out


def lossless(TL):
    return C.channel_T(TL, 0.0, 1.0, 1)


def logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); fh.write(s + "\n"); fh.flush()
    return log, fh


def reproj_as_tracks(TL):
    """Verification device: the dense_G (reprojection-identity) feed written as 'tracks' fixed at the surveyed supports
    (one track per support, position = surveyed position). sim_blind + score on it must reproduce s30.simulate +
    s30.metrics (i.e. T3's s74) exactly."""
    out = []
    for tl in TL:
        n, P = tl["V"].shape
        F = tl["feeds"]["dense"]
        VER = np.where(F, np.arange(P)[None, :], -1).astype(np.int32)
        g = tl["geom"]["synced"]
        out.append(dict(fid=tl["fid"], t=tl["t"], pose_t=tl["pose_t"], V=tl["V"], D=tl["D"], pids=tl["pids"], Ftr=F, VER=VER,
                        geomV={k: g[k] for k in ("x", "y", "z", "slant", "D2")}, DV=g["D2"], n_tr=P, prim=np.arange(P),
                        sup_set=[[k] for k in range(P)], role=["assigned"] * P, _visV={}))
    return out


def verify_against_s30(TL, cal, log):
    """Ccal, all policies: sim_blind/score on reproj_as_tracks(TL) vs s30.simulate/s30.metrics (CRN, same seeds)."""
    TLv = reproj_as_tracks(TL)
    pdp = C.pd_params(TL, "dense"); PDg = C.pd_global(TL, "dense")
    masks = C.channel_T(TL, cal["p"], cal["TB"], C.N_MC); m0 = lossless(TL)
    cfg = dict(C.BASE_CFG)
    ref = C.metrics(C.simulate(TL, masks, cfg, pdp, PDg, alphas=(0.05,)), C.simulate(TL, m0, cfg, pdp, PDg, alphas=(0.05,)))
    acc = score(TLv, sim_blind(TLv, masks, cfg, pdp, PDg), sim_blind(TLv, m0, cfg, pdp, PDg))
    worst = 0.0
    for p in C.POLICIES:
        mine = per_rollout(acc[p])
        for k in ("live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct", "TTW_loss_mean_s"):
            a = np.asarray(ref[p][k], float); b = np.asarray(mine[k], float)
            d = float(np.nanmax(np.abs(np.where(np.isfinite(a), a, 0) - np.where(np.isfinite(b), b, 0))))
            worst = max(worst, d)
    log(f"verification: max |s30 - s83| over policies x metrics x rollouts (Ccal, reprojection feed as tracks) = {worst:.3g}")
    return worst


def main():
    """Build the baseline blind-track feed (dt_G) and check it against T3's dense_G cache and G's track table."""
    import pandas as pd
    log, fh = logger(T4 / "s83.log")
    t0 = time.time()
    TL, rows = load_blind("dt0", force="--force" in sys.argv, log=log)
    chk = {}
    # (1) the re-generated s73 feed equals T3's (same code, same inputs)
    a = (T4 / "feed_dt0" / "dense_G_detections.csv").read_bytes(); b = (T3F.T3 / "dense_G_detections.csv").read_bytes()
    chk["dense_G_detections_identical_to_T3"] = a == b
    with T3F.CACHE.open("rb") as f:
        TL3 = pickle.load(f)
    chk["timelines_equal_T3"] = all(np.array_equal(x["t"], y["t"]) and np.array_equal(x["V"], y["V"]) and
                                    np.array_equal(x["feeds"]["dense"], y["feeds"]["dense"]) for x, y in zip(TL, TL3))
    chk["primary_obs"] = int(sum(tl["Ftr"].sum() for tl in TL))
    chk["tracks"] = {tl["fid"]: {"n": tl["n_tr"], "assigned": tl["role"].count("assigned"), "duplicate": tl["role"].count("duplicate"),
                                 "phantom": tl["role"].count("phantom")} for tl in TL}
    chk["tracks_total"] = {k: sum(v[k] for v in chk["tracks"].values()) for k in ("n", "assigned", "duplicate", "phantom")}
    chk["assigned_supports"] = {tl["fid"]: [tl["pids"][k] for k in range(len(tl["pids"])) if tl["prim"][k] >= 0] for tl in TL}
    # (2) per-support detection stream of the blind assignment vs the reprojection identity of dense_G
    agree = {}
    for tl in TL:
        Fs = support_feed_TL([tl])[0]["feeds"]["dense"]; Fr = tl["feeds"]["dense"]
        agree[tl["fid"]] = {"blind_ticks": int(Fs.sum()), "reproj_ticks": int(Fr.sum()), "both": int((Fs & Fr).sum())}
    chk["support_feed_blind_vs_reproj"] = agree
    TLs = support_feed_TL(TL)
    chk["P_D_global_blind"] = C.pd_global(TLs, "dense"); chk["P_D_global_reproj"] = C.pd_global(TL, "dense")
    with (TABLES / "t_twinB_tracks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    chk["inputs_sha256"] = {"T3/timelines_G.pkl": sha256(T3F.CACHE), "T3/dense_G_detections.csv": sha256(T3F.T3 / "dense_G_detections.csv"),
                            "T4/feed_dt0/dense_G_detections.csv": sha256(T4 / "feed_dt0" / "dense_G_detections.csv"),
                            "dense_candidates_5hz.json": sha256(HEAVY / "dense_candidates_5hz.json"),
                            "G/calib/mount_calib.json": sha256(G40.G / "calib" / "mount_calib.json"),
                            "scripts/s30_twin2_core.py": sha256(SCRIPTS / "s30_twin2_core.py"),
                            "scripts/s40_geo_core.py": sha256(SCRIPTS / "s40_geo_core.py"),
                            "scripts/s73_twinG_feed.py": sha256(SCRIPTS / "s73_twinG_feed.py")}
    chk["verify_sim_vs_s30_max_abs_diff"] = verify_against_s30(TL, calibration(log), log)
    chk["runtime_s"] = round(time.time() - t0, 1)
    for k, v in chk.items():
        log(f"check {k}: {v}")
    (T4 / "s83_checks.json").write_text(json.dumps(chk, indent=2, default=str), encoding="utf-8")
    fh.close()


if __name__ == "__main__":
    main()
