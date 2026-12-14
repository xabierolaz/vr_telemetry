# -*- coding: utf-8 -*-
"""S30 - Core library of the T-agent twin re-analysis (F-02, F-09, F-14, F-32; used by s31-s35).

Nothing here writes into the paper package. It imports, read-only, common.py and s2_twin_recalc.py
(timelines, feeds and the physical-time GE channel with the SAME common random numbers as S2), and
adds:

  * a vectorised re-implementation of Eq. (3) (GeoProjector.frustum_visibility_3d), checked tick by
    tick against S2's frustum, so that the ground-side margin and the video/telemetry sync can vary;
  * the policy simulator returning the full per-tick displayed state of every policy (incl. the new
    'EpiPD' variant: Epistemic contract whose IN_FRUSTUM_UNCONFIRMED transition requires that the
    in-FoV silence is no longer explained by detector misses, prod_j (1 - P_D(d_j)) < alpha, with
    P_D(d) estimated leave-one-flight-out);
  * ground-truth-referenced metrics (AoII-type 'time in incorrect presentation'), time-to-warning,
    and output analysis helpers (t-based 95 % CI of the mean over CRN rollouts).

Metric reference (fixed for every policy and every sensitivity run):
  * domain U          : support x 5 Hz tick with 2D distance d <= 215 m, all 13 surveyed supports;
  * in-FoV (U_F)      : true frustum, Eq. (3) on the logged pose, margin 4 deg (paper's definition);
  * stale             : no detection of that support DELIVERED within tau_ref = 1.0 s
                        (tau_ref is fixed; the policy parameter tau_s is varied separately);
  * lossless counterfactual: the same policy with the same parameters on a perfect link (p = 0).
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
from scipy import stats

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from common import (EVID, FLIGHTS, FLIGHTS_CFG, FLIGHT_ORDER, FRUSTUM_KW, HEAVY, REPRO, R_EARTH,  # noqa: E402
                    TimeGE, load_gt, load_traj, sha256)
import s2_twin_recalc as s2  # noqa: E402

TDIR = HEAVY / "T"
TABLES = EVID / "tables"
FIGS = EVID / "figures"
STEP = s2.STEP
DT = s2.DT_STEP                  # 12 / 58.33 s = 0.2057 s
TAU_REF = 1.0
D_NEAR = 215.0
N_MC = 50
TB_L5 = 5 * DT                   # 1.0286 s (= L_B = 5 obstacle slots)
TB_L15 = 15 * DT                 # 3.0857 s

LIVE, RET, WARN, DROP, PEND, ABSENT = 0, 1, 2, 3, 4, 5
POLICIES = ["HoldLast", "AoI2", "AoI5", "AoI10", "AoI30", "EpiR1", "EpiR2", "Bernoulli", "Persistence", "EpiPD"]
NINE = POLICIES[:9]
EPIPD_ALPHAS = (0.2, 0.05, 0.01, 0.001)
BASE_CFG = dict(tau_s=1.0, margin=4.0, k_int=3, feed="dense", sync="synced", alpha=0.05,
                gamma_warn=0.5, gamma_drop=0.05, lam_surv=1.0 / 600.0, ret_s=600.0, pd_mode="lofo")
POL_LABEL = {"HoldLast": "Hold-last", "AoI2": "AoI-timeout 2 s", "AoI5": "AoI-timeout 5 s", "AoI10": "AoI-timeout 10 s",
             "AoI30": "AoI-timeout 30 s", "EpiR1": "Contract R=1", "EpiR2": "Contract R=2",
             "Bernoulli": "Bernoulli existence", "Persistence": "Persistence filter", "EpiPD": "Epistemic-PD"}


# ----------------------------------------------------------------------------------------------
# Vectorised Eq. (3)
# ----------------------------------------------------------------------------------------------
def _rz(a):
    c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _ry(a):
    c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def _rx(a):
    c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


ALIGN = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def cam_geometry(traj, rows, gts, fcfg):
    """Camera-frame coordinates of every support for the pose rows `rows` (same maths as
    GeoProjector.frustum_visibility_3d). Returns dict x, y, z, slant (n, P) and D2 (2D distance)."""
    rows = np.asarray(rows)
    lat = np.array([traj[i]["lat"] for i in rows]); lon = np.array([traj[i]["lon"] for i in rows])
    agl = np.array([traj[i]["alt_msl"] for i in rows]) - fcfg["terrain_msl"]
    yaw = np.radians([traj[i]["yaw"] for i in rows]); pit = np.radians([traj[i]["pitch"] for i in rows])
    rol = np.radians([traj[i]["roll"] for i in rows])
    Rb = _rz(yaw) @ _ry(pit) @ _rx(rol)
    M = _rz(np.array(math.radians(fcfg["mount"][0]))) @ _ry(np.array(math.radians(fcfg["mount"][1]))) @ _rx(np.array(0.0))
    C = Rb @ M @ ALIGN                                            # p_cam = C^T p_ned
    glat = np.array([g["lat"] for g in gts]); glon = np.array([g["lon"] for g in gts])
    gh = np.array([g["h_top_m"] * 0.5 for g in gts])
    dn = np.radians(glat[None, :] - lat[:, None]) * R_EARTH
    de = np.radians(glon[None, :] - lon[:, None]) * R_EARTH * np.cos(np.radians(lat[:, None]))
    dd = agl[:, None] - gh[None, :]
    p = np.stack([dn, de, dd], -1)
    pc = np.einsum("nji,npj->npi", C, p)
    return dict(x=pc[..., 0], y=pc[..., 1], z=pc[..., 2], slant=np.sqrt(dn ** 2 + de ** 2 + dd ** 2), D2=np.hypot(dn, de))


def vis_from_geom(g, margin):
    vf = FRUSTUM_KW["vfov_deg"]
    hf = math.degrees(2.0 * math.atan(math.tan(math.radians(vf) / 2.0) * FRUSTUM_KW["aspect"]))
    th = math.tan(math.radians(hf / 2.0 + margin)); tv = math.tan(math.radians(vf / 2.0 + margin))
    ok = (g["z"] > 0.1) & (g["slant"] >= FRUSTUM_KW["d_min_m"]) & (g["slant"] <= FRUSTUM_KW["d_max_m"])
    zz = np.where(ok, g["z"], 1.0)
    return ok & (np.abs(g["x"] / zz) <= th) & (np.abs(g["y"] / zz) <= tv)


# ----------------------------------------------------------------------------------------------
# Timelines (S2 + extra geometry), cached
# ----------------------------------------------------------------------------------------------
def build_timelines(force=False, log=print):
    TDIR.mkdir(parents=True, exist_ok=True)
    cache = TDIR / "timelines_T.pkl"
    if cache.exists() and not force:
        with cache.open("rb") as f:
            return pickle.load(f)
    t0 = time.time()
    TL, _ = s2.build_timelines()
    gts_all = load_gt()
    # r95 of the primary accepted dense detection per (flight, pose_idx) - S2/S5 selection rule
    r95 = {}
    rows = list(csv.DictReader((HEAVY / "dense_detections_geolocated.csv").open(encoding="utf-8")))
    for r in rows:
        if r["rejected"] != "":
            continue
        key = (r["flight_id"], int(r["pose_idx"]))
        if key not in r95 or (r["detector"].startswith("YOLOE") and not r95[key][2]):
            r95[key] = (r["pole_id"], float(r["r95"]), r["detector"].startswith("YOLOE"))
    mism = {}
    for tl in TL:
        fid = tl["fid"]; fcfg = FLIGHTS_CFG[fid]
        traj = load_traj(fid)
        g = [x for x in gts_all if x["corridor"] == fcfg["corridor"]]
        assert [x["id"] for x in g] == tl["pids"]
        idxs = np.arange(0, len(traj), STEP)
        un = np.clip(idxs - fcfg["df_sync"], 0, None)
        tl["rows"] = idxs; tl["rows_unsync"] = un
        tl["geom"] = {"synced": cam_geometry(traj, idxs, g, fcfg), "unsync": cam_geometry(traj, un, g, fcfg)}
        tl["D_unsync"] = tl["geom"]["unsync"]["D2"]
        v4 = vis_from_geom(tl["geom"]["synced"], 4.0)
        mism[fid] = int((v4 != tl["V"]).sum())
        assert np.allclose(tl["geom"]["synced"]["D2"], tl["D"], atol=1e-6)
        R95 = np.full(tl["V"].shape, np.nan)
        for si, idx in enumerate(idxs):
            if (fid, int(idx)) in r95:
                pid, rr, _ = r95[(fid, int(idx))]
                R95[si, tl["pids"].index(pid)] = rr
        tl["R95"] = R95
        tl["df_sync"] = fcfg["df_sync"]
    meta = {"vectorised_frustum_mismatch_vs_GeoProjector": mism, "build_s": round(time.time() - t0, 1)}
    log(f"timelines built: {meta}")
    if any(mism.values()):
        raise RuntimeError(f"vectorised frustum differs from GeoProjector: {mism}")
    with cache.open("wb") as f:
        pickle.dump(TL, f)
    (TDIR / "timelines_T.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return TL


# ----------------------------------------------------------------------------------------------
# Detection probability P_D(d): logistic in 2D distance, leave-one-flight-out
# ----------------------------------------------------------------------------------------------
def pd_samples(tl, feed):
    F = tl["feeds"][feed]; V = tl["V"]; D = tl["D"]
    disc = np.cumsum(F, 0) > 0
    m = V & (D <= D_NEAR) & disc
    return D[m], F[m].astype(float)


def fit_logistic(d, y, ridge=1e-3):
    X = np.column_stack([np.ones_like(d), d / 100.0])
    w = np.zeros(2)
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-X @ w))
        g = X.T @ (y - p) - ridge * w
        H = -(X.T * (p * (1 - p))) @ X - ridge * np.eye(2)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-10:
            break
    return [float(w[0]), float(w[1])]


def pd_curve(par, D):
    return np.clip(1.0 / (1.0 + np.exp(-(par[0] + par[1] * np.asarray(D) / 100.0))), 0.02, 0.98)


def pd_params(TL, feed):
    """{'_all': in-sample fit, fid: fit on the OTHER flights} (leave-one-flight-out)."""
    S = {tl["fid"]: pd_samples(tl, feed) for tl in TL}
    out = {"_all": fit_logistic(np.concatenate([S[f][0] for f in S]), np.concatenate([S[f][1] for f in S]))}
    for f in S:
        d = np.concatenate([S[g][0] for g in S if g != f]); y = np.concatenate([S[g][1] for g in S if g != f])
        out[f] = fit_logistic(d, y)
    return out


def pd_global(TL, feed):
    """S2's scalar P_D (used by the Bernoulli / persistence comparators, as in S2)."""
    hit = den = 0
    for tl in TL:
        F = tl["feeds"][feed]; V = tl["V"]
        disc = np.cumsum(F, 0) > 0
        m = V & disc & (tl["D"] <= D_NEAR)
        hit += int((F & m).sum()); den += int(m.sum())
    return float(np.clip(hit / max(1, den), 0.05, 0.95))


# ----------------------------------------------------------------------------------------------
# Channel: physical-time GE, identical random stream to s2.channel_masks(kind='T')
# ----------------------------------------------------------------------------------------------
def channel_T(TL, p_loss, TB, n_mc, keep_bursts=False, seed_extra=0):
    rng = np.random.default_rng(77001 + int(p_loss * 1000) * 100 + int(round(TB * 1000)) + seed_extra)
    masks, bursts = [], []
    for _ in range(n_mc):
        fm, bm = {}, {}
        for tl in TL:
            ch = TimeGE(tl["t"][0] - 1.0, tl["t"][-1] + 1.0, p_loss, TB, rng)
            c1 = ch.lost(tl["t"])
            fm[tl["fid"]] = (c1, c1.copy(), ch.lost(tl["pose_t"]))
            if keep_bursts:
                bm[tl["fid"]] = ch.bursts()
        masks.append(fm); bursts.append(bm)
    return (masks, bursts) if keep_bursts else masks


TRACE_SLUG = {"M_20_1RR": "m20_1rr", "M_20_1R": "m20_1r", "M_20_1": "m20_1", "M_1_LiDAR+RGB": "m1_lidar_rgb"}
TRACE_SEEDS = {"aligned": 64100, "shifted": 64200}


def channel_trace(TL, n_mc, mode="aligned", keep_bursts=False):
    """Trace-driven channel (agent C, s64_channel_traces.TraceChannel): replays the measured 1-s GCS->UAV C2
    uplink outage timeline of each flight on the trajectory clock. 'aligned': measured alignment, rollouts
    differ only in the sub-second placement of isolated losses; 'shifted': each rollout and flight applies a
    uniform circular time shift inside the flight window (Monte Carlo variety, loss-range alignment lost).
    The same realisation drops pose packets, datagrams and the R=2 copy (as channel T)."""
    from s64_channel_traces import TraceChannel
    rng = np.random.default_rng(TRACE_SEEDS[mode])
    masks, bursts, pe = [], [], []
    for _ in range(n_mc):
        fm, bm = {}, {}
        for tl in TL:
            t0, t1 = float(tl["t"][0] - 1.0), float(tl["t"][-1] + 1.0)
            sh = float(rng.uniform(0.0, t1 - t0)) if mode == "shifted" else 0.0
            ch = TraceChannel(TRACE_SLUG[tl["fid"]], rng, clock="traj_rel", scope="trajectory",
                              shift_s=sh, wrap=((t0, t1) if mode == "shifted" else None))
            c1 = ch.lost(tl["t"])
            fm[tl["fid"]] = (c1, c1.copy(), ch.lost(tl["pose_t"]))
            pe.append(float(c1.mean()))
            if keep_bursts:
                bm[tl["fid"]] = ch.bursts()
        masks.append(fm); bursts.append(bm)
    return (masks, bursts, float(np.mean(pe))) if keep_bursts else masks


def channel_seed(p_loss, TB, seed_extra=0):
    return 77001 + int(p_loss * 1000) * 100 + int(round(TB * 1000)) + seed_extra


# ----------------------------------------------------------------------------------------------
# Policy simulator: full per-tick displayed state
# ----------------------------------------------------------------------------------------------
def policy_names(alphas=EPIPD_ALPHAS):
    return NINE + ["EpiPD"] + [f"EpiPD_a{a:g}" for a in alphas]


def simulate(TL, masks, cfg, pdp, P_D_glob, alphas=EPIPD_ALPHAS):
    cfg = {**BASE_CFG, **cfg}
    R = len(masks)
    tau_s, k_int = cfg["tau_s"], cfg["k_int"]
    pols = policy_names(alphas)
    out = []
    for tl in TL:
        fid = tl["fid"]; F = tl["feeds"][cfg["feed"]]; t = tl["t"]
        n, P = F.shape
        gkey = "synced" if cfg["sync"] == "synced" else "unsync"
        Vtw = vis_from_geom(tl["geom"][gkey], cfg["margin"])          # twin's frustum at each tick's pose
        if cfg["sync"] == "unsync_authors":
            Vref = vis_from_geom(tl["geom"]["unsync"], 4.0); Dref = tl["D_unsync"]
        else:
            Vref = tl["V"]; Dref = tl["D"]
        Dtw = tl["D"] if gkey == "synced" else tl["D_unsync"]
        par = pdp[fid] if cfg["pd_mode"] == "lofo" else pdp["_all"]
        logmiss = np.log1p(-pd_curve(par, Dtw))                        # (n, P)
        C1 = np.stack([m[fid][0] for m in masks]); C2 = np.stack([m[fid][1] for m in masks])
        PS = np.stack([m[fid][2] for m in masks])
        S = {p: np.empty((R, n, P), np.int8) for p in pols}
        A1 = np.empty((R, n, P), np.float32); A2 = np.empty((R, n, P), np.float32)
        VG = np.empty((R, n, P), bool)
        last_pose = np.zeros(R, int)
        ls1 = np.full((R, P), -np.inf); ls2 = np.full((R, P), -np.inf)
        ev1 = np.zeros((R, P), bool); ev2 = np.zeros((R, P), bool)
        r_b = np.zeros((R, P))
        pf_logL = np.zeros((R, P)); pf_A = np.zeros((R, P)); pf_tl = np.zeros((R, P)); pf_on = np.zeros((R, P), bool)
        Lm = np.zeros((R, P))
        lam = cfg["lam_surv"]; PD = P_D_glob; PFA = s2.P_FA
        for si in range(n):
            ts = t[si]
            pose_ok = ~np.all(PS[:, si, :], axis=1)
            last_pose = np.where(pose_ok, si, last_pose)
            vis_gs = Vtw[last_pose]
            hit1 = F[si][None, :] & ~C1[:, si][:, None]
            ls1 = np.where(hit1, ts, ls1); ev1 |= hit1
            ls2 = np.where(hit1, ts, ls2); ev2 |= hit1
            if si >= k_int:
                rec = (C1[:, si - k_int] & ~C2[:, si])[:, None] & F[si - k_int][None, :]
                tp = t[si - k_int]
                ls2 = np.where(rec & (tp > ls2), tp, ls2); ev2 |= rec
            # Bernoulli existence filter (S2, verbatim logic)
            obs = pose_ok[:, None] & vis_gs & ev1
            new = hit1 & (r_b == 0)
            r_b = np.where(new, 0.5, r_b)
            r_b = r_b * math.exp(-DT * lam)
            r_b = np.where(obs & hit1, r_b * PD / (r_b * PD + (1 - r_b) * PFA + 1e-300), r_b)
            r_b = np.where(obs & ~hit1, r_b * (1 - PD) / (r_b * (1 - PD) + (1 - r_b) * (1 - PFA) + 1e-300), r_b)
            # Persistence filter (S2, verbatim logic)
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
            # Epistemic-PD: log-probability that the detector missed every expected in-FoV tick since the
            # last delivered confirmation (expected = support inside the twin's frustum at the last pose)
            Lm = np.where(hit1, 0.0, Lm + np.where(vis_gs, logmiss[si][None, :], 0.0))
            age1 = ts - ls1; age2 = ts - ls2
            A1[:, si] = age1; A2[:, si] = age2; VG[:, si] = vis_gs
            fresh = age1 <= tau_s
            S["HoldLast"][:, si] = np.where(ev1, LIVE, ABSENT)
            for tau in (2, 5, 10, 30):
                S[f"AoI{tau}"][:, si] = np.where(~ev1, ABSENT, np.where(age1 > tau, DROP, np.where(fresh, LIVE, WARN)))
            epi = np.where(fresh, LIVE, np.where(~vis_gs, RET, WARN))
            S["EpiR1"][:, si] = np.where(~ev1, ABSENT, np.where(age1 > cfg["ret_s"], DROP, epi))
            epi2 = np.where(age2 <= tau_s, LIVE, np.where(~vis_gs, RET, WARN))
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
        out.append(dict(fid=fid, S=S, A1=A1, A2=A2, VG=VG, Vref=Vref, Dref=Dref, t=t))
    return out


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
METRICS = ["live_F_post", "live_F_all", "warn_F_post", "FF", "UNW_all", "UNW_loss", "WARN_F", "NUIS_F", "JUST_F",
           "OOFA", "DEL", "DEL_F", "DEL_O", "UNDISC", "AOII", "ep_n", "ep_warned_pct", "TTW_mean_s",
           "ep_loss_n", "ep_loss_warned_pct", "TTW_loss_mean_s"]
METRIC_DOC = {
    "live_F_post": "% of post-discovery in-FoV support-ticks with a detection delivered within tau_ref (policy-free; Sec. 1b def. (i))",
    "live_F_all": "% of ALL in-FoV support-ticks (never-detected supports count as unconfirmed; Sec. 1b def. (ii))",
    "warn_F_post": "% of post-discovery in-FoV support-ticks displayed with a warning (comparable to S2 'warn_in_fov')",
    "FF": "false freshness: in-FoV, displayed LIVE although nothing delivered within tau_ref (% of all in-FoV support-ticks)",
    "UNW_all": "stale in-FoV support-ticks displayed WITHOUT warning (LIVE, OOF-retained or pending; incl. FF) (% of all in-FoV)",
    "UNW_loss": "subset of UNW_all in which the lossless counterfactual is fresh: the link withheld a confirmation and the display does not say so",
    "WARN_F": "in-FoV support-ticks displayed with a warning (% of all in-FoV)",
    "NUIS_F": "nuisance warnings: in-FoV warning that the same policy also raises on a perfect link (detector-caused) (% of all in-FoV)",
    "JUST_F": "loss-justified warnings: in-FoV warning absent in the lossless counterfactual (% of all in-FoV)",
    "OOFA": "out-of-FoV alarm: support outside the true frustum displayed with an in-frustum warning (% of out-of-FoV support-ticks)",
    "DEL": "deletion of a real support after discovery (% of all support-ticks within 215 m)",
    "DEL_F": "deletion while inside the true frustum (% of in-FoV support-ticks)",
    "DEL_O": "deletion while outside the true frustum (% of out-of-FoV support-ticks)",
    "UNDISC": "support-ticks of supports not (yet) discovered (% of all support-ticks within 215 m; detector/link, not policy)",
    "AOII": "AoII-type share of support-ticks in an unambiguously incorrect presentation: FF or UNW_loss or OOF alarm or deletion",
    "ep_n": "stale in-FoV episodes (onset = first tick with delivered age > tau_ref while the support is in the true FoV)",
    "ep_warned_pct": "% of episodes in which the policy raised a warning before the episode ended",
    "TTW_mean_s": "mean time from episode onset to the first warning (warned episodes)",
    "ep_loss_n": "episodes whose onset is loss-caused (lossless counterfactual still fresh at onset)",
    "ep_loss_warned_pct": "% of loss-caused episodes warned before they ended",
    "TTW_loss_mean_s": "mean time to warning in loss-caused episodes (warned episodes)",
}


def metrics(sim, sim0, pols=None):
    """Per-rollout metric arrays. sim: simulate() output; sim0: lossless counterfactual (R=1) with the same cfg."""
    R = sim[0]["S"]["HoldLast"].shape[0]
    pols = pols or list(sim[0]["S"].keys())
    acc = {p: {k: np.zeros(R) for k in ("n_F", "n_O", "n_U", "n_Fpost", "live_post", "live_all", "warn_post", "FF", "UNW_all",
                                        "UNW_loss", "WARN_F", "NUIS_F", "JUST_F", "OOFA", "DEL", "DEL_F", "DEL_O", "UNDISC",
                                        "AOII", "ep_n", "ep_w", "ttw", "epl_n", "epl_w", "ttwl")} for p in pols}
    ttw_lists = {p: [] for p in pols}
    for f, f0 in zip(sim, sim0):
        near = f["Dref"] <= D_NEAR; inF = f["Vref"] & near; outF = ~f["Vref"] & near
        t = f["t"]
        for p in pols:
            S = f["S"][p]; S0 = f0["S"][p][0]
            A = f["A2"] if p == "EpiR2" else f["A1"]
            A0 = f0["A1"][0]
            a = acc[p]
            disc = S != ABSENT
            stale = A > TAU_REF
            fresh0 = A0 <= TAU_REF
            iF = inF[None]; oF = outF[None]
            warn = S == WARN
            sm = lambda m: m.sum(axis=(1, 2))  # noqa: E731
            a["n_F"] += inF.sum(); a["n_O"] += outF.sum(); a["n_U"] += near.sum()
            a["n_Fpost"] += sm(iF & disc)
            a["live_post"] += sm(iF & disc & ~stale); a["live_all"] += sm(iF & disc & ~stale)
            a["warn_post"] += sm(iF & disc & warn)
            ff = iF & (S == LIVE) & stale
            unw = iF & ((S == LIVE) | (S == RET) | (S == PEND)) & stale
            unwl = unw & fresh0[None]
            a["FF"] += sm(ff); a["UNW_all"] += sm(unw); a["UNW_loss"] += sm(unwl)
            a["WARN_F"] += sm(iF & warn)
            a["NUIS_F"] += sm(iF & warn & (S0 == WARN)[None]); a["JUST_F"] += sm(iF & warn & (S0 != WARN)[None])
            a["OOFA"] += sm(oF & warn)
            drop = S == DROP
            a["DEL"] += sm(near[None] & drop); a["DEL_F"] += sm(iF & drop); a["DEL_O"] += sm(oF & drop)
            a["UNDISC"] += sm(near[None] & ~disc)
            a["AOII"] += sm(near[None] & (ff | unwl | (oF & warn) | drop))
            # episodes / time to warning
            E = iF & disc & stale
            n = E.shape[1]
            on = np.zeros((R, E.shape[2]), bool); t0 = np.zeros_like(on, float); w = np.zeros_like(on); lossep = np.zeros_like(on)
            for si in range(n):
                e = E[:, si]
                start = e & ~on
                t0 = np.where(start, t[si], t0); w = np.where(start, False, w)
                lossep = np.where(start, fresh0[si][None, :], lossep)
                a["ep_n"] += start.sum(1); a["epl_n"] += (start & lossep).sum(1)
                hitw = e & warn[:, si] & ~w
                dt_ = np.where(hitw, t[si] - t0, 0.0)
                a["ep_w"] += hitw.sum(1); a["ttw"] += dt_.sum(1)
                a["epl_w"] += (hitw & lossep).sum(1); a["ttwl"] += np.where(hitw & lossep, dt_, 0.0).sum(1)
                if hitw.any():
                    ttw_lists[p].extend((t[si] - t0[hitw]).tolist())
                w = w | hitw
                on = e
    out = {}
    for p, a in acc.items():
        pc = lambda num, den: 100.0 * num / np.maximum(1, den)  # noqa: E731
        out[p] = {
            "live_F_post": pc(a["live_post"], a["n_Fpost"]), "live_F_all": pc(a["live_all"], a["n_F"]),
            "warn_F_post": pc(a["warn_post"], a["n_Fpost"]),
            "FF": pc(a["FF"], a["n_F"]), "UNW_all": pc(a["UNW_all"], a["n_F"]), "UNW_loss": pc(a["UNW_loss"], a["n_F"]),
            "WARN_F": pc(a["WARN_F"], a["n_F"]), "NUIS_F": pc(a["NUIS_F"], a["n_F"]), "JUST_F": pc(a["JUST_F"], a["n_F"]),
            "OOFA": pc(a["OOFA"], a["n_O"]), "DEL": pc(a["DEL"], a["n_U"]), "DEL_F": pc(a["DEL_F"], a["n_F"]),
            "DEL_O": pc(a["DEL_O"], a["n_O"]), "UNDISC": pc(a["UNDISC"], a["n_U"]), "AOII": pc(a["AOII"], a["n_U"]),
            "ep_n": a["ep_n"], "ep_warned_pct": pc(a["ep_w"], a["ep_n"]),
            "TTW_mean_s": np.where(a["ep_w"] > 0, a["ttw"] / np.maximum(1, a["ep_w"]), np.nan),
            "ep_loss_n": a["epl_n"], "ep_loss_warned_pct": np.where(a["epl_n"] > 0, pc(a["epl_w"], a["epl_n"]), np.nan),
            "TTW_loss_mean_s": np.where(a["epl_w"] > 0, a["ttwl"] / np.maximum(1, a["epl_w"]), np.nan),
            "_den": {"n_F": int(a["n_F"][0]), "n_O": int(a["n_O"][0]), "n_U": int(a["n_U"][0]), "n_Fpost_mean": float(a["n_Fpost"].mean())},
            "_ttw_pooled": np.asarray(ttw_lists[p]),
            "_pooled": {"live_F_post": 100.0 * a["live_post"].sum() / max(1, a["n_Fpost"].sum()),
                        "warn_F_post": 100.0 * a["warn_post"].sum() / max(1, a["n_Fpost"].sum())},
        }
    return out


# ----------------------------------------------------------------------------------------------
# Output analysis helpers
# ----------------------------------------------------------------------------------------------
def ci_mean(x, conf=0.95):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, sd=np.nan, n=0, hw=np.nan)
    m = float(x.mean()); sd = float(x.std(ddof=1)) if n > 1 else 0.0
    h = float(stats.t.ppf(0.5 + conf / 2, n - 1) * sd / math.sqrt(n)) if n > 1 else 0.0
    return dict(mean=m, lo=m - h, hi=m + h, sd=sd, n=n, hw=h)


def fmt_ci(x, nd=2):
    c = ci_mean(x)
    if c["n"] == 0:
        return "n/a"
    if c["hw"] < 10 ** (-nd) / 2:
        return f"{c['mean']:.{nd}f}"
    return f"{c['mean']:.{nd}f} [{c['lo']:.{nd}f}, {c['hi']:.{nd}f}]"


def run_condition(TL, p_loss, TB, cfg, pdp, PDg, n_mc=N_MC, cf_cache=None, alphas=EPIPD_ALPHAS, masks=None):
    """Simulate a channel condition and its lossless counterfactual; return per-rollout metrics."""
    cfg = {**BASE_CFG, **cfg}
    key = json.dumps({k: cfg[k] for k in sorted(cfg)}, sort_keys=True) + str(alphas)
    if cf_cache is not None and key in cf_cache:
        sim0 = cf_cache[key]
    else:
        sim0 = simulate(TL, channel_T(TL, 0.0, 1.0, 1), cfg, pdp, PDg, alphas)
        if cf_cache is not None:
            cf_cache[key] = sim0
    if masks is not None:
        sim = simulate(TL, masks, cfg, pdp, PDg, alphas)
    elif p_loss <= 0:
        sim = sim0 if n_mc == 1 else simulate(TL, channel_T(TL, 0.0, 1.0, n_mc), cfg, pdp, PDg, alphas)
    else:
        sim = simulate(TL, channel_T(TL, p_loss, TB, n_mc), cfg, pdp, PDg, alphas)
    return metrics(sim, sim0), sim, sim0


def env_versions():
    import platform
    import matplotlib
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "platform": platform.platform(), "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def input_hashes():
    paths = [REPRO / "multiflight_detections_lofo.jsonl", FLIGHTS / "corridor_ground_truth.csv",
             HEAVY / "dense_candidates_5hz.json", HEAVY / "dense_detections_geolocated.csv"] + \
            [FLIGHTS_CFG[f]["traj"] for f in FLIGHT_ORDER] + [SCRIPTS / "common.py", SCRIPTS / "s2_twin_recalc.py"]
    return {str(p.relative_to(EVID.parent)): sha256(p) for p in paths}
