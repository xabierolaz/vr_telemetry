# -*- coding: utf-8 -*-
"""S157 (agent V5b) - Channel variants that keep the outage-position structure (REVD-04, REVC-21, REVB-06, REVC-09),
and a GPU re-detection run for the repeatability analysis (REVB-16).

Conditions (fixed here before any output was computed):
  Ctrace        measured C2-uplink outage timeline of each flight WITHOUT the circular shift (s64.TraceChannel,
                trajectory scope, unobservable intervals = loss-free, the s64 default). Video / matched task:
                s20.channel(clip, flight, p = -1, ...) (seed s20.seed_of(clip, -1, 0, mc); rng only places isolated
                sub-second losses). Twin, whole flights: s83.conditions(..., 'Ctrace') = s30.channel_trace('aligned'),
                seed 64100. Code p = -1.
  CGEd          continuous-time GE whose stationary loss probability depends on the horizontal distance d to the
                take-off point: logit pi(d) = c + beta * d / 100 m, beta = 0.941 (s65 binomial GLM with flight fixed
                effects, tables/t_channel_distance_glm.csv, row 'distance'), T_B = 2.392 s (Ccal), and c chosen so
                that the time-weighted mean of pi(d) over the airborne observable intervals of the four flights
                equals the calibrated p = 0.0579 (tables/t_channel_calibration.json, airborne pooled SMM). So CGEd has
                the loss share and the burst length of Ccal and only redistributes the loss along the range.
                Time-inhomogeneous chain: rate G->B = pi(d(t)) / ((1 - pi(d(t))) T_B), rate B->G = 1 / T_B, d(t)
                interpolated from link_trace_<flight>.csv (dist_home_2d_m at the interval mid-points, trajectory
                clock); simulated exactly by uniformisation; initial state ~ Bernoulli(pi(d(t0))).
                One realisation per (flight, replicate r): seed 157000 + 1000 * flight index + r; shared by the twin
                (whole flight), every clip of the flight and both arms of the matched task. Code p = -20.
  Ccell_contig  the Ccell DUCC LTE windows (source 'pooled', the SAME window as s110.cell(flight, r, 'pooled'): same
                seed s99.seed_of, the window draw precedes the in-row placement) with placement='contiguous': the
                lost_r probe slots of every 0.5 s row form ONE block (glued to fully lost neighbouring rows) instead of
                lost_r randomly placed slots (REVC-21). Code p = -11.
  Ccal_rerun    exactly the Ccal rollouts of V4 (same s20 seeds -> identical pictures), but every picture altered by
                loss is detected AGAIN, one picture per GPU batch (V4 detected them in batches of up to 16), with a
                fresh cache. Used only by s159 (GPU non-determinism). Code p = 0.0579.
Video Monte Carlo = s133.rollout (imported, unmodified; s131.channel / s131.CONDS extended in memory), 500 kbps
H.264 and H.265, the 12 neutral clips, 50 replicates per condition. Detections of altered pictures already in V4's
cache (det_mc_<cfg>_500.json, read only) are reused, as V4 would; new pictures are detected with s131.Detector.matched
(the V3 detector is not run: not used here).
Usage (from local_data/evidence_20261028/weights):
  PY s157_v5b_channels.py video --worker k --of 2        # GPU, worker k of 2 (jobs = clips x codecs, round robin)
From evidence_20261028/scripts:
  PY s157_v5b_channels.py check                          # channel checks (CGEd calibration, Ccell_contig windows)
  PY s157_v5b_channels.py score                          # matched-task scoring of the new conditions (CPU)
  PY s157_v5b_channels.py twin                           # whole-flight twin policies under every link (CPU)
  PY s157_v5b_channels.py tables                         # tables/t_v5b_channel_*.csv/.tex
Outputs: local_data/evidence_20261028/V5b/clips/<clip>/mc_<cfg>_500.jsonl, det_new_<cfg>_500.json,
  det_rerun_<cfg>_500.json; V5b/score/score_<clip>.pkl; V5b/twin_channels.pkl; V5b/logs/;
  tables/t_v5b_channel_checks.json, t_v5b_channel_task.csv/.tex, t_v5b_channel_stale.csv, t_v5b_channel_twin.csv/.tex,
  t_v5b_channel_orders.csv, t_v5b_channel_frozen.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import EVID, FLIGHT_ORDER, FLIGHTS_CFG, HEAVY, load_traj, sha256  # noqa: E402

V5B = HEAVY / "V5b"
TABLES = EVID / "tables"
NEW = ("Ctrace", "CGEd", "Ccell_contig")
CODES = {"Ctrace": (-1.0, 0.0), "CGEd": (-20.0, 0.0), "Ccell_contig": (-11.0, 0.0), "Ccal_rerun": (0.0579, 2.3919)}
N_MC = 50
SEED_GED = 157000
TRACE_SLUG = {"M_20_1RR": "m20_1rr", "M_20_1R": "m20_1r", "M_20_1": "m20_1", "M_1_LiDAR+RGB": "m1_lidar_rgb"}


# ----------------------------------------------------------------------------------------------- GE with p(d)
def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def glm_beta():
    g = pd.read_csv(TABLES / "t_channel_distance_glm.csv")
    r = g[g.model == "distance"].iloc[0]
    return float(r.coef), float(r.se_cluster)


def ccal():
    c = json.loads((TABLES / "t_channel_calibration.json").read_text())["airborne"]["pooled"]["smm"]
    return float(c["p_loss"]), float(c["T_B_s"])


def link_trace(fid):
    return pd.read_csv(HEAVY / "C" / f"link_trace_{TRACE_SLUG[fid]}.csv")


_DIST = {}


def dist_fn(fid):
    """d(t) on the trajectory clock: dist_home_2d_m at the mid-points of the 1-s link intervals, linear interpolation,
    clamped at the ends."""
    if fid not in _DIST:
        d = link_trace(fid)
        d = d[np.isfinite(d.dist_home_2d_m) & np.isfinite(d.t_rel_traj_start_s)]
        mid = 0.5 * (d.t_rel_traj_start_s.values + d.t_rel_traj_end_s.values)
        o = np.argsort(mid)
        _DIST[fid] = (mid[o], d.dist_home_2d_m.values[o])
    m, v = _DIST[fid]
    return lambda t: np.interp(t, m, v)


_INTERCEPT = None


def intercept():
    """c such that the dt-weighted mean of expit(c + beta d / 100) over the airborne observable intervals of the four
    flights equals the calibrated p (Ccal)."""
    global _INTERCEPT
    if _INTERCEPT is None:
        from scipy.optimize import brentq
        beta, _ = glm_beta(); p, _ = ccal()
        D, W = [], []
        for fid in FLIGHT_ORDER:
            d = link_trace(fid)
            d = d[d.in_airborne & d.observable & np.isfinite(d.dist_home_2d_m)]
            D.append(d.dist_home_2d_m.values); W.append(d.dt_s.values)
        D = np.concatenate(D); W = np.concatenate(W)
        _INTERCEPT = brentq(lambda c: float((W * _expit(c + beta * D / 100.0)).sum() / W.sum()) - p, -30, 10)
    return _INTERCEPT


def pi_of(fid):
    beta, _ = glm_beta(); c = intercept(); f = dist_fn(fid)
    return lambda t: _expit(c + beta * f(np.asarray(t, float)) / 100.0)


class GEDist:
    """Time-inhomogeneous two-state chain (see module docstring); same interface as common.TimeGE."""

    def __init__(self, fid, t0, t1, rng):
        _, TB = ccal()
        pi = pi_of(fid)
        b = 1.0 / TB
        tt = np.linspace(t0, t1, 4001)
        pmax = float(pi(tt).max())
        lam = pmax / ((1 - pmax) * TB) * 1.05 + b        # uniformisation rate (upper bound of both exit rates)
        t = t0
        state = bool(rng.random() < float(pi(t0)))
        edges, states = [t0], [state]
        while True:
            t += rng.exponential(1.0 / lam)
            if t >= t1:
                break
            if state:
                jump = rng.random() < b / lam
            else:
                p = float(pi(t)); a = p / ((1 - p) * TB)
                jump = rng.random() < a / lam
            if jump:
                state = not state
                edges.append(t); states.append(state)
        self.edges = np.array(edges); self.states = np.array(states, bool)
        self.t0, self.t1 = t0, t1
        ends = np.r_[self.edges[1:], t1]
        self._bad = np.c_[self.edges[self.states], ends[self.states]]
        self.p = float((self._bad[:, 1] - self._bad[:, 0]).sum() / (t1 - t0)) if len(self._bad) else 0.0

    def lost(self, times):
        times = np.asarray(times, float)
        i = np.clip(np.searchsorted(self.edges, times, side="right") - 1, 0, len(self.states) - 1)
        return self.states[i] & (times >= self.t0) & (times < self.t1)

    def bursts(self):
        return [tuple(x) for x in self._bad]


_GED = {}


def ged(fid, r):
    if (fid, r) not in _GED:
        tr = np.array([x["t_rel_s"] for x in load_traj(fid)])
        _GED[(fid, r)] = GEDist(fid, float(tr[0]) - 5.0, float(tr[-1]) + 10.0,
                                np.random.default_rng(SEED_GED + 1000 * FLIGHT_ORDER.index(fid) + int(r)))
    return _GED[(fid, r)]


_CC = {}


def cell_contig(fid, r):
    if (fid, r) not in _CC:
        from s99_cell_trace_channel import CellTraceChannel, flight_window, seed_of
        w0, w1 = flight_window(fid)
        _CC[(fid, r)] = CellTraceChannel(0.0, w1 - w0, np.random.default_rng(seed_of(fid, r, "pooled")), source="pooled",
                                         placement="contiguous")
    return _CC[(fid, r)]


def channel(cond, c, mc):
    """Drop-in for s131.channel for the new conditions (falls back to the original for the V4 ones)."""
    import s131_v4_lib as L
    if cond == "Ctrace":
        from s20_select_clips import channel as ch20
        return ch20(c["clip"], c["flight"], -1.0, 0.0, mc)
    if cond == "CGEd":
        return ged(c["flight"], mc)
    if cond == "Ccell_contig":
        return cell_contig(c["flight"], mc)
    if cond == "Ccal_rerun":
        return _ORIG_CHANNEL("Ccal", c, mc)
    return _ORIG_CHANNEL(cond, c, mc)


_ORIG_CHANNEL = None


def install():
    """Extend s131 in memory (s131 itself is not modified)."""
    global _ORIG_CHANNEL
    import s131_v4_lib as L
    if _ORIG_CHANNEL is None:
        _ORIG_CHANNEL = L.channel
        L.channel = channel
        L.CONDS.update(CODES)
    return L


def twin_masks(TL, cond, n_mc=N_MC):
    """s30.channel_T-compatible masks (whole flights) for the new conditions; also the realised datagram loss."""
    import s30_twin2_core as C
    if cond == "Ctrace":
        mk, _, pe = C.channel_trace(TL, n_mc, "aligned", keep_bursts=True)
        return mk, pe
    masks, pe = [], []
    for r in range(n_mc):
        fm = {}
        for tl in TL:
            ch = ged(tl["fid"], r) if cond == "CGEd" else cell_contig(tl["fid"], r)
            c1 = ch.lost(tl["t"])
            fm[tl["fid"]] = (c1, c1.copy(), ch.lost(tl["pose_t"]))
            pe.append(float(c1.mean()))
        masks.append(fm)
    return masks, float(np.mean(pe))


# ----------------------------------------------------------------------------------------------- checks
def checks():
    out = {}
    beta, se = glm_beta(); p, TB = ccal(); c = intercept()
    out["CGEd"] = {"beta_per_100m": beta, "beta_se_cluster": se, "intercept_c": c, "p_target": p, "T_B_s": TB}
    # mean pi over airborne obs (= p by construction), per flight; share of Bad time beyond 200 m (simulated) vs measured
    meas_ep, sim = [], {}
    for fid in FLIGHT_ORDER:
        d = link_trace(fid)
        a = d[d.in_airborne & d.observable & np.isfinite(d.dist_home_2d_m)]
        pi = _expit(c + beta * a.dist_home_2d_m.values / 100.0)
        tr = d[d.in_trajectory & np.isfinite(d.dist_home_2d_m)]
        pit = _expit(c + beta * tr.dist_home_2d_m.values / 100.0)
        sim[fid] = {"mean_pi_airborne": float((a.dt_s * pi).sum() / a.dt_s.sum()), "mean_pi_trajectory": float((tr.dt_s * pit).sum() / tr.dt_s.sum()),
                    "measured_bad_share_airborne": float(a.bad_time_s.sum() / a.dt_s.sum()),
                    "measured_bad_share_trajectory": float(tr.bad_time_s.sum() / tr.dt_s.sum()),
                    "max_dist_trajectory_m": float(tr.dist_home_2d_m.max())}
        ep = a[a.episode_id >= 0].groupby("episode_id").dist_home_2d_m.first()
        meas_ep += list(ep.values)
    out["CGEd"]["per_flight"] = sim
    # Monte Carlo: realised Bad-time share on the trajectory window and share of Bad time at >= 200 m
    bt, far = [], []
    for fid in FLIGHT_ORDER:
        f = dist_fn(fid)
        for r in range(N_MC):
            ch = ged(fid, r)
            tr = np.array([x["t_rel_s"] for x in load_traj(fid)])
            tt = np.arange(tr[0], tr[-1], 0.01)
            l = ch.lost(tt)
            bt.append((fid, r, float(l.mean()), float((l & (f(tt) >= 200)).sum() / max(1, l.sum()))))
    bt = pd.DataFrame(bt, columns=["flight", "r", "bad_share", "share_bad_ge200m"])
    out["CGEd"]["mc_bad_share_by_flight"] = bt.groupby("flight").bad_share.mean().to_dict()
    out["CGEd"]["mc_share_bad_time_ge200m"] = float(bt.share_bad_ge200m.mean())
    out["CGEd"]["measured_share_episodes_ge200m"] = float(np.mean(np.array(meas_ep) >= 200))
    # Ccell_contig: same windows as the stored Ccell realisations
    from s99_cell_trace_channel import _real_index
    idx = _real_index()
    same, n, pb = 0, 0, []
    for fid in FLIGHT_ORDER:
        for r in range(N_MC):
            ch = cell_contig(fid, r)
            row = idx[(idx.flight == fid) & (idx.replicate == r) & (idx.source == "pooled")].iloc[0]
            n += 1
            same += int(ch.info["src_flight"] == row.src_flight and ch.info["src_link"] == row.src_link and abs(ch.info["src_offset_s"] - row.src_offset_s) < 1e-5 and ch.info["src_lost"] == row.src_lost)
            import s110_cell_channels as CC
            pb.append((ch.p, CC.cell(fid, r, "pooled").p, len(ch.bursts()), len(CC.cell(fid, r, "pooled").bursts())))
    pb = np.array(pb)
    out["Ccell_contig"] = {"same_window_as_Ccell": f"{same}/{n}", "mean_bad_share_contig": float(pb[:, 0].mean()),
                           "mean_bad_share_slots": float(pb[:, 1].mean()), "mean_bursts_contig": float(pb[:, 2].mean()),
                           "mean_bursts_slots": float(pb[:, 3].mean())}
    (TABLES / "t_v5b_channel_checks.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


# ----------------------------------------------------------------------------------------------- video MC (GPU)
def jobs():
    import s131_v4_lib as L
    return [(c["clip"], cfg) for c in L.clips("neutral") for cfg in ("h264", "h265")]


class OneByOne:
    """Detector wrapper: one picture per GPU batch (different batch composition from V4)."""

    def __init__(self, det):
        self.det = det

    def matched(self, frames):
        out = []
        for f in frames:
            out += self.det.matched([f])
        return out

    def v3(self, frames):
        return [[] for _ in frames]


class NoV3:
    def __init__(self, det):
        self.det = det

    def matched(self, frames):
        return self.det.matched(frames)

    def v3(self, frames):
        return [[] for _ in frames]


def run_video_job(cid, cfg, log):
    import s133_v4_video_mc as S133          # imports s21 first: s21 puts the local PyAV build on sys.path
    from s21_encode import AUDecoder, load_stream, packetize, y_of
    import av
    L = install()
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    kbps = 500
    c = L.clip(cid)
    d = V5B / "clips" / cid; d.mkdir(parents=True, exist_ok=True)
    st = load_stream(L.stream_path(c, cfg, kbps))
    tf = L.t_frame(c)
    lossless = json.loads((c["out_dir"] / f"det_lossless_{cfg}_{kbps}.json").read_text())
    dec = AUDecoder(st)
    Y0 = [S133.yh(y_of(dec.decode(k))) for k in range(L.NF)]
    del dec
    det = L.Detector(c["flight"])
    pk = packetize(st, tf, False)
    out = d / f"mc_{cfg}_{kbps}.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(l); done.add((r["cond"], r["mc"]))
            except json.JSONDecodeError:
                pass
    v4mc = json.loads((c["out_dir"] / f"det_mc_{cfg}_{kbps}.json").read_text()) if (c["out_dir"] / f"det_mc_{cfg}_{kbps}.json").exists() else {}
    for group, conds, cache_file, wrap in (("new", NEW, d / f"det_new_{cfg}_{kbps}.json", NoV3),
                                           ("rerun", ("Ccal_rerun",), d / f"det_rerun_{cfg}_{kbps}.json", OneByOne)):
        cache = dict(lossless["det"])
        if group == "new":
            cache.update(v4mc)
        own = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        cache.update(own)
        ctx = {"c": c, "cfg": cfg, "kbps": kbps, "st": st, "pk": pk, "Y0": Y0, "cache": cache, "det": wrap(det), "n_new": 0}
        base = set(lossless["det"]) | (set(v4mc) if group == "new" else set())
        t0 = time.time()
        with out.open("a", encoding="utf-8") as fo:
            for cond in conds:
                for mc in range(N_MC):
                    if (cond, mc) in done:
                        continue
                    fo.write(json.dumps(S133.rollout(ctx, cond, mc)) + "\n"); fo.flush()
                cache_file.write_text(json.dumps({h: v for h, v in ctx["cache"].items() if h not in base or h in own}))
                log(f"{cid} {cfg} {cond}: done ({time.time() - t0:.0f} s, {ctx['n_new']} new pictures)")


def video(a):
    logs = V5B / "logs"; logs.mkdir(parents=True, exist_ok=True)
    fh = (logs / f"s157_video_w{a.worker}.log").open("a", encoding="utf-8")

    def log(*x):
        s = " ".join(str(y) for y in x); print(s, flush=True); fh.write(s + "\n"); fh.flush()
    J = jobs()[a.worker::a.of]
    log(f"worker {a.worker}/{a.of}: {len(J)} jobs")
    for cid, cfg in J:
        run_video_job(cid, cfg, log)
    log("worker done")


# ----------------------------------------------------------------------------------------------- matched scoring (CPU)
def score_clip(cid, conds=("lossless",) + NEW, rerun=False):
    """Trimmed copy of s134.score_clip: main variant only (delta = 0), streams twin / h264_500 / h265_500, det M, 5 Hz,
    identities B and R3 (W0, W1), staleness counts on Q_T. rerun=True scores Ccal_rerun with its own detection cache."""
    import s134_v4_score as S134
    L = install()
    c = L.clip(cid); ctx = S134.Ctx(c)
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[c["flight"]]
    T = S134.twin_obs(ctx, dense)
    twin_t = np.array([x[1] for x in T])
    base = {"clip": cid, "flight": c["flight"], "corridor": c["corridor"]}
    rows = []
    Vq, pids = ctx.V(0.0, 0, None)
    modes = ("R3", "B")
    prims = [ctx.prim(("tw", f), cd, f, H, W, 0) for f, _, cd, H, W in T]
    keys = [f for f, *_ in T]
    items = S134.items_for(ctx, keys, prims, keys, 3840, 2160, modes, 0, None, blind_sig=("twin",))
    twin_res, twin0 = {}, {}
    for cond in conds:
        for mc in range(L.n_rep(cond)):
            lost = L.channel(cond, c, mc).lost(twin_t)
            avail = np.where(lost, np.inf, twin_t)
            res = S134.evaluate(avail, twin_t, ctx.tq, items, Vq, pids, modes=modes)
            for (m, mem), (A, SH) in res.items():
                row = dict(base, stream="twin", arm="twin", cond=cond, mc=mc, ident=m, mem=mem, pkt_loss=float(lost.mean()), **S134.counts_row(A, Vq))
                if mem == "W1":
                    if cond == "lossless":
                        twin0[m] = SH
                    stt = L.stale_stats(SH, Vq, twin0[m])
                    twin_res[(cond, mc, m)] = stt
                    row.update(n_anym=int(stt["anym"].sum()), n_none_live=int(stt["none_live"].sum()),
                               n_none_live_link=int(stt["none_live_link"].sum()))
                rows.append(row)
    d4 = c["out_dir"]; d5 = V5B / "clips" / cid
    for cfg in ("h264", "h265"):
        sname = f"{cfg}_500"
        ll = json.loads((d4 / f"det_lossless_{cfg}_500.json").read_text())
        cache = dict(ll["det"])
        if rerun:
            cache.update(json.loads((d5 / f"det_rerun_{cfg}_500.json").read_text()))
        else:
            if (d4 / f"det_mc_{cfg}_500.json").exists():
                cache.update(json.loads((d4 / f"det_mc_{cfg}_500.json").read_text()))
            if (d5 / f"det_new_{cfg}_500.json").exists():
                cache.update(json.loads((d5 / f"det_new_{cfg}_500.json").read_text()))
        R = {}
        for f in (d4 / f"mc_{cfg}_500.jsonl", d5 / f"mc_{cfg}_500.jsonl"):
            for l in (f.read_text(encoding="utf-8").splitlines() if f.exists() else []):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if r["cond"] in conds:
                    R.setdefault((r["cond"], r["mc"]), r)
        vid0 = {}
        for cond in conds:
            for mc in range(L.n_rep(cond)):
                r = R.get((cond, mc))
                if r is None:
                    continue
                hk = lambda k: r["kh"].get(str(k)) or ll["hash"][k]  # noqa: E731
                age = np.array([np.inf if k < 0 else (L.SAMP[si] - k) / 30.0 for si, k in enumerate(r["k"])])
                disp_stale = age > 1.0 + L.EPS
                keys_v, av_, src = S134.video_obs(r, "5Hz")
                frames = [int(ctx.sf[k]) for k in keys_v]
                hs = [hk(k) for k in keys_v]
                prims_v = [ctx.prim(("v", hh), cache[hh]["M"], fr_, 1280, 720, 0) for hh, fr_ in zip(hs, frames)]
                sig = (sname, "5Hz", tuple(zip(keys_v, hs)))
                it = S134.items_for(ctx, keys_v, prims_v, frames, 1280, 720, modes, 0, None, blind_sig=sig)
                res = S134.evaluate(av_, src, ctx.tq_disp, it, Vq, pids, modes=modes)
                for (m, mem), (A, SH) in res.items():
                    row = dict(base, stream=sname, arm="video", cond=cond, mc=mc, ident=m, mem=mem, pkt_loss=r["pkt_loss"],
                               frozen_pct=r["frozen_pct"], stale_new_pct=r["stale_new_pct"], **S134.counts_row(A, Vq), disp_stale=int(disp_stale.sum()))
                    if mem == "W1":
                        if cond == "lossless":
                            vid0[m] = SH
                        stv = L.stale_stats(SH, Vq, vid0[m])
                        tw = twin_res.get((cond, mc, m))
                        if tw is not None:
                            QT = tw["anym"]
                            row.update(qt_n=int(QT.sum()), qt_twin_nl=int((tw["none_live"] & QT).sum()),
                                       qt_twin_nl_link=int((tw["none_live_link"] & QT).sum()),
                                       qt_vid_stale_disp=int((disp_stale & QT).sum()), qt_vid_nl_link=int((stv["none_live_link"] & QT).sum()))
                    rows.append(row)
    return pd.DataFrame(rows)


def _score_one(args):
    cid, rerun = args
    t0 = time.time()
    if rerun:
        df = score_clip(cid, conds=("lossless", "Ccal_rerun"), rerun=True)
    else:
        df = score_clip(cid)
    out = V5B / "score" / f"score_{cid}{'_rerun' if rerun else ''}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out)
    return cid, rerun, len(df), round(time.time() - t0, 1)


def score(a):
    from concurrent.futures import ProcessPoolExecutor
    import s131_v4_lib as L
    cids = [c["clip"] for c in L.clips("neutral")]
    todo = [(cid, rr) for rr in ((False, True) if not a.only_rerun else (True,)) for cid in cids]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for cid, rr, n, dt in ex.map(_score_one, todo):
            print(f"{cid} rerun={rr}: {n} rows ({dt} s)", flush=True)


# ----------------------------------------------------------------------------------------------- twin (CPU)
def twin(a):
    import s30_twin2_core as C
    import s83_twinB_core as B
    import s140_t5_core as K
    TL, _, pdp, PDg, cal = K.setup(log=lambda *x: None)
    cfg = dict(C.BASE_CFG)
    sim0 = B.sim_blind(TL, B.lossless(TL), cfg, pdp, PDg, alphas=(0.05,))
    res = {}
    for cond in ("C0", "Ccal", "Ctrace_shift", "Ctrace", "CGEd", "Ccell", "Ccell_contig"):
        t0 = time.time()
        if cond == "C0":
            masks, pe = None, 0.0
        elif cond == "Ccal":
            masks, pe = K.masks_for(TL, cal, "Ccal"), None
        elif cond == "Ctrace_shift":
            mk, _, pe = C.channel_trace(TL, C.N_MC, "shifted", keep_bursts=True); masks = mk
        elif cond == "Ccell":
            masks, pe = K.masks_for(TL, cal, "Ccell"), None
        else:
            masks, pe = twin_masks(TL, cond)
        if masks is not None and pe is None:
            pe = float(np.mean([m[f][0].mean() for m in masks for f in m]))
        sim, acc, un = K.run_condition(TL, masks, sim0, cfg, pdp, PDg)
        disp = B.display_tracks(TL, sim, ["EpiR1", "HoldLast", "Bernoulli"])
        # alignment of loss with the passes: datagram loss on all ticks, on ticks with >= 1 support in the reference
        # frustum (U_F ticks), and per flight
        al = {}
        if masks:
            for tl in TL:
                inv = (tl["V"] & (tl["D"] <= C.D_NEAR)).any(1)
                L1 = np.stack([m[tl["fid"]][0] for m in masks])
                al[tl["fid"]] = {"all_ticks": float(L1.mean()), "in_view_ticks": float(L1[:, inv].mean()) if inv.any() else np.nan,
                                 "n_in_view_ticks": int(inv.sum())}
            Lall = np.concatenate([np.stack([m[tl["fid"]][0] for m in masks]) for tl in TL], 1)
            INV = np.concatenate([(tl["V"] & (tl["D"] <= C.D_NEAR)).any(1) for tl in TL])
            al["pooled"] = {"all_ticks": float(Lall.mean()), "in_view_ticks": float(Lall[:, INV].mean()), "n_in_view_ticks": int(INV.sum())}
        res[cond] = {"acc": acc, "un": un, "pe": pe, "disp": disp, "align": al,
                     "per_flight_loss": ({tl["fid"]: float(np.mean([m[tl["fid"]][0].mean() for m in masks])) for tl in TL} if masks else {})}
        print(f"{cond}: datagram loss {pe:.4f} ({time.time() - t0:.1f} s)", flush=True)
    V5B.mkdir(parents=True, exist_ok=True)
    with (V5B / "twin_channels.pkl").open("wb") as f:
        pickle.dump(res, f)


# ----------------------------------------------------------------------------------------------- tables
def _boot_clip(df_num, df_den, B_=2000, seed=157157):
    """Two-stage bootstrap (clips x replicates) of a pooled ratio; inputs are (clips x reps) arrays."""
    rng = np.random.default_rng(seed)
    K, R = df_num.shape
    WC = rng.multinomial(K, np.full(K, 1 / K), size=B_).astype(float)
    WR = rng.multinomial(R, np.full(R, 1 / R), size=B_).astype(float) if R > 1 else np.ones((B_, 1))
    num = np.einsum("bk,kr,br->b", WC, df_num, WR); den = np.einsum("bk,kr,br->b", WC, df_den, WR)
    v = 100 * num / np.maximum(den, 1e-12)
    return np.percentile(v, [2.5, 97.5])


def tables(a):
    import s131_v4_lib as L
    install()
    cids = [c["clip"] for c in L.clips("neutral")]
    new = pd.concat([pd.read_pickle(V5B / "score" / f"score_{c}.pkl") for c in cids], ignore_index=True)
    v4 = pd.concat([pd.read_pickle(L.V4 / "score" / f"score_{c}.pkl") for c in cids], ignore_index=True)
    v4 = v4[(v4.variant == "main") & (v4.det == "M") & (v4.rate == "5Hz") & v4.stream.isin(["twin", "h264_500", "h265_500"]) & v4.ident.isin(["B", "R3"])]
    # check: our lossless rows equal V4's
    k = ["clip", "stream", "ident", "mem"]
    a0 = new[new.cond == "lossless"].set_index(k)[["pairs", "tp", "fa", "n"]].sort_index()
    b0 = v4[v4.cond == "lossless"].set_index(k)[["pairs", "tp", "fa", "n"]].sort_index()
    chk = {"lossless_rows_equal_V4": bool((a0 - b0.loc[a0.index]).abs().to_numpy().max() == 0), "n_lossless_rows": int(len(a0))}
    allr = pd.concat([v4.assign(src="V4"), new[new.cond != "lossless"].assign(src="V5b")], ignore_index=True)
    CONDL = ["lossless", "Ccal", "Ctrace_shift", "Ctrace", "CGEd", "Ccell", "Ccell_contig", "C1"]
    rows, srows, frows = [], [], []
    for cond in CONDL:
        g = allr[allr.cond == cond]
        if not len(g):
            continue
        for ident, mem in (("B", "W1"), ("R3", "W0")):
            gg = g[(g.ident == ident) & (g.mem == mem)]
            rec = {"condition": cond, "ident_mem": f"{ident}/{mem}"}
            arr = {}
            for s in ("twin", "h264_500", "h265_500"):
                x = gg[gg.stream == s]
                piv_tp = x.pivot_table(index="clip", columns="mc", values="tp", aggfunc="sum").loc[cids].to_numpy(float)
                piv_p = x.pivot_table(index="clip", columns="mc", values="pairs", aggfunc="sum").loc[cids].to_numpy(float)
                arr[s] = (piv_tp, piv_p)
                rr = 100 * piv_tp.sum(0) / piv_p.sum(0)
                rec[f"recall_{s}"] = float(rr.mean())
                rec[f"recall_{s}_ci_chan"] = float(1.96 * rr.std(ddof=1) / math.sqrt(len(rr))) if len(rr) > 1 else 0.0
                if "pkt_loss" in x:
                    rec[f"pkt_loss_{s}"] = float(x.pkt_loss.mean()) if x.pkt_loss.notna().any() else np.nan
            for s in ("h264_500", "h265_500"):
                dtp = arr["twin"][0] - arr[s][0]
                dd = 100 * dtp.sum(0) / arr["twin"][1].sum(0)
                rec[f"diff_twin_{s}"] = float(dd.mean())
                rec[f"diff_twin_{s}_ci_chan"] = float(1.96 * dd.std(ddof=1) / math.sqrt(len(dd))) if len(dd) > 1 else 0.0
                rng = np.random.default_rng(135136)
                K_, R_ = dtp.shape
                WC = rng.multinomial(K_, np.full(K_, 1 / K_), size=2000).astype(float)
                WR = rng.multinomial(R_, np.full(R_, 1 / R_), size=2000).astype(float) if R_ > 1 else np.ones((2000, 1))
                v = 100 * np.einsum("bk,kr,br->b", WC, dtp, WR) / np.maximum(np.einsum("bk,kr,br->b", WC, arr["twin"][1], WR), 1e-12)
                rec[f"diff_twin_{s}_clip_lo"], rec[f"diff_twin_{s}_clip_hi"] = [float(q) for q in np.percentile(v, [2.5, 97.5])]
                per = 100 * dtp.mean(1) / np.maximum(arr["twin"][1].mean(1), 1e-12)
                rec[f"clips_twin_leads_{s}"] = int((per > 1e-9).sum()); rec[f"clips_twin_trails_{s}"] = int((per < -1e-9).sum())
            rows.append(rec)
        # staleness on Q_T (B, W1)
        gg = g[(g.ident == "B") & (g.mem == "W1") & (g.arm == "video")]
        for s in ("h264_500", "h265_500"):
            x = gg[gg.stream == s]
            if "qt_n" not in x or x.qt_n.isna().all():
                continue
            pv = lambda col: x.pivot_table(index="clip", columns="mc", values=col, aggfunc="sum").loc[cids].to_numpy(float)  # noqa: E731
            n_, tw, vd = pv("qt_n"), pv("qt_twin_nl_link"), pv("qt_vid_stale_disp")
            twr = 100 * tw.sum(0) / n_.sum(0); vdr = 100 * vd.sum(0) / n_.sum(0)
            srows.append({"condition": cond, "video": s, "twin_link_stale_pct": float(twr.mean()), "video_disp_stale_pct": float(vdr.mean()),
                          "diff_twin_minus_video": float((twr - vdr).mean()),
                          "diff_ci_chan": float(1.96 * (twr - vdr).std(ddof=1) / math.sqrt(len(twr))) if len(twr) > 1 else 0.0,
                          "twin_ci_clip": [float(q) for q in _boot_clip(tw, n_)], "video_ci_clip": [float(q) for q in _boot_clip(vd, n_)],
                          "QT_instants_per_rep": float(n_.sum(0).mean())})
        # frozen share (video, per instant; mean over clips and replicates)
        for s in ("h264_500", "h265_500"):
            x = g[(g.stream == s) & (g.ident == "B") & (g.mem == "W1")]
            if "frozen_pct" in x and x.frozen_pct.notna().any():
                pf = x.pivot_table(index="clip", columns="mc", values="frozen_pct").loc[cids].to_numpy(float).mean(0)
                frows.append({"condition": cond, "video": s, "frozen_pct": float(pf.mean()),
                              "ci_chan": float(1.96 * pf.std(ddof=1) / math.sqrt(len(pf))) if len(pf) > 1 else 0.0,
                              "pkt_loss_pct": float(100 * x.pkt_loss.mean())})
    # frozen for V4 conditions: from the V4 mc files (V4 score pickles do not keep frozen_pct)
    for cond in ("lossless", "Ccal", "Ctrace_shift", "Ccell", "C1"):
        for cfg in ("h264", "h265"):
            fz, pl = [], []
            for c in L.clips("neutral"):
                for l in (c["out_dir"] / f"mc_{cfg}_500.jsonl").read_text(encoding="utf-8").splitlines():
                    r = json.loads(l)
                    if r["cond"] == cond:
                        fz.append((c["clip"], r["mc"], r["frozen_pct"])); pl.append(r["pkt_loss"])
            f_ = pd.DataFrame(fz, columns=["clip", "mc", "f"]).pivot_table(index="clip", columns="mc", values="f").mean(0).to_numpy()
            frows.append({"condition": cond, "video": f"{cfg}_500", "frozen_pct": float(f_.mean()),
                          "ci_chan": float(1.96 * f_.std(ddof=1) / math.sqrt(len(f_))) if len(f_) > 1 else 0.0, "pkt_loss_pct": float(100 * np.mean(pl))})
    T = pd.DataFrame(rows); S = pd.DataFrame(srows); F = pd.DataFrame(frows).drop_duplicates(["condition", "video"], keep="last")
    T.to_csv(TABLES / "t_v5b_channel_task.csv", index=False, float_format="%.4f")
    S.to_csv(TABLES / "t_v5b_channel_stale.csv", index=False, float_format="%.4f")
    F.to_csv(TABLES / "t_v5b_channel_frozen.csv", index=False, float_format="%.4f")
    twin_tables(chk)
    (TABLES / "t_v5b_channel_checks_scoring.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    print(T.to_string()); print(S.to_string()); print(F.to_string()); print(chk)


def twin_tables(chk):
    import s83_twinB_core as B
    import s140_t5_core as K
    import s141_t5_uncertainty as U
    res = pickle.loads((V5B / "twin_channels.pkl").read_bytes())
    TL, _, _, _, _ = K.setup(log=lambda *x: None)
    sup, ph = K.cluster_layout(TL)
    rows, orows = [], []
    POLS = ["HoldLast", "AoI2", "AoI30", "EpiR1", "EpiPD", "Bernoulli"]
    METS = ["live_F_post", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "ep_loss_warned_pct"]
    for cond, r in res.items():
        acc, un = r["acc"], r["un"]
        R = acc["EpiR1"]["n_F"].shape[0]
        for p in POLS:
            pr = B.per_rollout(acc[p])
            rec = {"condition": cond, "policy": p, "datagram_loss_pct": 100 * r["pe"]}
            for m in METS:
                x = pr[m]; x = x[np.isfinite(x)]
                rec[m] = float(np.mean(x)) if len(x) else np.nan
                rec[m + "_ci"] = float(1.96 * np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0
            rec["PH_unwarned_s"] = float((un[p]["s_unw"][0].sum(1) + un[p]["s_unw"][1].sum(1)).mean())
            if p in r["disp"]:
                rec["phantom_share_displayed_215_pct"] = float(np.mean(r["disp"][p]["phantom"]["share_of_displayed_215"]))
            rows.append(rec)
        # paired orders on the same draw (pass bootstrap, as s141): the claims of Table 'orders'
        X = K.big_matrix(acc, un, R)
        st = K.strata(acc, sup, ph)
        WC, WR = K.weights("pass", st, None, R, seed=141157)
        Sb = K.weighted_sums(X, WC, WR)
        Wp, Rp = K.weights("point", st, None, R)
        Sp = K.weighted_sums(X, Wp, Rp)
        mb = U.all_metrics(Sb, R); mp = U.all_metrics(Sp, R)
        for (q, p_, m, sgn) in (("HoldLast", "EpiR1", "UNW_all", 1), ("HoldLast", "EpiR1", "UNW_loss", 1), ("Bernoulli", "EpiR1", "UNW_all", 1),
                                ("Bernoulli", "EpiR1", "NUIS_F", -1), ("Bernoulli", "EpiR1", "OOFA", 1), ("AoI30", "Bernoulli", "OOFA", 1),
                                ("AoI30", "Bernoulli", "DEL", -1), ("AoI30", "EpiR1", "NUIS_F", 1)):
            dpt = float(mp[q][m][0] - mp[p_][m][0]); db = mb[q][m] - mb[p_][m]
            lo, hi = np.nanpercentile(db, [2.5, 97.5])
            orows.append({"condition": cond, "claim": f"{q} - {p_}, {m}", "claimed_sign": sgn, "diff_pp": dpt, "pass_lo": float(lo), "pass_hi": float(hi),
                          "sign_kept": bool(np.sign(dpt) == sgn), "survives_pass": bool((lo > 0) if sgn > 0 else (hi < 0))})
        cnt = U.counts(Sp, R)
        for x, y in (("EpiR1", "HoldLast"), ("EpiPD", "EpiR1")):
            rows.append({"condition": cond, "policy": f"breakeven {x}/{y} (d=1)", "UNW_all": float(U.breakeven(cnt, x, y, 1.0)[0])})
        # Pareto (4 objectives, means): dominated policies
        objs = ("UNW_all", "NUIS_F", "OOFA", "DEL")
        M = {p: [mp[p][o][0] for o in objs] for p in K.COST_POLS}
        dom = [p for p in M if any(all(M[q][i] <= M[p][i] + 1e-12 for i in range(4)) and any(M[q][i] < M[p][i] - 1e-9 for i in range(4)) for q in M if q != p)]
        rows.append({"condition": cond, "policy": "Pareto: dominated on means (4 obj.)", "UNW_all": np.nan, "note": ";".join(dom) or "none"})
    arows = [{"condition": cond, "flight": f, **v} for cond, r in res.items() for f, v in r.get("align", {}).items()]
    pd.DataFrame(arows).to_csv(TABLES / "t_v5b_channel_alignment.csv", index=False, float_format="%.5f")
    pd.DataFrame(rows).to_csv(TABLES / "t_v5b_channel_twin.csv", index=False, float_format="%.4f")
    pd.DataFrame(orows).to_csv(TABLES / "t_v5b_channel_orders.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(orows).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "video", "score", "twin", "tables"])
    ap.add_argument("--worker", type=int, default=0); ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--only-rerun", action="store_true")
    a = ap.parse_args()
    {"check": lambda a: checks(), "video": video, "score": score, "twin": twin, "tables": tables}[a.what](a)


if __name__ == "__main__":
    main()
