# -*- coding: utf-8 -*-
"""S150 (agent V5a) - CPU re-scoring of the V4 matched task (REVB-03/05/10/15, REVC-03/10, REVD-07/12/14).

Reads ONLY V4 intermediates (s132 detector passes, s133 rollouts, S1 candidates) and the s131/s134 definitions, which are
imported, not modified. No detector is run. Outputs: local_data/evidence_20261028/V5a/score/r150_<clip>.pkl.
Usage (from evidence_20261028/scripts):  PY s150_v5a_rescore.py [--workers 3] [--clips ...] [--tile13]

Analyses (column 'analysis'):
  'rad'   Identity radius (REVB-05, REVD-07). Blind tracks with consolidation radius Rc and Hungarian assignment radius
          Ra (s83.hungarian_two_stage logic, two stages, tracks >= 3 members first; duplicate = unassigned within the
          gate of its nearest support; phantom otherwise): joint Rc = Ra in {25, 35, 50, 75} m, Rc = 35 with
          Ra in {25, 50, 75}, Ra = 35 with Rc in {25, 50, 75}, and 'r95c': Rc = 35 and a per-track gate equal to the
          split-conformal R95(d) = 2.08 (15 + 0.13 d), d = median horizontal range of the track's members.
          Every row also carries a GRADED credit (tpg, ovg): an attributed track at distance e from its support earns
          exp(-e^2 / (2 sigma^2)), sigma = R95c(d)/2.4477 (2-D Gaussian whose 95 % radius is the conformal R95(d)); a
          support shown by several tracks earns the largest credit. Graded recall = sum tpg / pairs. 'rad35' reproduces
          s134 (checked in s153).
          Streams twin, h264_500, h265_500 (det M, 5 Hz, delta 0); conditions lossless, Ccal, Ccell; memory W0, W1.
  'main'  B (35 m) and R3 items on every condition (lossless, Ccal, Ccell, Ctrace_shift, C1), W0/W1: validation against
          the V4 rows and the inputs of the symmetric staleness.
  'shap'  Factorial of the scoring factors of the video arm on Ccal, 500 kbps, neutral AND secondary clips: detector
          configuration (V3 = YOLOE-26s-seg, conf 0.06, imgsz 640, every box, no horizon/range gate | M = matched),
          detection rate (10 | 5 Hz), identity (R3 | B), memory (W0 | W1), frustum margin (delta 4 | 0 deg). V3 with B
          (not in V4): every V3 box with a valid A4 geolocation (ray meets the ground within 220 m; no horizon/range gate,
          as V3 had none) is an observation of the blind consolidation (35 m); the items of a picture are those of its boxes.
  'pose'  In-band pose (REVB-15, REVD-12). The video's geolocation uses the pose of the displayed picture's source frame.
          Variant: that pose travels with the frame as an SEI/metadata NAL in front of slice 0 of the access unit (the
          s21.load_stream 'prefix' convention), lost iff slice 0 of frame k is lost under the same realisation (CRN;
          a separate per-frame pose datagram sent at t_frame[k] would be lost iff the first packet of slice 0 is). 'drop': a picture whose pose was lost gives no observation; 'hold': it is geolocated
          (and associated) with the latest received pose of an earlier frame. Frame 0 is pre-roll (pose delivered).
          det M, 5 Hz, delta 0, B and R3, W0/W1, conditions lossless, Ccal, Ccell, C1.
Staleness (table 'stale', one row per (clip, video stream, cond, mc, ident) with W1), on SYMMETRIC instant sets:
  Q_ref : instants with >= 1 support in the reference frustum (delta 0) - defined by geometry only;
  Q_any : instants with >= 1 in-view support already discovered by EITHER arm in this replicate (own lossy runs).
  Per arm: nl = no in-view support (Q_ref) / no discovered-by-either in-view support (Q_any) shown; nl_link = nl and the
  SAME arm's lossless run shows one; pairs: link_pairs = in-view pairs shown by the lossless run and not under loss.
  Also the V4 Q_T counts (instants with an in-view support discovered by the twin) for the check against t_v4_stale, the
  displayed-picture age > 1 s on Q_ref / Q_any, and the stationary-CTMC prediction of link staleness (sum over the
  instants with lossless live of P(every lossless observation of an in-view support in (t-1, t] was sent in Bad)) for the
  GE conditions: P = p prod_j [p + (1 - p) exp(-(s_{j+1} - s_j)/tau_c)], tau_c = T_B (1 - p).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s131_v4_lib as L  # noqa: E402
import s134_v4_score as SC  # noqa: E402  (its import also installs its V3 adapter on s131; not used here)
import s40_geo_core as G40  # noqa: E402
from common import FLIGHTS_CFG, HEAVY, dist_2d_m  # noqa: E402
from s21_encode import N_SL, load_stream, packetize, slice_loss  # noqa: E402

V5A = HEAVY / "V5a"
FPS = 30.0
K95 = math.sqrt(-2.0 * math.log(0.05))          # 2.4477
RC_SET = (35.0, 25.0, 50.0, 75.0)
RAD_VARIANTS = [("rad35", 35.0, 35.0, "fixed"), ("rad25", 25.0, 25.0, "fixed"), ("rad50", 50.0, 50.0, "fixed"),
                ("rad75", 75.0, 75.0, "fixed"), ("c35a25", 35.0, 25.0, "fixed"), ("c35a50", 35.0, 50.0, "fixed"),
                ("c35a75", 35.0, 75.0, "fixed"), ("c25a35", 25.0, 35.0, "fixed"), ("c50a35", 50.0, 35.0, "fixed"),
                ("c75a35", 75.0, 35.0, "fixed"), ("r95c", 35.0, None, "r95c")]
RAD_CONDS = ("lossless", "Ccal", "Ccell")
ALL_CONDS = ("lossless", "Ccal", "Ccell", "Ctrace_shift", "C1")
POSE_CONDS = ("lossless", "Ccal", "Ccell", "C1")
MEMS = ("W0", "W1")


def r95c(d):
    return 2.08 * (15.0 + 0.13 * np.asarray(d, float))


# ------------------------------------------------------------------------------------------------ identity
def consolidate(obs, fid, Rc):
    """obs: list of (key, prim) in arrival order; prim has det, lat, lon, d_h. s40.consolidate_tracks (min_obs 1)."""
    corr = FLIGHTS_CFG[fid]["corridor"]
    o = [{"corridor": corr, "flight_id": fid, "frame": i, "detector": pr["det"], "lat": pr["lat"], "lon": pr["lon"],
          "r95": G40.r95_authors(pr["d_h"]), "key": key, "d_h": pr["d_h"]} for i, (key, pr) in enumerate(obs)]
    return G40.consolidate_tracks(o, gate_radius_m=Rc, min_obs=1) if o else []


def hung2(nobs, D, gate):
    """s83.hungarian_two_stage with a per-track gate (identical to s83 for a constant gate of 35 m)."""
    from scipy.optimize import linear_sum_assignment
    out = {}
    T, P = D.shape
    for stage in (0, 1):
        ti = [i for i in range(T) if ((nobs[i] >= 3) if stage == 0 else (i not in out))]
        si = [k for k in range(P) if k not in out.values()]
        if not ti or not si:
            continue
        Cm = D[np.ix_(ti, si)]
        Cg = np.where(Cm <= gate[ti][:, None], Cm, 1e6)
        r, c = linear_sum_assignment(Cg)
        for a, b in zip(r, c):
            if Cg[a, b] < 1e6:
                out[ti[a]] = si[b]
    return out


def roles(trk, fid, Ra, mode):
    """-> key2t, role, of, credit, dist (per track)."""
    corr = FLIGHTS_CFG[fid]["corridor"]
    sup = G40.GT_BY_CORR[corr]
    if not trk:
        return {}, [], [], [], []
    D = np.array([[dist_2d_m(t["lat"], t["lon"], s["lat"], s["lon"])[0] for s in sup] for t in trk])
    dbar = np.array([float(np.median([m["d_h"] for m in t["members"]])) for t in trk])
    gate = r95c(dbar) if mode == "r95c" else np.full(len(trk), float(Ra))
    assign = hung2([t["n_obs"] for t in trk], D, gate)
    sig = r95c(dbar) / K95
    role, of, cred, dist = [], [], [], []
    for j in range(len(trk)):
        if j in assign:
            k = assign[j]; role.append("assigned")
        else:
            k = int(np.argmin(D[j]))
            role.append("duplicate" if D[j, k] <= gate[j] else "phantom")
        if role[-1] == "phantom":
            of.append(""); cred.append(0.0); dist.append(float(D[j].min()))
        else:
            of.append(sup[k]["id"]); cred.append(float(math.exp(-0.5 * (D[j, k] / sig[j]) ** 2))); dist.append(float(D[j, k]))
    key2t = {m["key"]: j for j, t in enumerate(trk) for m in t["members"]}
    return key2t, role, of, cred, dist


def b_items(obs_keys_per_o, trk_roles):
    """obs_keys_per_o: per observation the list of member keys (one for single-box observations). -> list of item lists."""
    key2t, role, of, cred, _ = trk_roles
    out = []
    for ks in obs_keys_per_o:
        its = []
        for k in ks:
            if k is None or k not in key2t:
                continue
            j = key2t[k]
            its.append((("F", ("T", j)), 0.0) if role[j] == "phantom" else (("S", of[j], j), cred[j]))
        out.append(its)
    return out


# ------------------------------------------------------------------------------------------------ scoring
def score_multi(S, items, Vq, pidx):
    Q, P = Vq.shape
    A = {k: np.zeros(Q) for k in ("tp", "ov", "fa", "dup", "n", "tpg", "ovg")}
    SH = np.zeros((Q, P), bool)
    for q in range(Q):
        its = {}
        for o in S[q]:
            for it, cr in items[o]:
                if cr > its.get(it, -1.0):
                    its[it] = cr
        if not its:
            continue
        sup, supc, fa = {}, {}, 0
        for it, cr in its.items():
            if it[0] == "F":
                fa += 1
            else:
                s = it[1]; sup[s] = sup.get(s, 0) + 1; supc[s] = max(supc.get(s, 0.0), cr)
        for s in sup:
            j = pidx[s]
            if Vq[q, j]:
                A["tp"][q] += 1; A["tpg"][q] += supc[s]
            else:
                A["ov"][q] += 1; A["ovg"][q] += supc[s]
            SH[q, j] = True
        A["fa"][q] = fa; A["dup"][q] = sum(v - 1 for v in sup.values()); A["n"][q] = len(its)
    return A, SH


def counts(A, Vq):
    return {"pairs": int(Vq.sum()), "tp": int(A["tp"].sum()), "ov": int(A["ov"].sum()), "fa": int(A["fa"].sum()),
            "dup": int(A["dup"].sum()), "n": int(A["n"].sum()), "inst_fa": int((A["fa"] > 0).sum()), "n_inst": int(len(A["tp"])),
            "tpg": float(A["tpg"].sum()), "ovg": float(A["ovg"].sum())}


def shown(avail, src, tq, mem):
    return L.shown_sets(np.asarray(avail, float), np.asarray(src, float), None, tq, mem)


def p_all_bad(times, p, tb):
    """Stationary two-state CTMC: P(Bad at every time in `times`)."""
    s = np.sort(np.asarray(times, float))
    tc = tb * (1.0 - p)
    return float(p * np.prod(p + (1.0 - p) * np.exp(-np.diff(s) / tc))) if len(s) else 0.0


def live_obs_times(S0, items0, src0, Vq, pidx):
    """Per instant: source times of the observations shown at q (W1) that carry an in-view support item."""
    out = []
    for q in range(Vq.shape[0]):
        ts = []
        for o in S0[q]:
            if any(it[0] == "S" and Vq[q, pidx[it[1]]] for it, _ in items0[o]):
                ts.append(src0[o])
        out.append(ts)
    return out


# ------------------------------------------------------------------------------------------------ per clip
def run_clip(cid, tile13=False):
    t0 = time.time()
    if tile13:
        import s152_v5a_tile13 as T13
        T13.register()
    c = L.clip(cid); ctx = SC.Ctx(c); fid = c["flight"]
    import json
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[fid]
    T = SC.twin_obs(ctx, dense)
    V0, pids = ctx.V(0.0, 0, None); V4m, _ = ctx.V(4.0, 0, None)
    pidx = {p: j for j, p in enumerate(pids)}
    base = {"clip": cid, "kind": c["kind"], "flight": fid, "corridor": c["corridor"]}
    rows, srows, trows = [], [], []
    neutral = c["kind"] == "neutral"
    mount, dtg = L.gcal()
    cfg = FLIGHTS_CFG[fid]

    # ---------------------------------------------------------------- twin
    tw_keys = [f for f, *_ in T]
    tw_prims = [ctx.prim(("tw", f), cd, f, H, W, 0) for f, _, cd, H, W in T]
    tw_t = np.array([x[1] for x in T])
    tw_obs = [(k, p) for k, p in zip(tw_keys, tw_prims) if p is not None]
    tw_items = {}
    trk_by_rc = {rc: consolidate(tw_obs, fid, rc) for rc in RC_SET}
    for vn, rc, ra, mode in RAD_VARIANTS:
        tr = roles(trk_by_rc[rc], fid, ra, mode)
        tw_items[("B", vn)] = b_items([[k] if p is not None else [] for k, p in zip(tw_keys, tw_prims)], tr)
        trows.append(dict(base, arm="twin", stream="twin", variant=vn, n_tracks=len(tr[1]), assigned=tr[1].count("assigned"),
                          duplicate=tr[1].count("duplicate"), phantom=tr[1].count("phantom"),
                          supports="|".join(sorted({o for o, r in zip(tr[2], tr[1]) if r == "assigned"})),
                          mean_dist_assigned=float(np.mean([d for d, r in zip(tr[4], tr[1]) if r == "assigned"])) if "assigned" in tr[1] else np.nan))
    r3 = []
    for k, p in zip(tw_keys, tw_prims):
        if p is None:
            r3.append([]); continue
        sid = L.assoc(fid, k, p["xyxy"], 3840, 2160, 3.0, 0, None)
        r3.append([(("S", sid), 1.0)] if sid else [(("F", ("O", k)), 0.0)])
    tw_items[("R3", "main")] = r3
    twSH = {}
    tw_live0 = {}
    for cond in ALL_CONDS:
        for mc in range(L.n_rep(cond)):
            lost = L.channel(cond, c, mc).lost(tw_t)
            avail = np.where(lost, np.inf, tw_t)
            for mem in MEMS:
                S = shown(avail, tw_t, ctx.tq, mem)
                for (ident, vn), its in tw_items.items():
                    if vn != "rad35" and vn != "main" and cond not in RAD_CONDS:
                        continue
                    A, SH = score_multi(S, its, V0, pidx)
                    rows.append(dict(base, analysis="rad" if ident == "B" else "main", stream="twin", arm="twin", det="M", rate="5Hz",
                                     variant=vn, delta=0, cond=cond, mc=mc, ident=ident, mem=mem, **counts(A, V0)))
                    if mem == "W1" and vn in ("rad35", "main"):
                        twSH[(cond, mc, ident)] = SH
                        if cond == "lossless":
                            tw_live0[ident] = live_obs_times(S, its, tw_t, V0, pidx)

    # ---------------------------------------------------------------- video
    d = c["out_dir"]
    kbps = 500
    for vcfg in ("h264", "h265"):
        sname = f"{vcfg}_{kbps}"
        ll = json.loads((d / f"det_lossless_{vcfg}_{kbps}.json").read_text())
        cache = dict(ll["det"])
        mp = d / f"det_mc_{vcfg}_{kbps}.json"
        if mp.exists():
            cache.update(json.loads(mp.read_text()))
        R = {}
        for l in (d / f"mc_{vcfg}_{kbps}.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            R.setdefault((r["cond"], r["mc"]), r)
        bcache, gcache = {}, {}
        vSH0, v_live0 = {}, {}
        pk = packetize(load_stream(L.stream_path(c, vcfg, kbps)), ctx.tf, False)

        def v3_geo(hh, bi, fr, box):
            k = (hh, bi, fr)
            if k not in gcache:
                p = G40.pose(fid, int(fr), dtg[fid])
                g = G40.geolocate([float(v) for v in box], "full_box", p, mount[fid], cfg["terrain_msl"], cfg["h_top_m"], 1280, 720, "A4")
                gcache[k] = None if g is None else {"det": "YOLOE-26s-seg", "lat": g["lat"], "lon": g["lon"], "d_h": g["d_h"]}
            return gcache[k]

        def m_items(keys, hs, frames, pframes, rc_list, variants, with_r3=True, sig_extra=()):
            """items of the matched detector for observations (keys, hashes); pframes = frame whose pose is used (None: no pose)."""
            prims = [None if pf is None else ctx.prim(("v", hh), cache[hh]["M"], pf, 1280, 720, 0) for hh, pf in zip(hs, pframes)]
            ob = [(k, p) for k, p in zip(keys, prims) if p is not None]
            sig = (sname, tuple(keys), tuple(hs), tuple(pframes)) + tuple(sig_extra)
            out = {}
            trks = {}
            for rc in rc_list:
                kk = sig + ("trk", rc)
                if kk not in bcache:
                    bcache[kk] = consolidate(ob, fid, rc)
                trks[rc] = bcache[kk]
            for vn, rc, ra, mode in variants:
                out[("B", vn)] = b_items([[k] if p is not None else [] for k, p in zip(keys, prims)], roles(trks[rc], fid, ra, mode))
            if with_r3:
                r3_ = []
                for k, p, pf in zip(keys, prims, pframes):
                    if p is None:
                        r3_.append([]); continue
                    sid = L.assoc(fid, pf, p["xyxy"], 1280, 720, 3.0, 0, None)
                    r3_.append([(("S", sid), 1.0)] if sid else [(("F", ("O", k)), 0.0)])
                out[("R3", "main")] = r3_
            return out

        for cond in ALL_CONDS:
            for mc in range(L.n_rep(cond)):
                r = R.get((cond, mc))
                if r is None:
                    continue
                hk = lambda k: r["kh"].get(str(k)) or ll["hash"][k]  # noqa: E731
                age = np.array([np.inf if k < 0 else (L.SAMP[si] - k) / FPS for si, k in enumerate(r["k"])])
                disp_stale = age > 1.0 + L.EPS
                keys, av_, src = SC.video_obs(r, "5Hz")
                frames = [int(ctx.sf[k]) for k in keys]
                hs = [hk(k) for k in keys]
                variants = RAD_VARIANTS if cond in RAD_CONDS else RAD_VARIANTS[:1]
                rcs = sorted({v[1] for v in variants})
                its = m_items(keys, hs, frames, frames, rcs, variants)
                for mem in MEMS:
                    S = shown(av_, src, ctx.tq_disp, mem)
                    for (ident, vn), it in its.items():
                        A, SH = score_multi(S, it, V0, pidx)
                        rows.append(dict(base, analysis="rad" if ident == "B" else "main", stream=sname, arm="video", det="M", rate="5Hz",
                                         variant=vn, delta=0, cond=cond, mc=mc, ident=ident, mem=mem, **counts(A, V0),
                                         disp_stale=int(disp_stale.sum())))
                        if mem == "W1" and vn in ("rad35", "main"):
                            if cond == "lossless":
                                vSH0[ident] = SH
                                v_live0[ident] = live_obs_times(S, it, src, V0, pidx)
                            # ---- symmetric staleness, paired with the twin of the same (cond, mc)
                            SHt, SHt0, SHv0 = twSH[(cond, mc, ident)], twSH[("lossless", 0, ident)], vSH0[ident]
                            srows.append(dict(base, stream=sname, cond=cond, mc=mc, ident=ident,
                                              **stale_sym(V0, SHt, SHt0, SH, SHv0, disp_stale, cond, tw_live0[ident], v_live0[ident])))
                # ---- pose in band
                if cond in POSE_CONDS:
                    ch = L.channel(cond, c, mc)
                    plost = slice_loss(pk, ch.lost(pk["t"]))[0::N_SL].copy()     # SEI/prefix travels with slice 0 (s21.load_stream)
                    plost[0] = False
                    last_ok = np.maximum.accumulate(np.where(~plost, np.arange(L.NF), -1))
                    n_disp_lost = sum(bool(plost[k]) for k in keys)
                    for strat in ("drop", "hold"):
                        if strat == "drop":
                            pfr = [None if plost[k] else fr for k, fr in zip(keys, frames)]
                        else:
                            pfr = [int(ctx.sf[last_ok[k]]) if last_ok[k] >= 0 else None for k in keys]
                        itp = m_items(keys, hs, frames, pfr, [35.0], RAD_VARIANTS[:1], sig_extra=(strat,))
                        for mem in MEMS:
                            S = shown(av_, src, ctx.tq_disp, mem)
                            for (ident, vn), it in itp.items():
                                A, _ = score_multi(S, it, V0, pidx)
                                rows.append(dict(base, analysis="pose", stream=sname, arm="video", det="M", rate="5Hz", variant=f"pose_{strat}",
                                                 delta=0, cond=cond, mc=mc, ident=ident, mem=mem, **counts(A, V0), n_obs=len(keys),
                                                 n_obs_pose_lost=n_disp_lost))
                # ---- Shapley factorial (Ccal)
                if cond == "Ccal":
                    for rate in ("5Hz", "10Hz"):
                        k2, a2, s2 = SC.video_obs(r, rate)
                        f2 = [int(ctx.sf[k]) for k in k2]; h2 = [hk(k) for k in k2]
                        itm = m_items(k2, h2, f2, f2, [35.0], RAD_VARIANTS[:1])
                        # V3 detector
                        boxes = [cache[hh]["V3"] or [] for hh in h2]
                        r3v, mk = [], []
                        for k, fr, bl in zip(k2, f2, boxes):
                            it, nf = [], 0
                            for b in bl:
                                sid = L.assoc(fid, fr, b, 1280, 720, 3.0, 0, None)
                                if sid:
                                    it.append((("S", sid), 1.0))
                                else:
                                    it.append((("F", ("O", k, nf)), 0.0)); nf += 1
                            r3v.append(it)
                        obs3, keys3 = [], []
                        for k, fr, hh, bl in zip(k2, f2, h2, boxes):
                            kl = []
                            for bi, b in enumerate(bl):
                                g = v3_geo(hh, bi, fr, b)
                                if g is not None:
                                    obs3.append(((k, bi), g)); kl.append((k, bi))
                            keys3.append(kl)
                        sig3 = (sname, rate, "V3B", tuple(k2), tuple(h2))
                        if sig3 not in bcache:
                            bcache[sig3] = roles(consolidate(obs3, fid, 35.0), fid, 35.0, "fixed")
                        b3 = b_items(keys3, bcache[sig3])
                        sets = {("M", "R3"): itm[("R3", "main")], ("M", "B"): itm[("B", "rad35")], ("V3", "R3"): r3v, ("V3", "B"): b3}
                        for mem in MEMS:
                            S = shown(a2, s2, ctx.tq_disp, mem)
                            for (det, ident), it in sets.items():
                                for delta, Vq in ((0, V0), (4, V4m)):
                                    A, _ = score_multi(S, it, Vq, pidx)
                                    rows.append(dict(base, analysis="shap", stream=sname, arm="video", det=det, rate=rate, variant="shap",
                                                     delta=delta, cond=cond, mc=mc, ident=ident, mem=mem, **counts(A, Vq)))
    V5A.joinpath("score").mkdir(parents=True, exist_ok=True)
    out = V5A / "score" / f"r150_{cid}.pkl"
    pd.to_pickle({"rows": pd.DataFrame(rows), "stale": pd.DataFrame(srows), "tracks": pd.DataFrame(trows)}, out)
    return cid, len(rows), len(srows), round(time.time() - t0, 1)


def stale_sym(Vq, SHt, SHt0, SHv, SHv0, disp_stale, cond, tw_l0, v_l0):
    Qref = Vq.any(1)
    out = {"n_inst": int(len(Qref)), "qref_n": int(Qref.sum()), "pairs": int(Vq.sum())}
    disc_t = np.maximum.accumulate(SHt, axis=0); disc_v = np.maximum.accumulate(SHv, axis=0)
    M = Vq & (disc_t | disc_v); Qany = M.any(1)
    out["qany_n"] = int(Qany.sum())
    QT = (Vq & disc_t).any(1); out["qt_n"] = int(QT.sum())
    p, tb = L.CONDS[cond]
    ge = cond in ("Ccal", "C1")
    for arm, SH, SH0, l0 in (("tw", SHt, SHt0, tw_l0), ("vid", SHv, SHv0, v_l0)):
        live = (Vq & SH).any(1); live0 = (Vq & SH0).any(1)
        nl = Qref & ~live
        out[f"{arm}_ref_nl"] = int(nl.sum()); out[f"{arm}_ref_live0"] = int((Qref & live0).sum())
        out[f"{arm}_ref_nl_link"] = int((nl & live0).sum())
        out[f"{arm}_ref_gain_link"] = int((Qref & live & ~live0).sum())          # shown under loss, not lossless
        liveA = (M & SH).any(1); liveA0 = (M & SH0).any(1)
        nla = Qany & ~liveA
        out[f"{arm}_any_nl"] = int(nla.sum()); out[f"{arm}_any_nl_link"] = int((nla & liveA0).sum())
        out[f"{arm}_any_live0"] = int((Qany & liveA0).sum())
        out[f"{arm}_pairs_link"] = int((Vq & SH0 & ~SH).sum()); out[f"{arm}_pairs_gain"] = int((Vq & SH & ~SH0).sum())
        disc_own = np.maximum.accumulate(SH, axis=0); m_own = Vq & disc_own; anym = m_own.any(1)
        out[f"{arm}_own_anym"] = int(anym.sum()); out[f"{arm}_own_nl"] = int((anym & ~(m_own & SH).any(1)).sum())
        out[f"{arm}_qt_nl"] = int((QT & ~((Vq & disc_t) & SH).any(1)).sum())
        out[f"{arm}_qt_nl_own"] = int((QT & anym & ~(m_own & SH).any(1)).sum())          # V4 definition (own discovery)
        if ge and l0 is not None:
            pr = [p_all_bad(l0[q], p, tb) for q in range(len(Qref)) if Qref[q] and live0[q]]
            out[f"{arm}_ref_pred_link"] = float(np.sum(pr))
    out["vid_disp_ref"] = int((disp_stale & Qref).sum()); out["vid_disp_any"] = int((disp_stale & Qany).sum())
    out["vid_disp_qt"] = int((disp_stale & QT).sum()); out["vid_disp_all"] = int(disp_stale.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--clips", nargs="*"); ap.add_argument("--tile13", action="store_true")
    a = ap.parse_args()
    if a.tile13:
        cids = ["N13_m1_220"]
    else:
        cids = [c["clip"] for c in L.clips() if not a.clips or c["clip"] in a.clips]
    assert a.workers <= 4
    if a.workers == 1:
        for cid in cids:
            print(*run_clip(cid, a.tile13), flush=True)
        return
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(run_clip, cids, [a.tile13] * len(cids)):
            print(*res, flush=True)


if __name__ == "__main__":
    main()
