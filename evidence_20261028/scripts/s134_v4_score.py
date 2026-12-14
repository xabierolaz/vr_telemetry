# -*- coding: utf-8 -*-
"""S134 (agent V4) - Scores both arms of the MATCHED common task on every clip, rollout and variant (CPU only).

Usage (from evidence_20261028/scripts):  PY s134_v4_score.py [--workers 5] [--clips ...]
Inputs: V4/clips/<clip>/ (s132 detector passes, s133 video rollouts), dense_candidates_5hz.json (S1, the twin's onboard
detections), T4/tracks_dt0.pkl (read only; bridge to the published blind-track twin), s131 definitions.
Streams (arm):
  twin (twin)            S1 candidates of every 5 Hz tick inside the window, delivered iff its obstacle datagram is not lost
                         (send time = tick on the video/channel clock, t_rel_s[f + df_sync_authors], s26.to_video_clock).
  h264_<R>, h265_<R>     (video) s133 rollouts; matched detector at 5 Hz (det 'M', rate '5Hz'; '10Hz' = sensitivity) and
                         agent V3's detector (det 'V3': YOLOE conf 0.06, imgsz 640, all boxes, no gate, 10 Hz, R modes).
  src4k, raw720, ref720  (video-arm counterfactuals, lossless, deterministic) matched detector at the video's 5 Hz
                         instants on: the 4K source frames (on-board resolution at the video's instants), the uncompressed
                         720p downscale of the 4K (same ffmpeg chain as the reference), the crf-12 720p reference.
  twin_T4                (bridge, mode B only) the published blind-track twin: T4's tracks of the WHOLE flight, roles and
                         Hungarian of T4, scored with the same counts.
Variants: main (delta = 0); delta4; hB35 / hB45 (corridor-B tower height 35 / 45 m instead of 26 m: frustum and
reprojection); dtB+0.5 / dtB-0.5 / dtB-1.0 (Delta t_sync of M_1_LiDAR+RGB shifted by +29 / -29 / -58 trajectory rows,
coherently for the frustum, the poses of both arms, reprojection and geolocation). Sensitivity variants are run on
twin, h264_500, h265_500 (det M, 5 Hz), lossless and Ccal.
Rows (V4/score/score_<clip>.pkl): one per (clip, stream, det, rate, variant, cond, mc, ident, mem) with the summed counts
pairs, tp, ov, fa, dup, n, inst_fa, n_inst and, for mem W1 and ident in {B, R3}, the staleness counts of s131.stale_stats
(m_pairs, stale_pairs, stale_pairs_link, n_anym, n_none_live, n_none_live_link) and the paired counts on Q_T (instants with
>= 1 in-view support discovered by the TWIN of the same rollout, same ident): qt_n, qt_twin_nl, qt_twin_nl_link,
qt_vid_stale_disp (displayed picture older than 1 s, s22), qt_vid_nl (video's own semantic none-live).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s131_v4_lib as L  # noqa: E402
from common import FLIGHTS_CFG, HEAVY, load_traj  # noqa: E402

MODES = ("R3", "R8", "B")
MEMS = ("W0", "W1")
SENS_STREAMS = ("twin", "h264_500", "h265_500")
SENS_CONDS = ("lossless", "Ccal")
FPS = 30.0


def variants(c):
    v = [("main", 0.0, 0, None), ("delta4", 4.0, 0, None)]
    if c["corridor"] == "B":
        v += [("hB35", 0.0, 0, 35.0), ("hB45", 0.0, 0, 45.0)]
    if c["flight"] == "M_1_LiDAR+RGB":
        v += [("dtB+0.5", 0.0, 29, None), ("dtB-0.5", 0.0, -29, None), ("dtB-1.0", 0.0, -58, None)]
    return v


class Ctx:
    def __init__(self, c):
        self.c = c; self.fid = c["flight"]
        self.tf = L.t_frame(c); self.sf = L.src_f(c)
        self.tq = self.tf[L.SAMP]
        self.tq_disp = np.array(L.SAMP, float) / FPS
        self.prim_cache = {}; self.blind_cache = {}; self.Vc = {}

    def V(self, margin, dts, h):
        k = (margin, dts, h)
        if k not in self.Vc:
            self.Vc[k] = L.frustum(self.c, margin, dts, h)
        return self.Vc[k]

    def prim(self, key, cands, frame, H, W, dts):
        k = (key, int(frame), H, dts)
        if k not in self.prim_cache:
            self.prim_cache[k] = L.primary(self.fid, frame, cands, H, W, dts)
        return self.prim_cache[k]


def items_for(ctx, keys, prims, frames, H, W, modes, dts, h, blind_sig=None):
    """item lists per identity mode for a sequence of observations (keys unique)."""
    out = {}
    for m in modes:
        it = []
        if m == "B":
            sig = (blind_sig, dts) if blind_sig is not None else None
            if sig is not None and sig in ctx.blind_cache:
                kt = ctx.blind_cache[sig]
            else:
                kt = L.blind([(k, p) for k, p in zip(keys, prims) if p is not None], ctx.fid)
                if sig is not None:
                    ctx.blind_cache[sig] = kt
            key2t, role, of = kt
            for k, p in zip(keys, prims):
                if p is None:
                    it.append(None)
                else:
                    j = key2t[k]
                    it.append(("F", ("T", j)) if role[j] == "phantom" else ("S", of[j], j))
        else:
            tau = float(m[1:])
            for k, p, fr in zip(keys, prims, frames):
                if p is None:
                    it.append(None)
                else:
                    sid = L.assoc(ctx.fid, fr, p["xyxy"], H, W, tau, dts, h)
                    it.append(("S", sid) if sid else ("F", ("O", k)))
        out[m] = it
    return out


def counts_row(A, Vq):
    return {"pairs": int(Vq.sum()), "tp": int(A["tp"].sum()), "ov": int(A["ov"].sum()), "fa": int(A["fa"].sum()),
            "dup": int(A["dup"].sum()), "n": int(A["n"].sum()), "inst_fa": int((A["fa"] > 0).sum()), "n_inst": int(len(A["tp"]))}


def evaluate(avail, src, tq, items, Vq, pids, modes=MODES, mems=MEMS):
    res = {}
    for mem in mems:
        S = L.shown_sets(np.asarray(avail, float), np.asarray(src, float), None, tq, mem)
        for m in modes:
            if m in items:
                res[(m, mem)] = L.score_instants(S, items[m], Vq, pids)
    return res


# ------------------------------------------------------------------------------------------------- twin
def twin_obs(ctx, dense):
    """Window ticks of the twin: (frame, t_video, cands, H, W)."""
    fid = ctx.fid; tr = np.array([r["t_rel_s"] for r in load_traj(fid)]); n = len(tr)
    dfa = FLIGHTS_CFG[fid]["df_sync"]; dtg = L.gcal()[1][fid]
    out = []
    for f in sorted(int(x) for x in dense):
        if f + dtg > n - 1 or f + dfa < 0 or f + dfa > n - 1:      # s73 drop rule / video clock
            continue
        tv = tr[f + dfa]
        if ctx.tf[0] - 1e-9 <= tv <= ctx.tf[-1] + 1e-9:
            rec = dense[str(f)]
            out.append((f, float(tv), rec["candidates"], rec["H"], rec["W"]))
    return out


def video_obs(r, rate):
    """Observations of one video rollout: distinct displayed pictures at the detection instants, in display order.
    Returns keys (k), avail (display clock), src (display clock), hashes key."""
    step = 2 if rate == "5Hz" else 1
    seen, keys, avail = set(), [], []
    for si in range(0, len(L.SAMP), step):
        k = r["k"][si]
        if k < 0 or k in seen:
            continue
        seen.add(k); keys.append(k); avail.append(L.SAMP[si] / FPS)
    return keys, avail, [k / FPS for k in keys]


def score_clip(cid):
    t0 = time.time()
    c = L.clip(cid); ctx = Ctx(c)
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[c["flight"]]
    T = twin_obs(ctx, dense)
    rows = []
    base = {"clip": cid, "kind": c["kind"], "flight": c["flight"], "corridor": c["corridor"]}
    twin_t = np.array([x[1] for x in T])
    twin_res = {}            # (variant, cond, mc, mode) -> stale stats of the twin (W1) for the paired counts
    twin0 = {}
    VAR = variants(c)
    # ---------------- twin
    for vname, margin, dts, h in VAR:
        Vq, pids = ctx.V(margin, dts, h)
        prims = [ctx.prim(("tw", f), cd, f, H, W, dts) for f, _, cd, H, W in T]
        keys = [f for f, *_ in T]
        items = items_for(ctx, keys, prims, keys, 3840, 2160, MODES, dts, h, blind_sig=("twin",))
        conds = list(L.CONDS) if vname == "main" else list(SENS_CONDS)
        for cond in conds:
            for mc in range(L.n_rep(cond)):
                lost = L.channel(cond, c, mc).lost(twin_t)
                avail = np.where(lost, np.inf, twin_t)
                res = evaluate(avail, twin_t, ctx.tq, items, Vq, pids)
                for (m, mem), (A, SH) in res.items():
                    row = dict(base, stream="twin", arm="twin", det="M", rate="5Hz", variant=vname, cond=cond, mc=mc, ident=m, mem=mem,
                               **counts_row(A, Vq))
                    if mem == "W1" and m in ("B", "R3"):
                        if cond == "lossless":
                            twin0[(vname, m)] = SH
                        stt = L.stale_stats(SH, Vq, twin0[(vname, m)])
                        twin_res[(vname, cond, mc, m)] = stt
                        row.update(m_pairs=stt["m_pairs"], stale_pairs=stt["stale_pairs"], stale_pairs_link=stt["stale_pairs_link"],
                                   n_anym=int(stt["anym"].sum()), n_none_live=int(stt["none_live"].sum()),
                                   n_none_live_link=int(stt["none_live_link"].sum()))
                    rows.append(row)
    # ---------------- twin_T4 (bridge: published blind tracks, whole-flight history)
    import s83_twinB_core as B
    TL, _ = B.load_blind("dt0", log=lambda *a: None)
    tl = next(x for x in TL if x["fid"] == c["flight"])
    tr = np.array([r["t_rel_s"] for r in load_traj(c["flight"])]); dfa = FLIGHTS_CFG[c["flight"]]["df_sync"]
    fr = np.asarray(tl["frames"], int)
    tv_all = np.where((fr + dfa >= 0) & (fr + dfa <= len(tr) - 1), tr[np.clip(fr + dfa, 0, len(tr) - 1)], np.nan)
    sup_of = {}
    for k, js in enumerate(tl["sup_set"]):
        for j in js:
            sup_of[j] = tl["pids"][k]
    si_tr, j_tr = np.where(tl["Ftr"])
    okk = np.isfinite(tv_all[si_tr])
    si_tr, j_tr = si_tr[okk], j_tr[okk]
    t4_t = tv_all[si_tr]
    t4_items = [("F", ("T", int(j))) if tl["role"][j] == "phantom" else ("S", sup_of[int(j)], int(j)) for j in j_tr]
    for vname, margin, dts, h in VAR[:2]:
        Vq, pids = ctx.V(margin, dts, h)
        assert list(pids) == list(tl["pids"])
        for cond in L.CONDS:
            for mc in range(L.n_rep(cond)):
                lost = L.channel(cond, c, mc).lost(t4_t)
                res = evaluate(np.where(lost, np.inf, t4_t), t4_t, ctx.tq, {"B": t4_items}, Vq, pids, modes=("B",), mems=("W1",))
                for (m, mem), (A, SH) in res.items():
                    rows.append(dict(base, stream="twin_T4", arm="twin", det="M", rate="5Hz", variant=vname, cond=cond, mc=mc, ident=m,
                                     mem=mem, **counts_row(A, Vq)))
    # ---------------- deterministic video-arm counterfactuals (lossless)
    d = c["out_dir"]
    s4 = json.loads((d / "det_src4k.json").read_text())
    det_files = {"src4k": (s4["samp"], None, 3840, 2160), "raw720": None, "ref720": None}
    for nm in ("raw720", "ref720"):
        z = json.loads((d / f"det_{nm}.json").read_text()); det_files[nm] = (z["M"], z["V3"], 1280, 720)
    for nm, (M, V3, H, W) in det_files.items():
        for vname, margin, dts, h in (VAR if nm != "src4k" else VAR[:2]):
            Vq, pids = ctx.V(margin, dts, h)
            for rate in ("5Hz", "10Hz"):
                step = 2 if rate == "5Hz" else 1
                sis = list(range(0, 200, step))
                keys = [L.SAMP[si] for si in sis]
                frames = [int(ctx.sf[k]) for k in keys]
                prims = [ctx.prim((nm, k), M[si], fr_, H, W, dts) for si, k, fr_ in zip(sis, keys, frames)]
                items = items_for(ctx, keys, prims, frames, H, W, MODES, dts, h, blind_sig=(nm, rate))
                av_ = [k / FPS for k in keys]
                res = evaluate(av_, av_, ctx.tq_disp, items, Vq, pids)
                for (m, mem), (A, SH) in res.items():
                    rows.append(dict(base, stream=nm, arm="video", det="M", rate=rate, variant=vname, cond="lossless", mc=0, ident=m,
                                     mem=mem, **counts_row(A, Vq)))
                if V3 is not None and rate == "10Hz" and vname in ("main", "delta4"):
                    it3 = v3_items(ctx, keys, [V3[si] for si in sis], frames, dts, h)
                    res = evaluate(av_, av_, ctx.tq_disp, it3, Vq, pids, modes=("R3", "R8"))
                    for (m, mem), (A, SH) in res.items():
                        rows.append(dict(base, stream=nm, arm="video", det="V3", rate=rate, variant=vname, cond="lossless", mc=0, ident=m,
                                         mem=mem, **counts_row(A, Vq)))
    # ---------------- video Monte Carlo
    for cfg, kbps, conds in L.streams(c):
        sname = f"{cfg}_{kbps}"
        ll = json.loads((d / f"det_lossless_{cfg}_{kbps}.json").read_text())
        cache = dict(ll["det"])
        mp = d / f"det_mc_{cfg}_{kbps}.json"
        if mp.exists():
            cache.update(json.loads(mp.read_text()))
        R = {}
        mcf = d / f"mc_{cfg}_{kbps}.jsonl"
        for l in (mcf.read_text(encoding="utf-8").splitlines() if mcf.exists() else []):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            R.setdefault((r["cond"], r["mc"]), r)
        if ("lossless", 0) not in R:
            continue
        vid0 = {}
        for vname, margin, dts, h in VAR:
            if vname != "main" and sname not in SENS_STREAMS:
                continue
            Vq, pids = ctx.V(margin, dts, h)
            for cond in (conds if vname == "main" else [x for x in conds if x in SENS_CONDS]):
                for mc in range(L.n_rep(cond)):
                    r = R.get((cond, mc))
                    if r is None:
                        continue
                    hk = lambda k: r["kh"].get(str(k)) or ll["hash"][k]  # noqa: E731
                    age = np.array([np.inf if k < 0 else (L.SAMP[si] - k) / FPS for si, k in enumerate(r["k"])])
                    disp_stale = age > 1.0 + L.EPS
                    for rate in (("5Hz", "10Hz") if vname == "main" else ("5Hz",)):
                        keys, av_, src = video_obs(r, rate)
                        frames = [int(ctx.sf[k]) for k in keys]
                        hs = [hk(k) for k in keys]
                        prims = [ctx.prim(("v", hh), cache[hh]["M"], fr_, 1280, 720, dts) for hh, fr_ in zip(hs, frames)]
                        sig = (sname, rate, tuple(zip(keys, hs)))
                        items = items_for(ctx, keys, prims, frames, 1280, 720, MODES, dts, h, blind_sig=sig)
                        res = evaluate(av_, src, ctx.tq_disp, items, Vq, pids)
                        for (m, mem), (A, SH) in res.items():
                            row = dict(base, stream=sname, arm="video", det="M", rate=rate, variant=vname, cond=cond, mc=mc, ident=m,
                                       mem=mem, **counts_row(A, Vq), disp_stale=int(disp_stale.sum()))
                            if mem == "W1" and m in ("B", "R3") and rate == "5Hz":
                                if cond == "lossless":
                                    vid0[(vname, m)] = SH
                                stv = L.stale_stats(SH, Vq, vid0[(vname, m)])
                                row.update(m_pairs=stv["m_pairs"], stale_pairs=stv["stale_pairs"], stale_pairs_link=stv["stale_pairs_link"],
                                           n_anym=int(stv["anym"].sum()), n_none_live=int(stv["none_live"].sum()),
                                           n_none_live_link=int(stv["none_live_link"].sum()))
                                tw = twin_res.get((vname, cond, mc, m))
                                if tw is not None:
                                    QT = tw["anym"]
                                    row.update(qt_n=int(QT.sum()), qt_twin_nl=int((tw["none_live"] & QT).sum()),
                                               qt_twin_nl_link=int((tw["none_live_link"] & QT).sum()),
                                               qt_vid_stale_disp=int((disp_stale & QT).sum()),
                                               qt_vid_nl=int((stv["none_live"] & QT).sum()), qt_vid_nl_link=int((stv["none_live_link"] & QT).sum()),
                                               qa_n=int(Vq.any(1).sum()), qa_vid_stale_disp=int((disp_stale & Vq.any(1)).sum()))
                            rows.append(row)
                    if vname in ("main", "delta4"):
                        keys, av_, src = video_obs(r, "10Hz")
                        frames = [int(ctx.sf[k]) for k in keys]
                        it3 = v3_items(ctx, keys, [cache[hk(k)]["V3"] for k in keys], frames, dts, h)
                        res = evaluate(av_, src, ctx.tq_disp, it3, Vq, pids, modes=("R3", "R8"))
                        for (m, mem), (A, SH) in res.items():
                            rows.append(dict(base, stream=sname, arm="video", det="V3", rate="10Hz", variant=vname, cond=cond, mc=mc, ident=m,
                                             mem=mem, **counts_row(A, Vq)))
    df = pd.DataFrame(rows)
    out = L.V4 / "score" / f"score_{cid}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out)
    return cid, len(df), round(time.time() - t0, 1)


def v3_items(ctx, keys, boxes_l, frames, dts, h):
    """agent V3's video identity: every box (no gate) associated by reprojection; unassociated boxes are false items."""
    out = {}
    for m in ("R3", "R8"):
        tau = float(m[1:]); it = []
        for k, boxes, fr in zip(keys, boxes_l, frames):
            ids = set()
            fa = 0
            for b in boxes or []:
                sid = L.assoc(ctx.fid, fr, b, 1280, 720, tau, dts, h)
                if sid:
                    ids.add(sid)
                else:
                    fa += 1
            it.append(("MULTI", tuple(sorted(ids)), fa, k))
        out[m] = it
    return out


# The V3 observations carry several boxes; expand them into items inside score_instants via a small adapter.
_orig_score = L.score_instants


def _score_multi(S, item_of, Vq, pids):
    if not any(x is not None and x[0] == "MULTI" for x in item_of):
        return _orig_score(S, item_of, Vq, pids)
    S2, it2 = [], []
    idx = {}
    for o, x in enumerate(item_of):
        idx[o] = []
        for sid in x[1]:
            idx[o].append(len(it2)); it2.append(("S", sid))
        for q in range(x[2]):
            idx[o].append(len(it2)); it2.append(("F", ("O", x[3], q)))
    for s in S:
        S2.append([i for o in s for i in idx[o]])
    return _orig_score(S2, it2, Vq, pids)


L.score_instants = _score_multi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5); ap.add_argument("--clips", nargs="*")
    a = ap.parse_args()
    cids = [c["clip"] for c in L.clips() if not a.clips or c["clip"] in a.clips]
    with ProcessPoolExecutor(max_workers=min(5, a.workers)) as ex:
        for cid, n, dt in ex.map(score_clip, cids):
            print(f"{cid}: {n} rows ({dt} s)", flush=True)


if __name__ == "__main__":
    main()
