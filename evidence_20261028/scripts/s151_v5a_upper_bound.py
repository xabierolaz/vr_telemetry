# -*- coding: utf-8 -*-
"""S151 (agent V5a) - Inputs of the DETECTOR-INDEPENDENT upper bounds of the matched task (REVD-03). CPU only.

Video arm (what a picture at the ground could show, whatever the detector):
  the s133 rollout is re-run (same code path: s21.packetize without FEC, s131.channel with the s20/s110 seeds, slice loss,
  pre-roll, libavcodec single-thread AUDecoder, newest decoded picture displayed) and, at the 200 sampled instants, the
  displayed picture k is compared with the encoder input (the crf-12 720p reference ref.mp4, frame k):
    psnr_g[q]    global PSNR-Y of the displayed picture,
    psnr_l[q,j]  local PSNR-Y in the projected box of support j in frame k (720 x 1280 portrait picture; box: vertical extent
                 from the projected top to the projected base, width max(16, h/2) px around the support axis, clipped to
                 the picture, at least 16 px tall),
  together with the geometry of frame k: vis[k,j] (Eq. 3 with delta = 0 on G's pose and mount, s130.geometry) and
  hpx[k,j] (projected support height in the 720 x 1280 picture, s40.project_supports, nominal 77 deg vertical FOV).
  The displayed index k_at reproduces s133 (checked against mc_*.jsonl, column 'k_match'). Rollouts with no lost packet
  in the clip are identical to the lossless rollout and are not decoded again.
Twin arm (opportunity bound): the 5 Hz ticks in the window (s134.twin_obs), their delivery under the same realisation
  (CRN, s131.channel on the tick send time) and the geometry of their source frame (vis, hpx at the 1280-pixel scale the
  detector sees: 3840 -> 1280 is the same factor 1/3 as the 720p picture).
Outputs: local_data/evidence_20261028/V5a/ub/ub_<clip>_<cfg>_<kbps>.pkl and ub_<clip>_twin.pkl; the bounds themselves
(thresholds N_px, PSNR) are computed in s153.
Usage (from evidence_20261028/scripts): PY s151_v5a_upper_bound.py [--workers 3] [--rates 500 | 250 1000] [--clips ...]
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s131_v4_lib as L  # noqa: E402
import s134_v4_score as SC  # noqa: E402
from common import FLIGHTS_CFG, HEAVY  # noqa: E402
from s21_encode import N_SL, AUDecoder, load_stream, packetize, slice_loss, y_of  # noqa: E402
import av  # noqa: E402

V5A = HEAVY / "V5a"
UB = V5A / "ub"
FPS = 30.0
H720, W720 = 1280, 720


def frame_geom(c, src_frames, pids):
    """vis (n, P) (Eq. 3, delta 0, G pose/mount), hpx (n, P), box (n, P, 4) at 720 x 1280."""
    import s130_v4_select_clips as S130
    fid = c["flight"]
    V, pid2 = S130.geometry(fid, np.asarray(src_frames), 0.0)
    assert list(pid2) == list(pids)
    n, P = V.shape
    hpx = np.full((n, P), np.nan); box = np.full((n, P, 4), np.nan)
    for i, f in enumerate(src_frames):
        pr = {x["id"]: x for x in L._proj(fid, int(f), 0, None, H720, W720)}
        for j, pid in enumerate(pids):
            s = pr.get(pid)
            if s is None or s["base"] is None or s["top"] is None:
                continue
            (ub, vb), (ut, vt) = s["base"], s["top"]
            h = abs(vb - vt); hpx[i, j] = h
            u = 0.5 * (ub + ut); w = max(16.0, 0.5 * h)
            y0, y1 = min(vt, vb), max(vt, vb)
            if y1 - y0 < 16.0:
                m = 0.5 * (y0 + y1); y0, y1 = m - 8.0, m + 8.0
            box[i, j] = (u - w / 2, y0, u + w / 2, y1)
    return V, hpx, box


def psnr(a, b):
    d = a.astype(np.int16) - b.astype(np.int16)
    mse = float(np.mean(d.astype(np.float32) ** 2))
    return 99.0 if mse <= 1e-10 else min(99.0, 10.0 * math.log10(255.0 ** 2 / mse))


def local_psnr(Y, R, bx):
    x0, y0, x1, y1 = bx
    if not np.isfinite(x0):
        return np.nan
    xa, xb = int(max(0, math.floor(x0))), int(min(W720, math.ceil(x1)))
    ya, yb = int(max(0, math.floor(y0))), int(min(H720, math.ceil(y1)))
    if xb - xa < 2 or yb - ya < 2:
        return np.nan
    return psnr(Y[ya:yb, xa:xb], R[ya:yb, xa:xb])


def ref_luma(c):
    out = []
    with av.open(str(c["src_dir"] / "ref.mp4")) as cont:
        for fr in cont.decode(video=0):
            out.append(y_of(fr).copy())
            if len(out) >= L.NF:
                break
    assert len(out) == L.NF
    return out


def rollout_q(st, pk, lost, RY, box, vis):
    sl_lost = slice_loss(pk, lost) if lost is not None else None
    if sl_lost is not None:
        sl_lost[:N_SL] = False
    dl = AUDecoder(st)
    shown_k, shown = -1, None
    comp = {}
    P = vis.shape[1]
    k_at = np.full(len(L.SAMP), -1); pg = np.full(len(L.SAMP), np.nan); pl = np.full((len(L.SAMP), P), np.nan)
    for i in range(L.NF):
        fr = dl.decode(i, sl_lost)
        if fr is not None:
            shown_k = i; shown = fr
        if i % 3 == 0:
            q = i // 3
            k_at[q] = shown_k
            if shown_k >= 0:
                if shown_k not in comp:
                    Y = y_of(shown)
                    R = RY[shown_k]
                    comp[shown_k] = (psnr(Y, R), np.array([local_psnr(Y, R, box[shown_k, j]) if vis[shown_k, j] else np.nan for j in range(P)]))
                pg[q], pl[q] = comp[shown_k]
    return k_at, pg, pl


def run_stream(args):
    cid, cfg, kbps, conds, tile13 = args
    t0 = time.time()
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    if tile13:
        import s152_v5a_tile13 as T13
        T13.register()
    c = L.clip(cid)
    out = UB / f"ub_{cid}_{cfg}_{kbps}.pkl"
    if out.exists():
        return cid, cfg, kbps, "exists", 0.0
    _, pids = L.frustum(c, 0.0)
    sf = L.src_f(c)
    vis, hpx, box = frame_geom(c, sf, pids)
    RY = ref_luma(c)
    st = load_stream(L.stream_path(c, cfg, kbps))
    tf = L.t_frame(c)
    pk = packetize(st, tf, False)
    R = {}
    for l in (c["out_dir"] / f"mc_{cfg}_{kbps}.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        R.setdefault((r["cond"], r["mc"]), r)
    res = {"clip": cid, "cfg": cfg, "kbps": kbps, "pids": list(pids), "vis": vis, "hpx": hpx, "rows": {}}
    k0, g0, l0 = rollout_q(st, pk, None, RY, box, vis)
    res["rows"][("lossless", 0)] = {"k_at": k0, "psnr_g": g0, "psnr_l": l0, "decoded": True,
                                    "k_match": bool(np.array_equal(k0, np.asarray(R[("lossless", 0)]["k"])))}
    n_dec = 1
    for cond in conds:
        if cond == "lossless":
            continue
        for mc in range(L.n_rep(cond)):
            r = R.get((cond, mc))
            if r is None:
                continue
            if r["pkt_loss"] == 0.0:
                res["rows"][(cond, mc)] = {"k_at": k0, "psnr_g": g0, "psnr_l": l0, "decoded": False,
                                           "k_match": bool(np.array_equal(k0, np.asarray(r["k"])))}
                continue
            lost = L.channel(cond, c, mc).lost(pk["t"])
            k, g, lo = rollout_q(st, pk, lost, RY, box, vis)
            res["rows"][(cond, mc)] = {"k_at": k, "psnr_g": g, "psnr_l": lo, "decoded": True,
                                       "k_match": bool(np.array_equal(k, np.asarray(r["k"])))}
            n_dec += 1
    UB.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump(res, f)
    return cid, cfg, kbps, n_dec, round(time.time() - t0, 1)


def run_twin(cid, tile13=False):
    if tile13:
        import s152_v5a_tile13 as T13
        T13.register()
    c = L.clip(cid); ctx = SC.Ctx(c)
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[c["flight"]]
    T = SC.twin_obs(ctx, dense)
    _, pids = L.frustum(c, 0.0)
    fr = [f for f, *_ in T]
    vis, hpx, _ = frame_geom(c, fr, pids)
    tv = np.array([x[1] for x in T])
    deliv = {}
    for cond in L.CONDS:
        for mc in range(L.n_rep(cond)):
            deliv[(cond, mc)] = ~L.channel(cond, c, mc).lost(tv)
    UB.mkdir(parents=True, exist_ok=True)
    with (UB / f"ub_{cid}_twin.pkl").open("wb") as f:
        pickle.dump({"clip": cid, "pids": list(pids), "frames": fr, "tv": tv, "vis": vis, "hpx": hpx, "deliv": deliv,
                     "tq": ctx.tq, "tq_disp": ctx.tq_disp}, f)
    return cid, "twin", len(fr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--rates", nargs="+", type=int, default=[500])
    ap.add_argument("--clips", nargs="*"); ap.add_argument("--tile13", action="store_true"); ap.add_argument("--twin_only", action="store_true")
    a = ap.parse_args()
    assert a.workers <= 4
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    if a.tile13:
        import s152_v5a_tile13 as T13
        cl = [T13.tile13()]
    else:
        cl = [c for c in L.clips("neutral") if not a.clips or c["clip"] in a.clips]
    for c in cl:
        print(*run_twin(c["clip"], a.tile13), flush=True)
    if a.twin_only:
        return
    jobs = []
    for c in cl:
        for cfg, k, conds in L.streams(c):
            if k in a.rates:
                jobs.append((c["clip"], cfg, k, [x for x in conds if x in ("lossless", "Ccal", "Ccell")], a.tile13))
    if a.workers == 1:
        for j in jobs:
            print(*run_stream(j), flush=True)
        return
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(run_stream, jobs):
            print(*r, flush=True)


if __name__ == "__main__":
    main()
