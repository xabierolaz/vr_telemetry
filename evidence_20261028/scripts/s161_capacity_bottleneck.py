# -*- coding: utf-8 -*-
"""S161 - Coupled capacity-limited FIFO bottleneck + finite latency-budget tail-drop + exogenous wireless loss
on the 12 geometry-selected clips of the matched task (video H.264/H.265 at 500 & 250 kbps vs semantic twin).

Exact lossless optimizations (bit-identical results):
  1. FIFO queue (q_drop, t_tx, t_arr, dly) is computed ONCE per (clip, stream, cap_kbps, b_max_s).
  2. AUDecoder rollouts are memoized per (cap_kbps, eff_lost.tobytes()): identical packet-loss masks decode once.
  3. Altered-picture hashing and GPU detection run ONLY on pictures displayed at 5 Hz detection instants
     (si in range(0, 200, 2), matching S134.video_obs(..., '5Hz')), batched across all replications/capacities per stream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

REPO_ROOT = Path(__file__).resolve().parents[2]
FULL_SCRIPTS = REPO_ROOT / "evidence_20261028" / "scripts"
sys.path.insert(0, str(FULL_SCRIPTS))
sys.path.insert(0, str(REPO_ROOT / "local_data" / "evidence_20261028" / "pylibs"))

import av  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s131_v4_lib as L  # noqa: E402
import s134_v4_score as S134  # noqa: E402
import s153_v5a_tables as S153  # noqa: E402
from common import HEAVY  # noqa: E402
from s21_encode import N_SL, AUDecoder, bgr_of, load_stream, packetize, slice_loss, y_of  # noqa: E402

FPS = 30.0
HDR_B = 40.0
POSE_HZ = 19.407
POSE_JSON_B = 221.1 + HDR_B
POSE_BIN_B = 24.0 + HDR_B
OBS_JSON_B = 575.3 + HDR_B


def yh(y):
    return hashlib.blake2b(y.tobytes(), digest_size=16).hexdigest()


def fifo_queue(t_send: np.ndarray, size_B: np.ndarray, cap_kbps: float, b_max_s: float):
    n = len(t_send)
    if not np.isfinite(cap_kbps):
        return np.zeros(n, bool), t_send.copy(), t_send.copy(), np.zeros(n, float)
    cap_Bps = cap_kbps * 1000.0 / 8.0
    q_drop = np.zeros(n, bool)
    t_tx = np.empty(n, float)
    t_arr = np.empty(n, float)
    delay = np.full(n, np.nan, float)
    t_free = -1e18
    for i in range(n):
        tk = float(t_send[i])
        tau = float(size_B[i]) / cap_Bps
        tx = tk if tk >= t_free else t_free
        arr = tx + tau
        if arr - tk > b_max_s + 1e-12:
            q_drop[i] = True
            t_tx[i] = tk
            t_arr[i] = np.inf
        else:
            t_free = arr
            t_tx[i] = tx
            t_arr[i] = arr
            delay[i] = arr - tk
    return q_drop, t_tx, t_arr, delay


def pose_packets(t0: float, t1: float, pkt_B: float):
    dt = 1.0 / POSE_HZ
    ts = np.arange(t0, t1 + 1e-9, dt)
    return ts, np.full(len(ts), pkt_B, float)


def merge_and_queue(main_t, main_B, bg_t, bg_B, cap_kbps, b_max_s):
    n_m = len(main_t)
    all_t = np.concatenate([main_t, bg_t])
    all_B = np.concatenate([main_B, bg_B])
    order = np.argsort(all_t, kind="mergesort")
    qd, ttx, tarr, dly = fifo_queue(all_t[order], all_B[order], cap_kbps, b_max_s)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    idx_m = inv[:n_m]
    return qd[idx_m], ttx[idx_m], tarr[idx_m], dly[idx_m], float(qd.mean()) if len(qd) else 0.0


def decode_one_mask(st, pk, tf, Y0, pkt_frame, q_drop, t_arr, dly, eff_lost, cache, pending):
    sl_lost = slice_loss(pk, eff_lost)
    sl_lost[:N_SL] = False  # pre-roll (s22/s133)

    f_arr = np.full(L.NF, np.inf, float)
    f_arr[0] = float(tf[0])
    deliv_idx = np.where(~eff_lost)[0]
    for p_idx in deliv_idx:
        fk = int(pkt_frame[p_idx])
        if fk > 0:
            ta = float(t_arr[p_idx])
            if not np.isfinite(f_arr[fk]) or ta > f_arr[fk]:
                f_arr[fk] = ta

    # Fast check: if sl_lost is all False and every frame arrives within its 1-frame slot, no decode needed!
    dl = AUDecoder(st)
    dec_k = []
    dec_t = []
    dec_frames = {}
    for k in range(L.NF):
        fr = dl.decode(k, sl_lost)
        if fr is not None and np.isfinite(f_arr[k]):
            dec_k.append(k)
            dec_t.append(f_arr[k])
            dec_frames[k] = fr
    del dl

    dec_k = np.asarray(dec_k, int)
    dec_t = np.asarray(dec_t, float)

    new_disp = np.zeros(L.NF, bool)
    age = np.full(L.NF, np.inf, float)
    k_at = [-1] * len(L.SAMP)
    kh = {}
    prev_shown = -1
    ptr = 0
    n_dec = len(dec_k)
    for i in range(L.NF):
        ti_avail = float(tf[i]) + 1.0 / FPS + 1e-12
        while ptr < n_dec and dec_t[ptr] <= ti_avail:
            ptr += 1
        shown_k = int(dec_k[ptr - 1]) if ptr > 0 else -1
        if shown_k >= 0:
            if shown_k != prev_shown:
                new_disp[i] = True
                prev_shown = shown_k
            age[i] = (i - shown_k) / FPS
        if i % 3 == 0:
            si = i // 3
            k_at[si] = shown_k
            # Only hash/detect at 5 Hz detection instants (si % 2 == 0)
            if (si % 2 == 0) and shown_k >= 0 and shown_k not in kh:
                fr = dec_frames[shown_k]
                if yh(y_of(fr)) == Y0[shown_k]:
                    kh[shown_k] = None
                else:
                    b = bgr_of(fr)
                    h = L.fhash(b)
                    kh[shown_k] = h
                    if h not in cache and h not in pending:
                        pending[h] = b
    dec_frames.clear()

    deliv_dly = dly[~eff_lost & np.isfinite(dly)]
    return {
        "k": k_at,
        "kh": {str(k): h for k, h in kh.items() if h is not None},
        "q_drop_pct": 100.0 * float(q_drop.mean()),
        "tot_loss_pct": 100.0 * float(eff_lost.mean()),
        "frozen_pct": 100.0 * float((~new_disp).mean()),
        "stale_new_pct": 100.0 * float((age > 1.0 + 1e-9).mean()),
        "mean_dly_ms": float(1000.0 * deliv_dly.mean()) if len(deliv_dly) else np.nan,
        "p95_dly_ms": float(1000.0 * np.percentile(deliv_dly, 95)) if len(deliv_dly) else np.nan,
    }


def run_clip(cid, conds, caps, b_max_s, streams_cfg, n_reps_override, cache_dir: Path, det_by_flight: dict):
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    t0 = time.time()
    c = L.clip(cid)
    fid = c["flight"]
    ctx = S134.Ctx(c)
    Vq, pids = ctx.V(0.0, 0, None)
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[fid]
    T = S134.twin_obs(ctx, dense)
    twin_t = np.array([x[1] for x in T], float)
    prims_t = [ctx.prim(("tw", f), cd, f, H, W, 0) for f, _, cd, H, W in T]
    keys_t = [f for f, *_ in T]
    items_t = S134.items_for(ctx, keys_t, prims_t, keys_t, 3840, 2160, ("B",), 0, None, blind_sig=("twin",))
    has_obs = np.array([p is not None for p in prims_t], bool)
    obs_t = twin_t[has_obs]
    obs_B = np.full(len(obs_t), OBS_JSON_B, float)

    _, twin0_SH = S134.evaluate(twin_t, twin_t, ctx.tq, items_t, Vq, pids, modes=("B",), mems=("W1",))[("B", "W1")]

    # Pre-load channel realizations per (cond, mc)
    ch_map = {}
    for cond in conds:
        n_r = n_reps_override if n_reps_override is not None else L.n_rep(cond)
        for mc in range(n_r):
            ch_map[(cond, mc)] = L.channel(cond, c, mc)

    rows = []
    base = {"clip": cid, "flight": fid, "corridor": c["corridor"], "b_max_s": b_max_s}

    # --- Twin arm (JSON pose & binary pose)
    for twin_name, pose_B in [("twin_json", POSE_JSON_B), ("twin_bin", POSE_BIN_B)]:
        bg_t, bg_B = pose_packets(float(ctx.tf[0]), float(ctx.tf[-1]) + 1.0 / FPS, pose_B)
        for cap in caps:
            if len(obs_t):
                q_drop_o, t_tx_o, t_arr_o, dly_o, tot_qd = merge_and_queue(obs_t, obs_B, bg_t, bg_B, cap, b_max_s)
            else:
                q_drop_o = np.zeros(0, bool)
                t_tx_o = np.zeros(0, float)
                t_arr_o = np.zeros(0, float)
                dly_o = np.zeros(0, float)
                tot_qd = 0.0
            for cond in conds:
                n_r = n_reps_override if n_reps_override is not None else L.n_rep(cond)
                for mc in range(n_r):
                    ch = ch_map[(cond, mc)]
                    radio_o = ch.lost(t_tx_o) if len(obs_t) else np.zeros(0, bool)
                    eff_o = q_drop_o | radio_o
                    avail = np.full(len(twin_t), np.inf, float)
                    if len(obs_t):
                        avail[has_obs] = np.where(eff_o, np.inf, t_arr_o)
                    A, SH = S134.evaluate(avail, twin_t, ctx.tq, items_t, Vq, pids, modes=("B",), mems=("W1",))[("B", "W1")]
                    stt = L.stale_stats(SH, Vq, twin0_SH)
                    deliv_dly = dly_o[~eff_o & np.isfinite(dly_o)] if len(obs_t) else np.zeros(0)
                    rows.append(
                        dict(
                            base,
                            stream=twin_name,
                            arm="twin",
                            cap_kbps=cap,
                            cond=cond,
                            mc=mc,
                            q_drop_pct=100.0 * float(q_drop_o.mean()) if len(obs_t) else 100.0 * tot_qd,
                            tot_loss_pct=100.0 * float(eff_o.mean()) if len(obs_t) else 0.0,
                            mean_dly_ms=float(1000.0 * deliv_dly.mean()) if len(deliv_dly) else 0.0,
                            p95_dly_ms=float(1000.0 * np.percentile(deliv_dly, 95)) if len(deliv_dly) else 0.0,
                            frozen_pct=np.nan,
                            stale_new_pct=np.nan,
                            n_anym=int(stt["anym"].sum()),
                            n_none_live=int(stt["none_live"].sum()),
                            n_none_live_link=int(stt["none_live_link"].sum()),
                            **S134.counts_row(A, Vq),
                        )
                    )

    # --- Video arms
    bg_t_v, bg_B_v = pose_packets(float(ctx.tf[0]), float(ctx.tf[-1]) + 1.0 / FPS, POSE_JSON_B)
    for cfg, kbps in streams_cfg:
        t_st = time.time()
        sname = f"{cfg}_{kbps}"
        d4 = c["out_dir"]
        st = load_stream(L.stream_path(c, cfg, kbps))
        pk = packetize(st, ctx.tf, False)
        pkt_t = pk["t"]
        pkt_B = pk["len"].astype(float) + HDR_B
        pkt_frame = pk["pair_slice"] // N_SL

        ll = json.loads((d4 / f"det_lossless_{cfg}_{kbps}.json").read_text())
        cache = dict(ll["det"])
        for extra_p in [d4 / f"det_mc_{cfg}_{kbps}.json", cache_dir / f"det_cap_{cid}_{sname}.json"]:
            if extra_p.exists():
                cache.update(json.loads(extra_p.read_text()))

        dec0 = AUDecoder(st)
        Y0 = [yh(y_of(dec0.decode(k))) for k in range(L.NF)]
        del dec0

        # Lossless reference SH
        keys_ll = [L.SAMP[si] for si in range(0, len(L.SAMP), 2)]
        frames_ll = [int(ctx.sf[k]) for k in keys_ll]
        hs_ll = [ll["hash"][k] for k in keys_ll]
        prims_ll = [ctx.prim(("v", hh), cache[hh]["M"], fr_, 1280, 720, 0) for hh, fr_ in zip(hs_ll, frames_ll)]
        it_ll = S134.items_for(ctx, keys_ll, prims_ll, frames_ll, 1280, 720, ("B",), 0, None, blind_sig=(sname, "ll"))
        av_ll = [k / FPS for k in keys_ll]
        _, vid0_SH = S134.evaluate(av_ll, av_ll, ctx.tq_disp, it_ll, Vq, pids, modes=("B",), mems=("W1",))[("B", "W1")]

        # Phase 1: decode all unique (cap, eff_lost) masks and collect all pending GPU frames
        rollouts = {}
        pending = {}
        n_decodes = 0
        for cap in caps:
            q_drop, t_tx, t_arr, dly, _ = merge_and_queue(pkt_t, pkt_B, bg_t_v, bg_B_v, cap, b_max_s)
            mask_memo = {}
            for cond in conds:
                n_r = n_reps_override if n_reps_override is not None else L.n_rep(cond)
                for mc in range(n_r):
                    ch = ch_map[(cond, mc)]
                    eff_lost = q_drop | ch.lost(t_tx)
                    mkey = eff_lost.tobytes()
                    if mkey not in mask_memo:
                        mask_memo[mkey] = decode_one_mask(st, pk, ctx.tf, Y0, pkt_frame, q_drop, t_arr, dly, eff_lost, cache, pending)
                        n_decodes += 1
                    rollouts[(cap, cond, mc)] = mask_memo[mkey]

        # Phase 2: single GPU batch for all new altered pictures of this (clip, stream)
        if pending:
            if fid not in det_by_flight:
                det_by_flight[fid] = L.Detector(fid)
            det = det_by_flight[fid]
            hs = list(pending)
            ms = det.matched([pending[h] for h in hs])
            for h, mm in zip(hs, ms):
                cache[h] = {"M": mm}
            cache_dir.mkdir(parents=True, exist_ok=True)
            base_keys = set(ll["det"].keys())
            mp = d4 / f"det_mc_{cfg}_{kbps}.json"
            if mp.exists():
                base_keys.update(json.loads(mp.read_text()).keys())
            new_only = {h: v for h, v in cache.items() if h not in base_keys}
            (cache_dir / f"det_cap_{cid}_{sname}.json").write_text(json.dumps(new_only))

        # Phase 3: score every rollout (memoized by (keys_v, hs_v)!)
        score_memo = {}
        for (cap, cond, mc), r in rollouts.items():
            hk = lambda k: r["kh"].get(str(k)) or ll["hash"][k]  # noqa: E731
            keys_v, av_v, src_v = S134.video_obs(r, "5Hz")
            hs_v = tuple(hk(k) for k in keys_v)
            skey = (tuple(keys_v), tuple(av_v), hs_v)
            if skey not in score_memo:
                frames_v = [int(ctx.sf[k]) for k in keys_v]
                prims_v = [ctx.prim(("v", hh), cache[hh]["M"], fr_, 1280, 720, 0) for hh, fr_ in zip(hs_v, frames_v)]
                it_v = S134.items_for(ctx, keys_v, prims_v, frames_v, 1280, 720, ("B",), 0, None, blind_sig=(sname, skey))
                A, SH = S134.evaluate(av_v, src_v, ctx.tq_disp, it_v, Vq, pids, modes=("B",), mems=("W1",))[("B", "W1")]
                stt = L.stale_stats(SH, Vq, vid0_SH)
                score_memo[skey] = (S134.counts_row(A, Vq), int(stt["anym"].sum()), int(stt["none_live"].sum()), int(stt["none_live_link"].sum()))
            crow, n_anym, n_nl, n_nll = score_memo[skey]
            rows.append(
                dict(
                    base,
                    stream=sname,
                    arm="video",
                    cap_kbps=cap,
                    cond=cond,
                    mc=mc,
                    q_drop_pct=r["q_drop_pct"],
                    tot_loss_pct=r["tot_loss_pct"],
                    mean_dly_ms=r["mean_dly_ms"],
                    p95_dly_ms=r["p95_dly_ms"],
                    frozen_pct=r["frozen_pct"],
                    stale_new_pct=r["stale_new_pct"],
                    n_anym=n_anym,
                    n_none_live=n_nl,
                    n_none_live_link=n_nll,
                    **crow,
                )
            )
        print(f"  {cid} {sname}: {n_decodes} unique decodes, {len(pending)} new GPU imgs ({time.time() - t_st:.1f}s)", flush=True)

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=S153.NEUTRAL)
    ap.add_argument("--conds", nargs="+", default=["Ccell"])
    ap.add_argument("--caps", nargs="+", type=float, default=[float("inf"), 1000.0, 750.0, 500.0, 350.0, 200.0, 100.0])
    ap.add_argument("--bmax", type=float, default=0.5)
    ap.add_argument("--streams", nargs="+", default=["h264_500", "h265_500", "h264_250", "h265_250"])
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()

    streams_cfg = [(s.split("_")[0], int(s.split("_")[1])) for s in a.streams]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = a.out_dir / "det_cache"
    det_by_flight = {}

    dfs = []
    t_all = time.time()
    for cid in a.clips:
        out_p = a.out_dir / f"cap_{cid}_b{int(round(a.bmax*1000))}.pkl"
        print(f"=== {cid} (bmax={a.bmax}s, conds={a.conds}) ===", flush=True)
        df = run_clip(cid, a.conds, a.caps, a.bmax, streams_cfg, a.reps, cache_dir, det_by_flight)
        df.to_pickle(out_p)
        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_pickle(a.out_dir / f"cap_all_b{int(round(a.bmax*1000))}.pkl")
    print(f"\n=== ALL DONE in {time.time() - t_all:.1f}s ===")
    for (cond, cap, st), g in all_df.groupby(["cond", "cap_kbps", "stream"], sort=True):
        rec = 100.0 * g.tp.sum() / max(g.pairs.sum(), 1)
        qd = g.q_drop_pct.mean()
        tl = g.tot_loss_pct.mean()
        md = g.mean_dly_ms.mean()
        frz = g.frozen_pct.mean()
        stl = 100.0 * g.n_none_live_link.sum() / max(g.n_anym.sum(), 1)
        print(f"{cond:5s} C={cap:6.0f} | {st:10s} | recall={rec:5.2f}% | qdrop={qd:5.2f}% | loss={tl:5.2f}% | dly={md:5.1f}ms | frz={frz:5.1f}% | stale_link={stl:5.2f}%")


if __name__ == "__main__":
    main()
