# -*- coding: utf-8 -*-
"""S161-R4 - Coupled capacity-limited FIFO bottleneck + finite latency-budget tail-drop + exogenous wireless loss
for the R4 low-resolution H.265 baselines (360p/480p, 4-slice JSON pose & 1-slice binary pose) on the 12 neutral clips.

Writes caches and .pkl outputs under local_data/evidence_20261028/cap_r4/ by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from s21_encode import MTU, bgr_of, parse_annexb, y_of  # noqa: E402

R4_ROOT = REPO_ROOT / "local_data" / "evidence_20261028" / "cap_r4"
CLIPS_DIR = R4_ROOT / "clips"

FPS = 30.0
HDR_B = 40.0
POSE_HZ = 19.407
POSE_JSON_B = 221.1 + HDR_B
POSE_BIN_B = 24.0 + HDR_B

R4_STREAMS = {
    "h265_360p_100":         {"W": 360, "H": 640, "kbps": 100, "n_sl": 4, "pose": "json"},
    "h265_360p_150":         {"W": 360, "H": 640, "kbps": 150, "n_sl": 4, "pose": "json"},
    "h265_480p_150":         {"W": 480, "H": 848, "kbps": 150, "n_sl": 4, "pose": "json"},
    "h265_360p_100_1sl_bin": {"W": 360, "H": 640, "kbps": 100, "n_sl": 1, "pose": "bin"},
}


def yh(y):
    return hashlib.blake2b(y.tobytes(), digest_size=16).hexdigest()


def load_stream_nsl(path: Path, n_sl: int):
    is265 = path.suffix == ".h265"
    raw = path.read_bytes()
    nals = parse_annexb(raw, is265)
    ps_types = (32, 33, 34) if is265 else (7, 8)
    hdr = b""
    prefix = [b""] * L.NF
    vcl = []
    pend = []
    started = False
    for n in nals:
        if not n["vcl"]:
            if not started and n["type"] in ps_types:
                hdr += n["bytes"]
            else:
                pend.append(n["bytes"])
            continue
        started = True
        k = len(vcl) // n_sl
        if pend and k < L.NF:
            prefix[k] += b"".join(pend)
        pend = []
        vcl.append(n)
    assert len(vcl) == L.NF * n_sl, f"{path.name}: {len(vcl)} VCL NALs, expected {L.NF * n_sl}"
    return {"is265": is265, "raw_len": len(raw), "hdr": hdr, "prefix": prefix, "vcl": vcl, "n_sl": n_sl}


def packetize_nsl(st, t_frame, n_sl: int):
    vcl = st["vcl"]
    sl_np = [max(1, int(math.ceil(s["size"] / MTU))) for s in vcl]
    sl_len = [int(math.ceil(s["size"] / n)) for s, n in zip(vcl, sl_np)]
    t, sl, ln = [], [], []
    for k in range(L.NF):
        n_f = sum(sl_np[k * n_sl:(k + 1) * n_sl])
        j = 0
        for s in range(n_sl):
            for _ in range(sl_np[k * n_sl + s]):
                # End-of-frame pacing for 1-slice streams prevents n_f=1 frames from arriving at t_frame[k]+0
                # before the prior frame's 1/30 s display deadline; 4-slice keeps s21_encode.packetize pacing.
                frac = ((j + 1) / n_f) if n_sl == 1 else (j / n_f)
                t.append(t_frame[k] + frac / FPS)
                sl.append(k * n_sl + s)
                ln.append(sl_len[k * n_sl + s])
                j += 1
    n = len(t)
    return {
        "t": np.asarray(t),
        "len": np.asarray(ln),
        "block": np.full(n, -1),
        "pair_slice": np.asarray(sl),
        "pair_pkt": np.arange(n),
    }


def slice_loss_nsl(pk, lost_src, n_sl: int):
    sl = np.zeros(L.NF * n_sl, bool)
    np.logical_or.at(sl, pk["pair_slice"], lost_src[pk["pair_pkt"]])
    return sl


class AUDecoderNSL:
    def __init__(self, st):
        self.st = st
        self.n_sl = st["n_sl"]
        self.ctx = av.CodecContext.create("hevc" if st["is265"] else "h264", "r")
        self.ctx.thread_count = 1
        self.ctx.thread_type = "NONE"

    def decode(self, k, sl_lost=None):
        vcl = self.st["vcl"]
        n_sl = self.n_sl
        data = (
            (self.st["hdr"] if k == 0 else b"")
            + (self.st["prefix"][k] if sl_lost is None or not sl_lost[k * n_sl] else b"")
            + b"".join(vcl[k * n_sl + s]["bytes"] for s in range(n_sl) if sl_lost is None or not sl_lost[k * n_sl + s])
        )
        frs = []
        if data:
            try:
                frs = self.ctx.decode(av.Packet(data))
            except Exception:
                frs = []
        return frs[-1] if frs else None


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


def decode_one_mask_nsl(st, pk, tf, Y0, pkt_frame, n_sl, q_drop, t_arr, dly, eff_lost, cache, pending):
    sl_lost = slice_loss_nsl(pk, eff_lost, n_sl)
    sl_lost[:n_sl] = False  # pre-roll (s22/s133)

    f_arr = np.full(L.NF, np.inf, float)
    f_arr[0] = float(tf[0])
    deliv_idx = np.where(~eff_lost)[0]
    for p_idx in deliv_idx:
        fk = int(pkt_frame[p_idx])
        if fk > 0:
            ta = float(t_arr[p_idx])
            if not np.isfinite(f_arr[fk]) or ta > f_arr[fk]:
                f_arr[fk] = ta

    dl = AUDecoderNSL(st)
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
        # Causal guard (dec_k[ptr] <= i) prevents slot i from displaying a future frame i+1 early
        while ptr < n_dec and dec_t[ptr] <= ti_avail and dec_k[ptr] <= i:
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


def run_clip(cid, conds, caps, b_max_s, stream_names, n_reps_override, det_by_flight: dict):
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    c = L.clip(cid)
    fid = c["flight"]
    ctx = S134.Ctx(c)
    Vq, pids = ctx.V(0.0, 0, None)

    ch_map = {}
    for cond in conds:
        n_r = 1 if cond == "lossless" else (n_reps_override if n_reps_override is not None else L.n_rep(cond))
        for mc in range(n_r):
            ch_map[(cond, mc)] = L.channel(cond, c, mc)

    rows = []
    base = {"clip": cid, "flight": fid, "corridor": c["corridor"], "b_max_s": b_max_s}
    clip_r4_dir = CLIPS_DIR / cid

    for sname in stream_names:
        t_st = time.time()
        cfg = R4_STREAMS[sname]
        W, H, n_sl = cfg["W"], cfg["H"], cfg["n_sl"]
        pose_B = POSE_BIN_B if cfg["pose"] == "bin" else POSE_JSON_B

        # Per-stream pose packets (JSON 261.1 B for 4-slice, binary 64.0 B for 1-slice)
        bg_t_v, bg_B_v = pose_packets(float(ctx.tf[0]), float(ctx.tf[-1]) + 1.0 / FPS, pose_B)

        st = load_stream_nsl(clip_r4_dir / f"{sname}.h265", n_sl)
        pk = packetize_nsl(st, ctx.tf, n_sl)
        pkt_t = pk["t"]
        pkt_B = pk["len"].astype(float) + HDR_B
        pkt_frame = pk["pair_slice"] // n_sl

        ll = json.loads((clip_r4_dir / f"det_lossless_{sname}.json").read_text(encoding="utf-8"))
        cache = dict(ll["det"])
        cap_det_p = clip_r4_dir / f"det_cap_{cid}_{sname}.json"
        if cap_det_p.exists():
            cache.update(json.loads(cap_det_p.read_text(encoding="utf-8")))

        dec0 = AUDecoderNSL(st)
        Y0 = [yh(y_of(dec0.decode(k))) for k in range(L.NF)]
        del dec0

        keys_ll = [L.SAMP[si] for si in range(0, len(L.SAMP), 2)]
        frames_ll = [int(ctx.sf[k]) for k in keys_ll]
        hs_ll = [ll["hash"][k] for k in keys_ll]
        prims_ll = [ctx.prim(("v", hh), cache[hh]["M"], fr_, H, W, 0) for hh, fr_ in zip(hs_ll, frames_ll)]
        it_ll = S134.items_for(ctx, keys_ll, prims_ll, frames_ll, H, W, ("B",), 0, None, blind_sig=(sname, "ll"))
        av_ll = [k / FPS for k in keys_ll]
        _, vid0_SH = S134.evaluate(av_ll, av_ll, ctx.tq_disp, it_ll, Vq, pids, modes=("B",), mems=("W1",))[("B", "W1")]

        # Phase 1: decode unique (cap, eff_lost) masks
        rollouts = {}
        pending = {}
        n_decodes = 0
        for cap in caps:
            q_drop, t_tx, t_arr, dly, _ = merge_and_queue(pkt_t, pkt_B, bg_t_v, bg_B_v, cap, b_max_s)
            mask_memo = {}
            for cond in conds:
                n_r = 1 if cond == "lossless" else (n_reps_override if n_reps_override is not None else L.n_rep(cond))
                for mc in range(n_r):
                    ch = ch_map[(cond, mc)]
                    eff_lost = q_drop | ch.lost(t_tx)
                    mkey = eff_lost.tobytes()
                    if mkey not in mask_memo:
                        mask_memo[mkey] = decode_one_mask_nsl(
                            st, pk, ctx.tf, Y0, pkt_frame, n_sl, q_drop, t_arr, dly, eff_lost, cache, pending
                        )
                        n_decodes += 1
                    rollouts[(cap, cond, mc)] = mask_memo[mkey]

        # Phase 2: GPU batch for newly altered pictures
        if pending:
            if fid not in det_by_flight:
                det_by_flight[fid] = L.Detector(fid)
            det = det_by_flight[fid]
            hs = list(pending)
            ms = det.matched([pending[h] for h in hs])
            for h, mm in zip(hs, ms):
                cache[h] = {"M": mm}
            base_keys = set(ll["det"].keys())
            new_only = {h: v for h, v in cache.items() if h not in base_keys}
            cap_det_p.write_text(json.dumps(new_only), encoding="utf-8")

        # Phase 3: score every rollout
        score_memo = {}
        for (cap, cond, mc), r in rollouts.items():
            hk = lambda k: r["kh"].get(str(k)) or ll["hash"][k]  # noqa: E731
            keys_v, av_v, src_v = S134.video_obs(r, "5Hz")
            hs_v = tuple(hk(k) for k in keys_v)
            skey = (tuple(keys_v), tuple(av_v), hs_v)
            if skey not in score_memo:
                frames_v = [int(ctx.sf[k]) for k in keys_v]
                prims_v = [ctx.prim(("v", hh), cache[hh]["M"], fr_, H, W, 0) for hh, fr_ in zip(hs_v, frames_v)]
                it_v = S134.items_for(ctx, keys_v, prims_v, frames_v, H, W, ("B",), 0, None, blind_sig=(sname, skey))
                A, SH = S134.evaluate(av_v, src_v, ctx.tq_disp, it_v, Vq, pids, modes=("B",), mems=("W1",))[("B", "W1")]
                stt = L.stale_stats(SH, Vq, vid0_SH)
                score_memo[skey] = (
                    S134.counts_row(A, Vq),
                    int(stt["anym"].sum()),
                    int(stt["none_live"].sum()),
                    int(stt["none_live_link"].sum()),
                )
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
        print(
            f"  {cid} {sname} ({W}x{H}, n_sl={n_sl}, pose={cfg['pose']}): "
            f"{n_decodes} unique decodes, {len(pending)} new GPU imgs ({time.time() - t_st:.1f}s)",
            flush=True,
        )

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=S153.NEUTRAL)
    ap.add_argument("--conds", nargs="+", default=["lossless", "Ccell"])
    ap.add_argument("--caps", nargs="+", type=float, default=[float("inf"), 1000.0, 750.0, 500.0, 350.0, 200.0, 100.0])
    ap.add_argument("--bmax", type=float, default=0.5)
    ap.add_argument("--streams", nargs="+", default=list(R4_STREAMS.keys()))
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, default=R4_ROOT)
    ap.add_argument("--update-existing", action="store_true", help="Merge updated --streams into existing cap_*.pkl files")
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    det_by_flight = {}
    dfs = []
    t_all = time.time()
    for cid in a.clips:
        out_p = a.out_dir / f"cap_{cid}_b{int(round(a.bmax * 1000))}.pkl"
        print(f"=== {cid} (bmax={a.bmax}s, conds={a.conds}) ===", flush=True)
        df = run_clip(cid, a.conds, a.caps, a.bmax, a.streams, a.reps, det_by_flight)
        if a.update_existing and out_p.exists():
            prev = pd.read_pickle(out_p)
            kept = prev[~prev.stream.isin(a.streams)]
            df = pd.concat([kept, df], ignore_index=True)
            df.to_pickle(out_p)
        elif len(a.caps) == 7 and set(a.conds) == {"lossless", "Ccell"} and len(a.streams) == len(R4_STREAMS):
            df.to_pickle(out_p)
        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    if len(a.clips) == 12 and len(a.caps) == 7 and set(a.conds) == {"lossless", "Ccell"} and (
        a.update_existing or len(a.streams) == len(R4_STREAMS)
    ):
        all_df.to_pickle(a.out_dir / f"cap_all_b{int(round(a.bmax * 1000))}.pkl")
    print(f"\n=== DONE in {time.time() - t_all:.1f}s ===")
    for (cond, cap, st), g in all_df.groupby(["cond", "cap_kbps", "stream"], sort=True):
        rec = 100.0 * g.tp.sum() / max(g.pairs.sum(), 1)
        qd = g.q_drop_pct.mean()
        tl = g.tot_loss_pct.mean()
        md = g.mean_dly_ms.mean()
        frz = g.frozen_pct.mean()
        stl = 100.0 * g.n_none_live_link.sum() / max(g.n_anym.sum(), 1)
        print(
            f"{cond:8s} C={cap:6.0f} | {st:22s} | recall={rec:5.2f}% | qdrop={qd:5.2f}% | "
            f"loss={tl:5.2f}% | dly={md:5.1f}ms | frz={frz:5.1f}% | stale_link={stl:5.2f}%"
        )


if __name__ == "__main__":
    main()
