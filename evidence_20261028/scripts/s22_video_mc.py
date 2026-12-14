# -*- coding: utf-8 -*-
"""S22 - F-01 (agent V): video Monte Carlo under the physical-time GE channel shared with the twin.

Usage (from local_data/evidence_20261028/weights):
  PY s22_video_mc.py --clip B1 --config h264ir --kbps 500 --p 0 0.05 0.15 0.30 --tb 0.2057 1.0286 3.0857 --mc 50
  Any p / T_B (e.g. a trace-calibrated condition) can be passed; p = 0 runs a single lossless rollout.
Inputs: caches written by S21 (V/<clip>/...). Output: V/<clip>/mc_<config>_<kbps>.jsonl (one row per rollout,
resumable; keys clip/config/kbps/p/tb/mc).

Per rollout (seed = s20.seed_of(clip, p, T_B, mc), identical for every configuration and for the twin, S23):
  1. TimeGE realisation over the flight (pose clock); a packet is lost iff the link is Bad at its send time.
  2. Slice loss (after ideal RS recovery for h264fec). Surviving slices of frame k are decoded as one access
     unit by libavcodec (PyAV), in lockstep with a lossless decoder of the same stream.
     Pre-roll: the first access unit of the window (frame 0) is always delivered, i.e. the receiver is already
     synchronised when the 20 s window starts, as inside a continuous stream (otherwise a window that opens in
     a Bad period has no picture at all, an artefact of the finite clip that penalises the single-IDR
     intra-refresh stream most; the twin has the whole flight as history).
  3. Display model: frame k becomes displayable at index disp_k = k (no FEC). With FEC, a frame whose source
     packets were not all received waits for its block's parity: disp_k = max(6b+7, disp_{k-1}) (decode order
     preserved). At display instant i the screen shows the newest decoded picture with disp_k <= i
     (a standard player: previous picture repeated, no staleness cue).
Metrics (all measured on decoded pictures):
  frozen_pct          frames for which the decoder returned no new picture (S3 definition)
  corrupt30/25_pct    instants whose displayed picture has PSNR-Y < 30/25 dB vs the lossless decode of the
                      same instant (no picture yet = corrupt). All PSNR values are luma PSNR (PSNR-Y).
  psnr_vs_ref_db      mean PSNR of the displayed picture vs the 720p reference, on the 200 sampled instants
                      that have a picture (no sentinel values; no_picture_pct reported separately)
  age_*               display age a(i) = (i - k_shown)/30 s on all 600 instants; stale_new_pct = share with
                      a(i) > tau_s = 1 s  (= video false freshness: no cue by design of a standard player)
  stale_int_pct       share with no INTACT picture (PSNR >= 30 dB vs lossless) displayed in the last 1 s
  recall_disp_pct     YOLOE-26s-seg box with IoU >= 0.25 vs the reference box, on the displayed picture, over
                      reference-positive sampled instants (no picture = miss)
  recall_fresh_pct    as recall_disp but a hit only counts if a(i) <= 1 s (stale pictures = misses)
  recall_s3_pct       as S3: hit only if the displayed picture is the one of instant i
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import cv2  # noqa: E402

from s20_select_clips import VDIR, NF, FPS, channel, load_clips, seed_of  # noqa: E402
from s21_encode import (EXT, FEC_BLOCK, N_SL, SAMP, AUDecoder, bgr_of, detect, hit, load_stream, packetize,  # noqa: E402
                        slice_loss, y_of)
import av  # noqa: E402  (PyAV, path added by s21_encode)

TAU_S = 1.0
RING = 8


def rollout(ctx, p, tb, mc):
    st, pk, fec, clean_boxes, ref_box, pos_set, refY, cleanY = (ctx[k] for k in ("st", "pk", "fec", "clean_boxes", "ref_box",
                                                                                "pos_set", "refY", "cleanY"))
    seed = seed_of(ctx["clip"], p, tb, mc)
    ch = channel(ctx["clip"], ctx["flight"], p, tb, mc)
    lost_src = ch.lost(pk["t"])
    lost_par = ch.lost(pk["par_t"]) if fec else None
    sl_lost = slice_loss(pk, lost_src, lost_par)
    sl_lost[:N_SL] = False      # pre-roll: the receiver is already synchronised when the window starts
    if fec:
        raw = slice_loss(pk, lost_src).reshape(NF, N_SL).any(1)
        raw[0] = False
        avail = np.where(raw, (np.arange(NF) // FEC_BLOCK) * FEC_BLOCK + FEC_BLOCK + 1, np.arange(NF))
        disp = np.maximum.accumulate(avail)
    else:
        disp = np.arange(NF)
    K_of = np.searchsorted(disp, np.arange(NF), side="right") - 1   # last frame displayable at instant i
    dl = AUDecoder(st)
    ring = [None] * RING
    new = np.zeros(NF, bool)
    shown_k = -1; shown = None; shown_ident = False; last_int = -1; scanned = -1
    age_new = np.full(NF, np.inf); age_int = np.full(NF, np.inf)
    corrupt30 = np.zeros(NF, bool); corrupt25 = np.zeros(NF, bool)
    ps_ref = []; at_pos = {}; pending = {}
    for i in range(NF):
        fr = dl.decode(i, sl_lost)
        if fr is not None:
            new[i] = True
            y = y_of(fr)
            ident = bool(np.array_equal(y, cleanY[i]))
            intact = ident or cv2.PSNR(y, cleanY[i]) >= 30.0
            ring[i % RING] = (fr, y, ident, intact)
        else:
            ring[i % RING] = None
        for k in range(scanned + 1, K_of[i] + 1):
            if new[k]:
                assert k > i - RING
                shown = ring[k % RING]; shown_k = k; shown_ident = shown[2]
                if shown[3]:
                    last_int = k
        scanned = max(scanned, K_of[i])
        if shown_k < 0:
            corrupt30[i] = corrupt25[i] = True
        else:
            age_new[i] = (i - shown_k) / FPS
            age_int[i] = (i - last_int) / FPS if last_int >= 0 else np.inf
            if not (shown_ident and shown_k == i):
                v = cv2.PSNR(shown[1], cleanY[i])
                corrupt30[i] = v < 30.0; corrupt25[i] = v < 25.0
        if i % 3 == 0:
            si = i // 3
            if shown_k >= 0:
                ps_ref.append(float(cv2.PSNR(shown[1], refY[si])))
            if si in pos_set:
                at_pos[si] = (shown_k, shown_ident, age_new[i])
                if shown_k >= 0 and not shown_ident and shown_k not in pending:
                    pending[shown_k] = bgr_of(shown[0])
    del dl, ring, shown
    det = dict(zip(pending.keys(), detect(list(pending.values())))) if pending else {}
    h_disp, h_fresh, h_s3 = [], [], []
    for si in sorted(pos_set):
        k, ident, a = at_pos[si]
        if k < 0:
            h = False
        else:
            h = hit(clean_boxes[k] if ident else det[k], ref_box[si])
        h_disp.append(h); h_fresh.append(h and a <= TAU_S); h_s3.append(h and k == SAMP[si])
    st_new = age_new > TAU_S
    # stale episodes (contiguous runs of age > tau_s)
    d = np.diff(np.concatenate([[0], st_new.astype(int), [0]]))
    ep_len = (np.where(d == -1)[0] - np.where(d == 1)[0]) / FPS
    fin = age_new[np.isfinite(age_new)]
    rec = {"clip": ctx["clip"], "config": ctx["config"], "kbps": ctx["kbps"], "p": p, "tb": tb, "mc": mc, "seed": seed,
           "pkt_loss_realised": round(float(lost_src.mean()), 4),
           "par_loss_realised": round(float(lost_par.mean()), 4) if fec else None,
           "slice_loss_pct": round(100 * float(sl_lost.mean()), 2),
           "frozen_pct": round(100 * float((~new).mean()), 2),
           "no_picture_pct": round(100 * float(np.isinf(age_new).mean()), 2),
           "corrupt30_pct": round(100 * float(corrupt30.mean()), 2), "corrupt25_pct": round(100 * float(corrupt25.mean()), 2),
           "psnr_vs_ref_db": round(float(np.mean(ps_ref)), 3) if ps_ref else None,
           "age_mean_s": round(float(fin.mean()), 3) if len(fin) else None,
           "age_p95_s": round(float(np.percentile(fin, 95)), 3) if len(fin) else None,
           "age_max_s": round(float(fin.max()), 3) if len(fin) else None,
           "stale_new_pct": round(100 * float(st_new.mean()), 2), "stale_int_pct": round(100 * float((age_int > TAU_S).mean()), 2),
           "stale_episodes": int(len(ep_len)), "stale_episode_mean_s": round(float(ep_len.mean()), 3) if len(ep_len) else 0.0,
           "n_pos": len(pos_set),
           "recall_disp_pct": round(100 * float(np.mean(h_disp)), 2) if h_disp else None,
           "recall_fresh_pct": round(100 * float(np.mean(h_fresh)), 2) if h_fresh else None,
           "recall_s3_pct": round(100 * float(np.mean(h_s3)), 2) if h_s3 else None,
           "n_yolo_calls": len(pending), "au_assembly": "nonVCL-with-own-frame", "preroll_frame0": True}
    if mc == 0:
        rec["age_samp"] = [None if not np.isfinite(x) else round(float(x), 3) for x in age_new[::3]]
        rec["hit_disp_pos"] = [int(h) for h in h_disp]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True); ap.add_argument("--config", required=True); ap.add_argument("--kbps", type=int, required=True)
    ap.add_argument("--p", type=float, nargs="+", required=True); ap.add_argument("--tb", type=float, nargs="+", required=True)
    ap.add_argument("--mc", type=int, default=50); ap.add_argument("--mc0", type=int, default=0)
    a = ap.parse_args()
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    rec_c = [c for c in load_clips() if c["clip"] == a.clip][0]
    d = VDIR / a.clip
    st = load_stream(d / f"{a.config}_{a.kbps}.{EXT[a.config]}")
    t_frame = np.load(d / "t_frame.npy")
    fec = a.config == "h264fec"
    clean = json.loads((d / f"clean_{a.config}_{a.kbps}.json").read_text())
    ref_box = json.loads((d / "ref_boxes.json").read_text())
    cy = d / f"cleanY_{a.config}_{a.kbps}.npy"
    if not cy.exists():   # lossless luma of every frame, memory-mapped by the rollouts
        dec = AUDecoder(st); arr = np.lib.format.open_memmap(cy.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(NF, 1280, 720))
        for k in range(NF):
            arr[k] = y_of(dec.decode(k))
        arr.flush(); del arr, dec
        os.replace(cy.with_suffix(".tmp.npy"), cy)
    ctx = {"clip": a.clip, "flight": rec_c["flight"], "config": a.config, "kbps": a.kbps, "st": st, "fec": fec,
           "pk": packetize(st, t_frame, fec), "clean_boxes": clean["boxes"], "ref_box": ref_box,
           "pos_set": {si for si, b in enumerate(ref_box) if b is not None}, "refY": np.load(d / "refY_samp.npy", mmap_mode="r"),
           "cleanY": np.load(cy, mmap_mode="r")}
    out = d / f"mc_{a.config}_{a.kbps}.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(l)
            except json.JSONDecodeError:   # a line truncated by an interrupted job is ignored (and recomputed)
                continue
            done.add((round(r["p"], 4), round(r["tb"], 4), r["mc"]))
    t0 = time.time()
    with out.open("a", encoding="utf-8") as fo:
        for p in a.p:
            for tb in (a.tb if p > 0 else [0.0]):   # p < 0: measured-trace replay (s20.channel), T_B unused
                n = 1 if p == 0 else a.mc
                for mc in range(a.mc0, a.mc0 + n):
                    if (round(p, 4), round(tb, 4), mc) in done:
                        continue
                    r = rollout(ctx, p, tb, mc)
                    fo.write(json.dumps(r) + "\n"); fo.flush()
                    done.add((round(p, 4), round(tb, 4), mc))
                print(f"{a.clip} {a.config} {a.kbps} p={p} tb={tb}: done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
