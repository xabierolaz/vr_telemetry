# -*- coding: utf-8 -*-
"""S3 - F-01: video baseline under a channel matched IN TIME with the twin, real decoding, 50 MC.

Inputs (read-only, the authors' own encodes; see README for SHA-256):
  reproducibility/degradation_benchmark/encoded_videos/ref_720p30_20s.mp4         (clip t=15..35 s of M_20_1RR)
  reproducibility/degradation_benchmark/encoded_videos/h26{4,5}_{kbps}kbps_4slice.h26{4,5}
                                                     (x264/x265, 4 slices, GOP 30, 0 B, zerolatency)
Channels per Monte Carlo rollout:
  PP   : authors' per-RTP-packet GE (L_B packets; run_matched_degradation_benchmark.py:537)
  T    : physical-time GE (common.TimeGE) with mean Bad duration T_B seconds. RTP packets of frame k are
         paced uniformly inside the frame interval [k/30, (k+1)/30) s, so a packet is lost iff the link is
         Bad at its send time. The SAME realisation, indexed by time, is applied to the twin's packets of
         flight M_20_1RR (pose 20 Hz and 5 Hz obstacle datagrams, dense real-detector feed) in the same
         20 s window.
Measures (all on decoded frames):
  analytic_freeze_pct : the authors' slice-band counter (for comparison only)
  frozen_pct          : frames for which libavcodec returns no new picture (all slices lost or frame dropped by the
                        decoder); the previous picture stays on screen. Decoding is per access unit (PyAV), exact.
  corrupt30/25_pct    : frames whose PSNR against the LOSSLESS decode of the same stream is < 30 / < 25 dB
  psnr_vs_ref_db      : mean PSNR against the 720p reference on the 200 sampled frames
  recall_iou          : YOLOE-26s-seg hit with IoU >= 0.25 against the reference box, on reference-positive
                        sampled frames; frozen frames count as misses (stale picture); clean rows use IoU too.
  twin_live_pct       : share of the same reference-positive instants at which the twin (Epistemic R1, real
                        detector feed) shows an in-frustum GT support as LIVE_CONFIRMED.
Every rollout is logged so the figure script can recover the exact realisation (seed).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "local_data" / "evidence_20261028" / "pylibs"))  # PyAV (pip --target)
import av  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from common import EVID, FLIGHTS, HEAVY, REPRO, TimeGE, ge_mask_authors, sha256  # noqa: E402

ENC = REPRO / "degradation_benchmark" / "encoded_videos"
N_SL = 4
MTU = 1200.0
CLIP_T0 = 15.0
FPS = 30.0
NF = 600


def parse_annexb(data: bytes, is_h265: bool):
    # tools/run_matched_degradation_benchmark.py:86-114
    import re
    rx = re.compile(rb"\x00\x00\x01|\x00\x00\x00\x01")
    ms = list(rx.finditer(data)); nals = []
    for i, m in enumerate(ms):
        s = m.start(); e = ms[i + 1].start() if i + 1 < len(ms) else len(data); h = m.end()
        if h >= e:
            continue
        b0 = data[h]
        if not is_h265:
            t = b0 & 0x1F; vcl = t in (1, 5)
        else:
            t = (b0 >> 1) & 0x3F; vcl = 0 <= t <= 31
        nals.append({"vcl": vcl, "bytes": data[s:e], "size": e - s})
    return nals


def decode(path):
    cap = cv2.VideoCapture(str(path)); fr = []
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            break
        fr.append(f)
    cap.release()
    return fr


def decode_aus(hdr, vcl, nfr, sl_lost, is265):
    """Exact per-access-unit decoding with libavcodec through PyAV (single thread, no frame delay):
    the surviving slices of frame fi are fed as ONE packet; the decoder returns 1 picture (possibly
    concealed) or 0 pictures (frame dropped by the decoder). Returns a list with an ndarray or None per AU.
    This replaces the frame-count mapping of run_matched_degradation_benchmark.py:585-593, which assumes
    one decoded picture per frame with >=1 surviving slice (not true for libavcodec, see README)."""
    ctx = av.CodecContext.create("hevc" if is265 else "h264", "r")
    ctx.thread_count = 1; ctx.thread_type = "NONE"
    out = []
    for fi in range(nfr):
        data = (hdr if fi == 0 else b"") + b"".join(vcl[fi * N_SL + s]["bytes"] for s in range(N_SL) if not sl_lost[fi * N_SL + s])
        frs = []
        if data:
            try:
                frs = ctx.decode(av.Packet(data))
            except Exception:  # undecodable packet = no picture
                frs = []
        out.append(frs[-1].to_ndarray(format="bgr24") if frs else None)
    return out


def psnr(a, b):
    # cv2.PSNR (C++), identical definition 10 log10(255^2/MSE); identical frames return a large value (clipped later)
    return float(cv2.PSNR(a, b))


def iou(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1]); ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1])); a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter)


def twin_states_window(tl, c1, pose_lost, t_query):
    """Epistemic R1 on one flight timeline with given per-tick copy-1 loss and per-tick 4x pose loss.
    Returns for each query time whether some in-true-frustum GT support is LIVE (age <= 1 s)."""
    t = tl["t"]; V = tl["V"]; F = tl["feeds"]["dense"]
    n, P = V.shape
    ls = np.full(P, -np.inf)
    live_any = np.zeros(n, bool); infov_any = np.zeros(n, bool)
    for si in range(n):
        hit = F[si] & (not c1[si])
        ls = np.where(hit, t[si], ls)
        live = (t[si] - ls) <= 1.0
        live_any[si] = bool((live & V[si]).any()); infov_any[si] = bool(V[si].any())
    idx = np.clip(np.searchsorted(t, t_query, side="right") - 1, 0, n - 1)
    return live_any[idx], infov_any[idx]


def main():
    args = sys.argv[1:]
    n_mc_main = int(args[0]) if args else 50
    n_mc_other = int(args[1]) if len(args) > 1 else 10
    only_codec = args[2] if len(args) > 2 else None
    only_kbps = int(args[3]) if len(args) > 3 else None
    tag = (only_codec.replace(".", "") if only_codec else "all") + (f"_{only_kbps}" if only_kbps else "")
    HEAVY.mkdir(parents=True, exist_ok=True)
    out_jsonl = HEAVY / f"video_matched_rollouts_{tag}.jsonl"
    done = set()
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            r = json.loads(l); done.add((r["codec"], r["kbps"], r["channel"], r["p_loss"], r["burst"], r["mc"]))
    dev = 0 if torch.cuda.is_available() else "cpu"
    yoloe = YOLO(str(FLIGHTS / "yoloe-26s-seg.pt"), task="segment")
    yoloe.set_classes(["power transmission tower", "electric pylon", "utility pole", "antenna tower"])
    samp = list(range(0, NF, 3))
    ref = decode(ENC / "ref_720p30_20s.mp4")[:NF]
    ref_s = [ref[i] for i in samp]
    del ref  # memory: keep only the 200 sampled reference frames
    preds = yoloe.predict(ref_s, verbose=False, conf=0.06, imgsz=640, device=dev)
    ref_box = {}
    for si, r in zip(range(len(samp)), preds):
        if r.boxes is not None and len(r.boxes):
            b = max(r.boxes, key=lambda x: float(x.conf)); ref_box[si] = [float(v) for v in b.xyxy[0].tolist()]
    pos = sorted(ref_box)
    print(f"reference: {len(samp)} sampled frames, {len(pos)} positive")

    # twin timeline of M_20_1RR (dense real detector feed), built by S2's code
    from s2_twin_recalc import build_timelines, DT_STEP
    TL, _ = build_timelines()
    tl = [x for x in TL if x["fid"] == "M_20_1RR"][0]
    t_pos = np.array([CLIP_T0 + samp[si] / FPS for si in pos])

    conds = [("PP", 0.15, 5), ("PP", 0.30, 5),
             ("T", 0.15, 5 / 136.0), ("T", 0.15, 5 * DT_STEP), ("T", 0.15, 15 * DT_STEP),
             ("T", 0.30, 5 * DT_STEP), ("T", 0.30, 15 * DT_STEP)]
    streams = [("H.264", k, False) for k in (100, 250, 500, 1000, 2000)] + [("H.265", k, True) for k in (100, 250, 500, 1000, 2000)]
    if only_codec:
        streams = [s_ for s_ in streams if s_[0] == only_codec]
    if only_kbps:
        streams = [s_ for s_ in streams if s_[1] == only_kbps]
    # headline bitrate first so that it is complete even if the run is interrupted
    streams.sort(key=lambda s_: (s_[1] != 500, s_[1]))
    clean_rows = []
    t_start = time.time()
    with out_jsonl.open("a", encoding="utf-8") as fo:
        for codec, kbps, is265 in streams:
            ext = "h265" if is265 else "h264"
            spath = ENC / f"{codec.lower().replace('.', '')}_{kbps}kbps_4slice.{ext}"
            raw = spath.read_bytes()
            nals = parse_annexb(raw, is265)
            hdr = b"".join(n["bytes"] for n in nals if not n["vcl"])
            vcl = [n for n in nals if n["vcl"]]
            nfr = min(NF, len(vcl) // N_SL)
            sl_pk = [max(1, int(math.ceil(s["size"] / MTU))) for s in vcl[: nfr * N_SL]]
            # send time of every RTP packet: paced inside its frame interval
            pk_t = []; pk_slice = []
            for fi in range(nfr):
                n_f = sum(sl_pk[fi * N_SL:(fi + 1) * N_SL]); j = 0
                for s in range(N_SL):
                    for _ in range(sl_pk[fi * N_SL + s]):
                        pk_t.append(CLIP_T0 + (fi + j / n_f) / FPS); pk_slice.append(fi * N_SL + s); j += 1
            pk_t = np.asarray(pk_t); pk_slice = np.asarray(pk_slice)
            clean = decode_aus(hdr, vcl, nfr, np.zeros(nfr * N_SL, bool), is265)
            assert all(c_ is not None for c_ in clean), "lossless decode must return one picture per AU"
            cp = yoloe.predict([clean[samp[si]] for si in pos], verbose=False, conf=0.06, imgsz=640, device=dev)
            c_hits = 0
            for si, r in zip(pos, cp):
                if r.boxes is not None and len(r.boxes) and max(iou([float(v) for v in b.xyxy[0].tolist()], ref_box[si]) for b in r.boxes) >= 0.25:
                    c_hits += 1
            clean_rows.append({"codec": codec, "kbps": kbps, "actual_kbps": round(8 * len(raw) / 20.0 / 1000, 1),
                               "psnr_clean_vs_ref_db": round(float(np.mean([psnr(clean[samp[i]], ref_s[i]) for i in range(len(samp))])), 2),
                               "clean_recall_any_box_pct": None, "clean_recall_iou25_pct": round(100 * c_hits / len(pos), 1),
                               "n_pos": len(pos), "pkts_per_s": round(len(pk_t) / 20.0, 1)})
            # authors' clean recall (any box, no IoU): kept for the old-vs-new table
            clean_rows[-1]["clean_recall_any_box_pct"] = round(100 * sum(1 for r in cp if r.boxes is not None and len(r.boxes)) / len(pos), 1)
            n_mc = n_mc_main if kbps == 500 else n_mc_other
            for ch, p, burst in conds:
                for mc in range(n_mc):
                    key = (codec, kbps, ch, p, round(burst, 4), mc)
                    if key in done:
                        continue
                    seed = 900000 + (kbps * 10 + (5 if is265 else 4)) * 1000 + int(p * 100) * 10 + mc + (0 if ch == "PP" else 100000 + int(round(burst * 1000)) * 7)
                    rng = np.random.default_rng(seed)
                    if ch == "PP":
                        lost = ge_mask_authors(len(pk_t), p, burst, rng); chan = None
                    else:
                        chan = TimeGE(0.0, 75.0, p, burst, rng); lost = chan.lost(pk_t)
                    sl_lost = np.zeros(nfr * N_SL, bool)
                    np.logical_or.at(sl_lost, pk_slice, lost)
                    chunks = [hdr]; all_lost = np.zeros(nfr, bool); corr = np.zeros(nfr); band = np.zeros(N_SL, bool)
                    for fi in range(nfr):
                        if fi % 30 == 0:
                            band[:] = False
                        fl = sl_lost[fi * N_SL:(fi + 1) * N_SL]
                        for s in range(N_SL):
                            if fl[s]:
                                band[s] = True
                            else:
                                chunks.append(vcl[fi * N_SL + s]["bytes"])
                        all_lost[fi] = fl.all(); corr[fi] = band.mean()
                    dec = decode_aus(hdr, vcl, nfr, sl_lost, is265)
                    no_out = np.array([d_ is None for d_ in dec])
                    n_dec = int((~no_out).sum()); n_expect = int((~all_lost).sum())
                    ps_clean = np.zeros(nfr); samp_set = {samp[i]: i for i in range(len(samp))}
                    keep = {}; last = None; stale = np.zeros(nfr, bool)
                    for fi in range(nfr):
                        if dec[fi] is not None:
                            last = dec[fi]
                        else:
                            stale[fi] = True   # nothing new to display: previous picture is repeated (frozen)
                        if last is None:
                            ps_clean[fi] = 0.0
                        else:
                            ps_clean[fi] = psnr(last, clean[fi])
                            if fi in samp_set:
                                keep[fi] = last
                    del dec
                    rec = {"codec": codec, "kbps": kbps, "channel": ch, "p_loss": p, "burst": round(burst, 4), "mc": mc, "seed": seed,
                           "pkt_loss_realised": round(float(lost.mean()), 4), "n_decoded": n_dec, "n_expected": n_expect,
                           "analytic_freeze_pct": round(100 * float(np.mean(corr > 0.25)), 2), "all_slices_lost_pct": round(100 * float(all_lost.mean()), 2),
                           "frozen_pct": round(100 * float(stale.mean()), 2)}
                    if n_dec == 0:
                        rec.update({"decode_failed": True, "corrupt30_pct": 100.0, "corrupt25_pct": 100.0, "psnr_vs_ref_db": None, "recall_iou_pct": 0.0})
                    else:
                        rec["corrupt30_pct"] = round(100 * float(np.mean(ps_clean < 30.0)), 2)
                        rec["corrupt25_pct"] = round(100 * float(np.mean(ps_clean < 25.0)), 2)
                        rec["psnr_vs_clean_median_db"] = round(float(np.median(np.minimum(ps_clean, 99))), 2)
                        rec["psnr_vs_ref_db"] = round(float(np.mean([psnr(keep[samp[i]], ref_s[i]) for i in range(len(samp)) if samp[i] in keep])), 2)
                        inf_si = [si for si in pos if not stale[samp[si]] and samp[si] in keep]
                        hits = np.zeros(len(pos), bool)
                        if inf_si:
                            rp = yoloe.predict([keep[samp[si]] for si in inf_si], verbose=False, conf=0.06, imgsz=640, device=dev)
                            for si, r in zip(inf_si, rp):
                                if r.boxes is not None and len(r.boxes) and max(iou([float(v) for v in b.xyxy[0].tolist()], ref_box[si]) for b in r.boxes) >= 0.25:
                                    hits[pos.index(si)] = True
                        rec["recall_iou_pct"] = round(100 * float(hits.mean()), 2)
                    # twin under the same realisation (time channel only)
                    if chan is not None:
                        c1 = chan.lost(tl["t"]); pl = chan.lost(tl["pose_t"])
                        live, infov = twin_states_window(tl, c1, pl, t_pos)
                        rec["twin_live_at_pos_pct"] = round(100 * float(live.mean()), 2)
                        rec["twin_infov_at_pos_pct"] = round(100 * float(infov.mean()), 2)
                        rec["twin_obstacle_pkt_loss_window"] = round(float(c1[(tl["t"] >= 15) & (tl["t"] < 35)].mean()), 3)
                    fo.write(json.dumps(rec) + "\n"); fo.flush()
                print(f"{codec} {kbps} {ch} p={p} B={burst:.3f}: done ({time.time() - t_start:.0f} s)")
    (HEAVY / f"video_clean_rows_{tag}.json").write_text(json.dumps(clean_rows, indent=2), encoding="utf-8")
    # twin at p=0 on the same instants (no loss)
    live0, infov0 = twin_states_window(tl, np.zeros(len(tl["t"]), bool), np.zeros_like(tl["pose_t"], bool), t_pos)
    meta = {"n_pos": len(pos), "twin_live_at_pos_p0_pct": round(100 * float(live0.mean()), 2),
            "twin_infov_at_pos_pct": round(100 * float(infov0.mean()), 2),
            "inputs": {p.name: sha256(p) for p in sorted(ENC.glob("h26*_4slice.h26*")) + [ENC / "ref_720p30_20s.mp4"]},
            "cv2": cv2.__version__, "torch": torch.__version__, "ultralytics": __import__("ultralytics").__version__}
    (HEAVY / f"video_matched_meta_{tag}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
