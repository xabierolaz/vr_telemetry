# -*- coding: utf-8 -*-
"""S21 - F-01 (agent V): re-encode every clip with the paper's parameters, protected configurations, parity
check against the authors' encodes, and the per-clip caches used by the Monte Carlo (S22).

Usage:  PY s21_encode.py <clip> [kbps ...]          (default kbps: 100 250 500 1000 2000)
Run from local_data/evidence_20261028/weights (mobileclip2_b.ts for YOLOE.set_classes).

Configurations (all: 720x1280 portrait, 30 fps, 20 s, 4 slices/frame, no B-frames, veryfast, zerolatency,
Annex-B, ffmpeg 8.1.2 system build; parameters of run_matched_degradation_benchmark.py:375-379/:436-447):
  h264    libx264, CBR-like -b:v=-maxrate=R, bufsize 2R, GOP 30 (IDR every 1 s)           [paper]
  h265    libx265, same rate control, keyint=30                                           [paper]
  h264ir  libx264, same rate control, intra-refresh=1: periodic intra refresh with a 30-frame
          (1 s) refresh wave, a single IDR at frame 0 and no further IDR (checked from the NAL types)
  h264fec libx264 periodic GOP (as h264) encoded at a LOWER source rate R_s, protected by a systematic
          packet-level MDS erasure code (Reed-Solomon over GF(2^8), ideal decoding: a block is fully recovered
          iff >= n_src of its n_src + n_par packets arrive). Block = the VCL bytes of 6 frames (200 ms) carried
          in n_src = ceil(B/1200) equal-length source packets; n_par = ceil(0.25 n_src) parity packets of the
          same length, sent paced during the next frame interval (see packetize()). R_s is the largest value on
          a 2.5 %-of-R grid such that source + parity bytes do not exceed the bytes of the unprotected h264
          stream at the same target R (same total rate).
All PSNR values are computed on the luma plane (PSNR-Y, the usual definition in video coding; S3 used BGR).
Per clip caches (local_data/evidence_20261028/V/<clip>/): ref.mp4, refY_samp.npy (luma of the 200 sampled
reference frames), ref_boxes.json (YOLOE top-1 box per sampled frame), <cfg>_<R>.<ext>, clean_<cfg>_<R>.json
(clean metrics + YOLOE boxes on all 600 losslessly decoded frames).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "local_data" / "evidence_20261028" / "pylibs"))  # PyAV
import av  # noqa: E402

from common import FLIGHTS, FLIGHTS_CFG, REPRO, sha256  # noqa: E402
from s20_select_clips import VDIR, NF, FPS, load_clips  # noqa: E402

N_SL = 4
MTU = 1200.0
FEC_BLOCK = 6
FEC_RATIO = 0.25
CONFIGS = ("h264", "h265", "h264ir", "h264fec")
EXT = {"h264": "h264", "h265": "h265", "h264ir": "h264", "h264fec": "h264"}
SAMP = list(range(0, NF, 3))
AUTH_ENC = REPRO / "degradation_benchmark" / "encoded_videos"


# ---------------------------------------------------------------- bitstream helpers
def parse_annexb(data: bytes, is_h265: bool):
    """Annex-B NAL splitter (same rule as tools/run_matched_degradation_benchmark.py:86-114 / S3)."""
    rx = re.compile(rb"\x00\x00\x01|\x00\x00\x00\x01")
    ms = list(rx.finditer(data)); nals = []
    for i, m in enumerate(ms):
        s = m.start(); e = ms[i + 1].start() if i + 1 < len(ms) else len(data); h = m.end()
        if h >= e:
            continue
        b0 = data[h]
        t = (b0 >> 1) & 0x3F if is_h265 else b0 & 0x1F
        vcl = (0 <= t <= 31) if is_h265 else t in (1, 5)
        nals.append({"vcl": vcl, "type": t, "bytes": data[s:e], "size": e - s})
    return nals


def load_stream(path: Path):
    """Access units in decode order. Non-VCL NAL units are kept with the frame they precede (S3 moved ALL of
    them to frame 0, which hides the recovery-point SEIs of an intra-refresh stream from the decoder):
      hdr        parameter sets before the first slice (SPS/PPS[/VPS]); signalled out of band, never lost
      prefix[k]  every other non-VCL NAL preceding frame k (SEI, repeated parameter sets, AUD); carried in the
                 packet of slice 0 of frame k, i.e. lost iff that slice is lost."""
    is265 = path.suffix == ".h265"
    raw = path.read_bytes()
    nals = parse_annexb(raw, is265)
    ps_types = (32, 33, 34) if is265 else (7, 8)
    hdr = b""; prefix = [b""] * NF; vcl = []; pend = []; started = False
    for n in nals:
        if not n["vcl"]:
            if not started and n["type"] in ps_types:
                hdr += n["bytes"]
            else:
                pend.append(n["bytes"])
            continue
        started = True
        k = len(vcl) // N_SL
        if pend and k < NF:
            prefix[k] += b"".join(pend)
        pend = []
        vcl.append(n)
    assert len(vcl) == NF * N_SL, f"{path.name}: {len(vcl)} VCL NALs, expected {NF * N_SL}"
    return {"is265": is265, "raw_len": len(raw), "hdr": hdr, "prefix": prefix, "vcl": vcl}


def packetize(st, t_frame, fec: bool):
    """Source packets and their send times. Returns dict with
      t, len, block        : per source packet (block = FEC block id, -1 without FEC)
      pair_slice, pair_pkt : slice <-> packet incidence (a slice is lost iff one of its packets is lost
                             and not recovered)
      par_t, par_block, par_len : FEC parity packets (empty without FEC)
    Without FEC (paper / S3): every slice -> ceil(size/MTU) packets of equal length, paced uniformly in its
    frame interval [t_k, t_k + 1/30).
    With FEC: the VCL bytes of a block of FEC_BLOCK frames are carried in n_src = ceil(B/MTU) equal-length
    packets (RTP aggregation/fragmentation, so that parity packets need no padding); each packet is sent when
    its last byte has been produced (bytes of frame k produced uniformly over [t_k, t_k + 1/30)); then
    n_par = ceil(FEC_RATIO n_src) parity packets of the same length are sent paced over the next frame
    interval. Ideal MDS (Reed-Solomon) erasure decoding per block."""
    vcl = st["vcl"]
    out = {"par_t": np.zeros(0), "par_block": np.zeros(0, int), "par_len": np.zeros(0, int)}
    if not fec:
        sl_np = [max(1, int(math.ceil(s["size"] / MTU))) for s in vcl]
        sl_len = [int(math.ceil(s["size"] / n)) for s, n in zip(vcl, sl_np)]
        t, sl, ln = [], [], []
        for k in range(NF):
            n_f = sum(sl_np[k * N_SL:(k + 1) * N_SL]); j = 0
            for s in range(N_SL):
                for _ in range(sl_np[k * N_SL + s]):
                    t.append(t_frame[k] + (j / n_f) / FPS); sl.append(k * N_SL + s); ln.append(sl_len[k * N_SL + s]); j += 1
        n = len(t)
        out.update(t=np.asarray(t), len=np.asarray(ln), block=np.full(n, -1), pair_slice=np.asarray(sl), pair_pkt=np.arange(n))
        return out
    t, ln, bl, ps, pp, pt, pb, pl = [], [], [], [], [], [], [], []
    for b in range(int(math.ceil(NF / FEC_BLOCK))):
        ks = range(b * FEC_BLOCK, min(NF, (b + 1) * FEC_BLOCK))
        sizes = [vcl[k * N_SL + s]["size"] for k in ks for s in range(N_SL)]
        B = int(sum(sizes)); n_src = int(math.ceil(B / MTU)); L = int(math.ceil(B / n_src))
        # time of each byte boundary: frame k bytes uniformly over its interval
        fr_bytes = [sum(vcl[k * N_SL + s]["size"] for s in range(N_SL)) for k in ks]
        cum_fr = np.concatenate([[0], np.cumsum(fr_bytes)])

        def t_of(byte_pos):  # time at which byte `byte_pos` (0-based, inclusive) has been produced
            i = int(np.searchsorted(cum_fr, byte_pos, side="right") - 1)
            k = list(ks)[i]
            return t_frame[k] + ((byte_pos - cum_fr[i] + 1) / fr_bytes[i]) / FPS
        p0 = len(t)
        for j in range(n_src):
            t.append(t_of(min((j + 1) * L, B) - 1)); ln.append(L); bl.append(b)
        off = 0; si = 0
        for k in ks:
            for s in range(N_SL):
                sz = vcl[k * N_SL + s]["size"]
                for j in range(off // L, (off + sz - 1) // L + 1):
                    ps.append(k * N_SL + s); pp.append(p0 + j)
                off += sz; si += 1
        n_par = int(math.ceil(FEC_RATIO * n_src))
        k_next = (b + 1) * FEC_BLOCK
        t0 = t_frame[k_next] if k_next < NF else t_frame[NF - 1] + 1.0 / FPS
        for j in range(n_par):
            pt.append(t0 + (j / n_par) / FPS); pb.append(b); pl.append(L)
    out.update(t=np.asarray(t), len=np.asarray(ln), block=np.asarray(bl), pair_slice=np.asarray(ps), pair_pkt=np.asarray(pp),
               par_t=np.asarray(pt), par_block=np.asarray(pb, int), par_len=np.asarray(pl, int))
    return out


def slice_loss(pk, lost_src, lost_par=None):
    """Per-slice loss after (optional) FEC recovery. lost_src/lost_par: boolean per source/parity packet."""
    lost_eff = lost_src.copy()
    if lost_par is not None and len(pk["par_t"]):
        nb = int(pk["block"].max()) + 1
        n_src = np.bincount(pk["block"], minlength=nb)
        rx = np.bincount(pk["block"], weights=~lost_src, minlength=nb) + np.bincount(pk["par_block"], weights=~lost_par, minlength=nb)
        rec = rx >= n_src
        lost_eff &= ~rec[pk["block"]]
    sl = np.zeros(NF * N_SL, bool)
    np.logical_or.at(sl, pk["pair_slice"], lost_eff[pk["pair_pkt"]])
    return sl


def total_bytes(st, pk):
    return st["raw_len"] + int(pk["par_len"].sum())


class AUDecoder:
    """Exact per-access-unit decoding with libavcodec (PyAV), single thread, default decoder flags (as S3.decode_aus,
    except that non-VCL NAL units stay with their own access unit, see load_stream)."""

    def __init__(self, st):
        self.st = st
        self.ctx = av.CodecContext.create("hevc" if st["is265"] else "h264", "r")
        self.ctx.thread_count = 1; self.ctx.thread_type = "NONE"

    def decode(self, k, sl_lost=None):
        vcl = self.st["vcl"]
        data = (self.st["hdr"] if k == 0 else b"") +             (self.st["prefix"][k] if sl_lost is None or not sl_lost[k * N_SL] else b"") + b"".join(
            vcl[k * N_SL + s]["bytes"] for s in range(N_SL) if sl_lost is None or not sl_lost[k * N_SL + s])
        frs = []
        if data:
            try:
                frs = self.ctx.decode(av.Packet(data))
            except Exception:
                frs = []
        return frs[-1] if frs else None


def y_of(fr):
    """Luma plane of a decoded av.VideoFrame (yuv420p) as a contiguous uint8 array (no colour conversion)."""
    pl = fr.planes[0]
    return np.ascontiguousarray(np.frombuffer(pl, np.uint8).reshape(fr.height, pl.line_size)[:, :fr.width])


def bgr_of(fr):
    return fr.to_ndarray(format="bgr24")


def iou(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1]); ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1])); a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter)


def hit(boxes, ref_box):
    return bool(boxes) and max(iou(b, ref_box) for b in boxes) >= 0.25


# ---------------------------------------------------------------- YOLOE
_YOLO = None


def yolo():
    global _YOLO
    if _YOLO is None:
        from ultralytics import YOLO
        _YOLO = YOLO(str(FLIGHTS / "yoloe-26s-seg.pt"), task="segment")
        _YOLO.set_classes(["power transmission tower", "electric pylon", "utility pole", "antenna tower"])
    return _YOLO


def detect(frames, top1=False):
    import torch
    dev = 0 if torch.cuda.is_available() else "cpu"
    out = []
    for i in range(0, len(frames), 32):
        for r in yolo().predict(frames[i:i + 32], verbose=False, conf=0.06, imgsz=640, device=dev):
            if r.boxes is None or len(r.boxes) == 0:
                out.append(None if top1 else [])
            elif top1:
                b = max(r.boxes, key=lambda x: float(x.conf)); out.append([float(v) for v in b.xyxy[0].tolist()])
            else:
                out.append([[float(v) for v in b.xyxy[0].tolist()] for b in r.boxes])
    return out


# ---------------------------------------------------------------- encoding
def ffmpeg():
    ff = shutil.which("ffmpeg")
    return ff, subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]


def enc_cmd(ff, ref, cfg, kbps, out):
    base = [ff, "-y", "-i", str(ref)]
    rc = ["-b:v", f"{kbps}k", "-maxrate", f"{kbps}k", "-bufsize", f"{kbps * 2}k", "-g", "30", "-bf", "0",
          "-preset", "veryfast", "-tune", "zerolatency"]
    if cfg == "h265":
        return base + ["-c:v", "libx265"] + rc + ["-x265-params", "slices=4:keyint=30:min-keyint=30:bframes=0", "-an", "-f", "hevc", str(out)]
    xp = "threads=4:slices=4:keyint=30:min-keyint=30:bframes=0" + (":intra-refresh=1" if cfg == "h264ir" else "")
    return base + ["-c:v", "libx264"] + rc + ["-x264-params", xp, "-an", "-f", "h264", str(out)]


def clip_dir(clip):
    d = VDIR / clip; d.mkdir(parents=True, exist_ok=True); return d


def make_ref(clip_rec):
    ff, _ = ffmpeg()
    d = clip_dir(clip_rec["clip"]); ref = d / "ref.mp4"
    if not ref.exists():
        subprocess.run([ff, "-y", "-ss", f"{clip_rec['t0_video_s']:.1f}", "-t", "20.0", "-i", str(FLIGHTS_CFG[clip_rec["flight"]]["video"]),
                        "-vf", "scale=720:1280,fps=30", "-frames:v", str(NF), "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-an", str(ref)],
                       capture_output=True, check=True)
    return ref


def decode_file(path, n=NF):
    """Returns (BGR list, Y list) of the first n frames."""
    bgr, ys = [], []
    with av.open(str(path)) as c:
        for fr in c.decode(video=0):
            bgr.append(bgr_of(fr)); ys.append(y_of(fr))
            if len(bgr) >= n:
                break
    return bgr, ys


def psnr(a, b):
    import cv2
    return float(cv2.PSNR(a, b))


def encode_one(clip, cfg, kbps, ref, t_frame, info):
    ff, _ = ffmpeg()
    d = clip_dir(clip)
    out = d / f"{cfg}_{kbps}.{EXT[cfg]}"
    if cfg != "h264fec":
        if not out.exists():
            subprocess.run(enc_cmd(ff, ref, cfg, kbps, out), capture_output=True, check=True)
        return out, {"source_kbps_target": kbps}
    # FEC: find the largest source rate on a 2.5 % grid whose source+parity bytes <= unprotected h264 bytes
    base = load_stream(d / f"h264_{kbps}.h264")
    budget = base["raw_len"]
    meta_p = d / f"h264fec_{kbps}.json"
    if out.exists() and meta_p.exists():
        return out, json.loads(meta_p.read_text())
    chosen = None
    for frac in np.arange(0.85, 0.40, -0.025):
        rs = int(round(kbps * frac))
        tmp = d / f"_fec_try_{kbps}_{rs}.h264"
        subprocess.run(enc_cmd(ff, ref, "h264", rs, tmp), capture_output=True, check=True)
        st = load_stream(tmp); pk = packetize(st, t_frame, True)
        tb = total_bytes(st, pk)
        if tb <= budget:
            chosen = {"source_kbps_target": rs, "source_frac": round(float(frac), 3), "source_bytes": st["raw_len"],
                      "parity_bytes": int(pk["par_len"].sum()), "total_bytes": tb, "budget_bytes_h264": budget,
                      "n_src_pkts": int(len(pk["t"])), "n_par_pkts": int(len(pk["par_t"]))}
            shutil.move(str(tmp), str(out))
            break
        tmp.unlink()
    for f in d.glob(f"_fec_try_{kbps}_*.h264"):
        f.unlink()
    meta_p.write_text(json.dumps(chosen, indent=2))
    return out, chosen


def main():
    clip = sys.argv[1]
    kbps_list = [int(x) for x in sys.argv[2:]] or [100, 250, 500, 1000, 2000]
    rec = [c for c in load_clips() if c["clip"] == clip][0]
    from s20_select_clips import clip_phys_times
    t_frame, src_f = clip_phys_times(rec["flight"], rec["t0_video_s"])
    d = clip_dir(clip)
    if not (d / "t_frame.npy").exists():
        np.save(d / "t_frame.npy", t_frame)
    t_start = time.time()
    ref = make_ref(rec)
    ref_all, ref_y = decode_file(ref)
    assert len(ref_all) == NF, f"ref has {len(ref_all)} frames"
    ref_s = np.stack([ref_all[i] for i in SAMP])
    refY = np.stack([ref_y[i] for i in SAMP])
    if not (d / "refY_samp.npy").exists():   # may be memory-mapped by running S22 jobs
        np.save(d / "refY_samp.npy", refY)
    else:
        assert np.array_equal(np.load(d / "refY_samp.npy", mmap_mode="r"), refY)
    rb_p = d / "ref_boxes.json"
    if rb_p.exists():
        ref_box = json.loads(rb_p.read_text())
    else:
        ref_box = detect(list(ref_s), top1=True)
        rb_p.write_text(json.dumps(ref_box))
    pos = [si for si, b in enumerate(ref_box) if b is not None]
    meta = {"clip": rec, "ref_sha256": sha256(ref), "n_samp": len(SAMP), "n_pos": len(pos), "ffmpeg": ffmpeg()[1],
            "src_video_sha256": None, "src_frames_first_last": [int(src_f[0]), int(src_f[-1])]}
    if clip == "A1":   # parity with the authors' reference clip
        a, _ = decode_file(AUTH_ENC / "ref_720p30_20s.mp4")
        diffs = [float(np.abs(x.astype(int) - y.astype(int)).max()) for x, y in zip(a, ref_all)]
        meta["parity_ref_vs_authors"] = {"max_abs_pixel_diff": max(diffs), "n_frames": len(a),
                                         "authors_ref_sha256": sha256(AUTH_ENC / "ref_720p30_20s.mp4")}
        del a
    del ref_all, ref_y
    encs = []
    for kbps in kbps_list:
        for cfg in CONFIGS:
            out, extra = encode_one(clip, cfg, kbps, ref, t_frame, meta)
            st = load_stream(out)
            pk = packetize(st, t_frame, cfg == "h264fec")
            types = [n["type"] for n in st["vcl"]]
            idr = sum(1 for k in range(NF) if (types[k * N_SL] in (5,) if not st["is265"] else 16 <= types[k * N_SL] <= 21))
            cp = d / f"clean_{cfg}_{kbps}.json"
            if cp.exists():
                c = json.loads(cp.read_text())
            else:
                dec = AUDecoder(st); clean = []; cleanY = []
                for k in range(NF):
                    fr = dec.decode(k)
                    assert fr is not None, "lossless decode must return one picture per AU"
                    clean.append(bgr_of(fr)); cleanY.append(y_of(fr))
                boxes = detect(clean)
                ps = [psnr(cleanY[SAMP[i]], refY[i]) for i in range(len(SAMP))]
                c = {"boxes": boxes, "psnr_vs_ref_samp": ps,
                     "hit_pos": [hit(boxes[SAMP[si]], ref_box[si]) for si in pos]}
                if clip == "A1" and cfg in ("h264", "h265"):
                    ap = AUTH_ENC / f"{cfg}_{kbps}kbps_4slice.{EXT[cfg]}"
                    if ap.exists():
                        sa = load_stream(ap); da = AUDecoder(sa)
                        pa = [psnr(y_of(da.decode(k)), cleanY[k]) for k in range(NF)]
                        c["parity_vs_authors"] = {"authors_bytes": sa["raw_len"], "ours_bytes": st["raw_len"],
                                                  "authors_sha256": sha256(ap), "identical_bitstream": sha256(ap) == sha256(out),
                                                  "psnr_ours_vs_authors_decode_mean_db": round(float(np.mean(np.minimum(pa, 100))), 2),
                                                  "psnr_ours_vs_authors_decode_min_db": round(float(np.min(pa)), 2)}
                del clean, cleanY
                cp.write_text(json.dumps(c))
            encs.append({"clip": clip, "config": cfg, "kbps": kbps, "file": out.name, "sha256": sha256(out),
                         "bytes": st["raw_len"], "actual_kbps": round(8 * st["raw_len"] / 20 / 1000, 1),
                         "total_kbps_incl_parity": round(8 * total_bytes(st, pk) / 20 / 1000, 1),
                         "n_idr_frames": idr, "pkts_per_s": round((len(pk["t"]) + len(pk["par_t"])) / 20.0, 1),
                         "clean_psnr_vs_ref_db": round(float(np.mean(c["psnr_vs_ref_samp"])), 2),
                         "clean_recall_iou25_pct": round(100 * float(np.mean(c["hit_pos"])), 1) if pos else None,
                         **{k: v for k, v in (extra or {}).items()}, **({"parity_vs_authors": c["parity_vs_authors"]} if "parity_vs_authors" in c else {})})
            print(json.dumps(encs[-1]), f"({time.time() - t_start:.0f} s)", flush=True)
    meta["encodes"] = encs
    meta["src_video_sha256"] = sha256(FLIGHTS_CFG[rec["flight"]]["video"])
    (d / f"encode_meta_{'_'.join(str(k) for k in kbps_list)}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
