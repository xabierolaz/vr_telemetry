# -*- coding: utf-8 -*-
"""S132 (agent V4) - Per clip: encodes (neutral clips only) and every LOSSLESS detector pass of the matched task (GPU).

Usage (from local_data/evidence_20261028/weights, for YOLOE.set_classes):  PY s132_v4_prepare.py --clip <id> [--clip ...]
  Neutral clips (s130): ref.mp4 = s21.make_ref command (scale 720:1280, fps 30, 600 frames, x264 crf 12, preset fast);
    streams h264/h265 at 250/500/1000 kbps with s21.enc_cmd (the paper's parameters), written to V4/clips/<clip>/.
  Secondary clips (A1, A2, A3, B1): ref.mp4 and the 500 kbps streams of agent V are read in place (V/<clip>/, read only).
Detector passes (s131.Detector.matched = the twin's S1 configuration; .v3 = agent V3's video configuration):
  lossless_<cfg>_<kbps> : every one of the 600 losslessly decoded pictures of each stream (matched + v3), keyed by the
                          BLAKE2b hash of the decoded BGR picture (the Monte Carlo of s133 only detects pictures whose
                          hash is new, i.e. pictures altered by loss).
  ref720                : the crf-12 720p reference at the 200 sampled instants (matched + v3).
  raw720                : the same ffmpeg chain without encoding (rawvideo bgr24: 720p downscaled from the 4K source,
                          uncompressed), 200 sampled instants (matched + v3).
  src4k_samp            : the 4K source frames src_f[0::3] read with OpenCV in decode order and rotated as S1 (matched).
  src4k_ticks           : the 4K source frames of the twin's 5 Hz ticks inside the window (matched), compared with the S1
                          candidates of dense_candidates_5hz.json (determinism check of the matched detector).
Also: ffmpeg-vs-OpenCV frame alignment of 5 sampled frames (PSNR of the downscaled 4K frame vs the raw720 frame at
source offsets -3..+3). Outputs: V4/clips/<clip>/det_*.json, prep_meta.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import cv2  # noqa: E402

import s131_v4_lib as L  # noqa: E402
from s21_encode import AUDecoder, bgr_of, enc_cmd, ffmpeg, load_stream  # noqa: E402  (also puts PyAV on sys.path)
import av  # noqa: E402
from common import FLIGHTS_CFG, HEAVY, sha256  # noqa: E402


def make_ref(c):
    ref = c["out_dir"] / "ref.mp4"
    if not ref.exists():
        ff, _ = ffmpeg()
        subprocess.run([ff, "-y", "-ss", f"{c['t0_video_s']:.1f}", "-t", "20.0", "-i", str(FLIGHTS_CFG[c["flight"]]["video"]),
                        "-vf", "scale=720:1280,fps=30", "-frames:v", str(L.NF), "-c:v", "libx264", "-crf", "12", "-preset", "fast",
                        "-an", str(ref)], capture_output=True, check=True)
    return ref


def encode(c, ref):
    ff, ver = ffmpeg()
    out = []
    for cfg, kbps, _ in L.streams(c):
        p = L.stream_path(c, cfg, kbps)
        if not p.exists():
            subprocess.run(enc_cmd(ff, ref, cfg, kbps, p), capture_output=True, check=True)
        st = load_stream(p)
        out.append({"config": cfg, "kbps": kbps, "file": str(p), "sha256": sha256(p), "bytes": st["raw_len"],
                    "actual_kbps": round(8 * st["raw_len"] / 20 / 1000, 1)})
    return out, ver


def run_batches(det, frames, both=True):
    m = det.matched(frames)
    v = det.v3(frames) if both else [None] * len(frames)
    return m, v


def lossless_stream(c, det, cfg, kbps):
    outp = c["out_dir"] / f"det_lossless_{cfg}_{kbps}.json"
    if outp.exists():
        return json.loads(outp.read_text())
    st = load_stream(L.stream_path(c, cfg, kbps))
    dec = AUDecoder(st)
    hashes, tab, buf = [], {}, []

    def flush():
        if not buf:
            return
        m, v = run_batches(det, [b for _, b in buf])
        for (h, _), mm, vv in zip(buf, m, v):
            tab[h] = {"M": mm, "V3": vv}
        buf.clear()
    for k in range(L.NF):
        fr = dec.decode(k)
        assert fr is not None
        b = bgr_of(fr); h = L.fhash(b); hashes.append(h)
        if h not in tab and all(h != x for x, _ in buf):
            buf.append((h, b))
        if len(buf) >= 32:
            flush()
    flush()
    r = {"hash": hashes, "det": tab}
    outp.write_text(json.dumps(r))
    return r


def ref720(c, det, ref):
    outp = c["out_dir"] / "det_ref720.json"
    if outp.exists():
        return
    frames = []
    with av.open(str(ref)) as cont:
        for k, fr in enumerate(cont.decode(video=0)):
            if k % 3 == 0:
                frames.append(fr.to_ndarray(format="bgr24"))
            if k >= L.NF - 1:
                break
    assert len(frames) == 200
    m, v = run_batches(det, frames)
    outp.write_text(json.dumps({"M": m, "V3": v}))


def raw720(c, det):
    outp = c["out_dir"] / "det_raw720.json"
    if outp.exists():
        return json.loads(outp.read_text()).get("_align_frames")
    ff, _ = ffmpeg()
    pr = subprocess.Popen([ff, "-v", "error", "-ss", f"{c['t0_video_s']:.1f}", "-t", "20.0", "-i", str(FLIGHTS_CFG[c["flight"]]["video"]),
                           "-vf", "scale=720:1280,fps=30", "-frames:v", str(L.NF), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                          stdout=subprocess.PIPE)
    sz = 1280 * 720 * 3
    frames, keep = [], {}
    for k in range(L.NF):
        buf = pr.stdout.read(sz)
        if len(buf) < sz:
            break
        if k % 3 == 0:
            a = np.frombuffer(buf, np.uint8).reshape(1280, 720, 3)
            frames.append(a)
            if k in (0, 150, 300, 450, 597):
                keep[k] = a.copy()
        if k == 597:
            keep[597] = np.frombuffer(buf, np.uint8).reshape(1280, 720, 3).copy()
    pr.stdout.close(); pr.wait()
    assert len(frames) == 200, len(frames)
    m, v = run_batches(det, frames)
    outp.write_text(json.dumps({"M": m, "V3": v}))
    return keep


def src4k(c, det, align_frames):
    outp = c["out_dir"] / "det_src4k.json"
    if outp.exists():
        return json.loads(outp.read_text())["check"]
    fid = c["flight"]; sf = L.src_f(c)
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[fid]
    ticks = sorted(int(f) for f in dense if sf[0] <= int(f) <= sf[-1])
    samp = [int(x) for x in sf[L.SAMP]]
    want = sorted(set(samp) | set(ticks))
    al = {int(sf[k]): k for k in (align_frames or {})}
    cap = cv2.VideoCapture(str(FLIGHTS_CFG[fid]["video"]))
    cur, res, buf, psnr = 0, {}, [], {}
    lo = min(want[0], min(al) - 3 if al else want[0])
    while cur < lo:
        cap.grab(); cur += 1

    def flush():
        if buf:
            for (f, _), cd in zip(buf, det.matched([b for _, b in buf])):
                res[f] = cd
            buf.clear()
    hi = max(want[-1], max(al) + 3 if al else want[-1])
    while cur <= hi:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[0] < fr.shape[1]:
            fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)          # s1:113-114
        for f0, k in al.items():
            if abs(cur - f0) <= 3:
                psnr.setdefault(str(k), []).append([cur - f0, round(float(cv2.PSNR(cv2.resize(fr, (720, 1280), interpolation=cv2.INTER_AREA), align_frames[k])), 2)])
        if cur in want:
            buf.append((cur, fr))
            if len(buf) >= 16:
                flush()
        cur += 1
    flush(); cap.release()
    # determinism check against S1
    mism, dmax, n = 0, 0.0, 0
    for f in ticks:
        a = dense[str(f)]["candidates"]; b = res.get(f)
        n += 1
        if b is None or [x[0][:5] for x in a] != [x[0][:5] for x in b]:
            mism += 1; continue
        for x, y in zip(a, b):
            dmax = max(dmax, max(abs(float(u) - float(v)) for u, v in zip(x[1:6], y[1:6])))
    chk = {"n_ticks": n, "detector_set_mismatch": mism, "max_abs_diff_conf_or_px": round(dmax, 4),
           "align_psnr_by_offset": psnr, "src_f_first_last": [int(sf[0]), int(sf[-1])]}
    outp.write_text(json.dumps({"samp": [res[f] for f in samp], "samp_frames": samp, "ticks": {str(f): res[f] for f in ticks}, "check": chk}))
    return chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", nargs="+", required=True)
    a = ap.parse_args()
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    for cid in a.clip:
        t0 = time.time()
        c = L.clip(cid)
        c["out_dir"].mkdir(parents=True, exist_ok=True)
        meta = {"clip": cid, "kind": c["kind"]}
        if c["kind"] == "neutral":
            ref = make_ref(c)
            meta["encodes"], meta["ffmpeg"] = encode(c, ref)
        else:
            ref = c["src_dir"] / "ref.mp4"
            assert np.allclose(L.t_frame(c), L.t_frame(c))
            from s20_select_clips import clip_phys_times
            _, sf20 = clip_phys_times(c["flight"], c["t0_video_s"])
            meta["src_f_equals_s20"] = bool(np.array_equal(sf20, L.src_f(c)))
        meta["ref_sha256"] = sha256(ref)
        det = L.Detector(c["flight"])
        for cfg, kbps, _ in L.streams(c):
            r = lossless_stream(c, det, cfg, kbps)
            meta[f"lossless_{cfg}_{kbps}_distinct_pictures"] = len(r["det"])
            if c["kind"] == "secondary" and kbps == 500:      # V3 configuration vs s21's clean boxes (determinism)
                cl = json.loads((c["src_dir"] / f"clean_{cfg}_500.json").read_text())["boxes"]
                mine = [r["det"][h]["V3"] for h in r["hash"]]
                nb = sum(len(x) != len(y) for x, y in zip(cl, mine))
                dm = max((abs(u - v) for x, y in zip(cl, mine) if len(x) == len(y) for bx, by in zip(x, y) for u, v in zip(bx, by)), default=0.0)
                meta[f"v3_vs_s21_clean_{cfg}"] = {"frames_box_count_differs": nb, "max_abs_px_diff": round(float(dm), 3)}
        ref720(c, det, ref)
        al = raw720(c, det)
        meta["src4k_check"] = src4k(c, det, al)
        meta["runtime_s"] = round(time.time() - t0, 1)
        (c["out_dir"] / "prep_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(cid, json.dumps({k: v for k, v in meta.items() if k != "encodes"}), flush=True)


if __name__ == "__main__":
    main()
