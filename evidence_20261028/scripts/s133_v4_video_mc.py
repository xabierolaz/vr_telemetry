# -*- coding: utf-8 -*-
"""S133 (agent V4) - Video Monte Carlo of the matched common task: what picture the ground shows at each sampled instant,
under the same channel realisations as the twin (CRN), and the detector outputs for every picture altered by loss.

Usage (from local_data/evidence_20261028/weights):
  PY s133_v4_video_mc.py --launch [--workers 5]                  # every clip x stream x condition of s131.streams
  PY s133_v4_video_mc.py --clip <id> --config h264 --kbps 500    # one job (resumable)
Rollout = copy of the s22/s95b rollout for configurations without FEC (s22, s95b are not modified):
  * packets of each slice paced in the frame interval (s21.packetize), lost iff the channel is Bad at the send time
    (s131.channel: lossless, Ccal, C1, Ctrace_shift with the s20 seeds; Ccell with the s110/s99 realisation of the flight);
  * frame 0 always delivered (pre-roll); surviving slices decoded per access unit by libavcodec (PyAV), single thread;
  * display: the newest decoded picture (standard player, no staleness cue); age a(i) = (i - k_shown)/30 s.
Per rollout it stores, for the 200 sampled instants (output frames 0, 3, ..., 597), the index k of the displayed picture
(-1: none yet) and, for every displayed picture whose luma differs from the lossless decode of frame k (s22's identity
test), the BLAKE2b hash of its BGR picture; pictures identical to the lossless decode reuse the lossless detections of
s132. Pictures with a new hash go through s131.Detector.matched and .v3 once (cache shared by the job's rollouts).
frozen_pct and stale_new_pct (s22 definitions) are recomputed for the validation against s95b/s113 (secondary clips).
Outputs: V4/clips/<clip>/mc_<cfg>_<kbps>.jsonl (one row per (condition, mc)), det_mc_<cfg>_<kbps>.json (detections of
the altered pictures).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import s131_v4_lib as L  # noqa: E402
from s21_encode import N_SL, AUDecoder, bgr_of, load_stream, packetize, slice_loss, y_of  # noqa: E402
import av  # noqa: E402

S = Path(__file__).resolve().parent
FPS = 30.0


def yh(y):
    return hashlib.blake2b(y.tobytes(), digest_size=16).hexdigest()


def rollout(ctx, cond, mc):
    st, pk = ctx["st"], ctx["pk"]
    ch = L.channel(cond, ctx["c"], mc)
    lost = ch.lost(pk["t"])
    sl_lost = slice_loss(pk, lost)
    sl_lost[:N_SL] = False                              # pre-roll (s22)
    dl = AUDecoder(st)
    new = np.zeros(L.NF, bool)
    shown_k, shown = -1, None
    age = np.full(L.NF, np.inf)
    k_at = [-1] * len(L.SAMP)
    kh, pending = {}, {}
    for i in range(L.NF):
        fr = dl.decode(i, sl_lost)
        if fr is not None:
            new[i] = True; shown_k = i; shown = fr
        if shown_k >= 0:
            age[i] = (i - shown_k) / FPS
        if i % 3 == 0:
            k_at[i // 3] = shown_k
            if shown_k >= 0 and shown_k not in kh:
                if yh(y_of(shown)) == ctx["Y0"][shown_k]:
                    kh[shown_k] = None
                else:
                    b = bgr_of(shown); h = L.fhash(b); kh[shown_k] = h
                    if h not in ctx["cache"] and h not in pending:
                        pending[h] = b
    del dl, shown
    if pending:
        hs = list(pending)
        m = ctx["det"].matched([pending[h] for h in hs]); v = ctx["det"].v3([pending[h] for h in hs])
        for h, mm, vv in zip(hs, m, v):
            ctx["cache"][h] = {"M": mm, "V3": vv}
        ctx["n_new"] += len(hs)
    p, tb = L.CONDS[cond]
    return {"clip": ctx["c"]["clip"], "config": ctx["cfg"], "kbps": ctx["kbps"], "cond": cond, "p": p, "tb": tb, "mc": mc,
            "pkt_loss": round(float(lost.mean()), 4), "frozen_pct": round(100 * float((~new).mean()), 2),
            "stale_new_pct": round(100 * float((age > 1.0).mean()), 2), "k": k_at,
            "kh": {str(k): h for k, h in kh.items() if h is not None}, "n_det_new": len(pending)}


def run_job(cid, cfg, kbps, conds):
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    c = L.clip(cid)
    st = load_stream(L.stream_path(c, cfg, kbps))
    tf = L.t_frame(c)
    lossless = json.loads((c["out_dir"] / f"det_lossless_{cfg}_{kbps}.json").read_text())
    dec = AUDecoder(st)
    Y0 = [yh(y_of(dec.decode(k))) for k in range(L.NF)]
    del dec
    cp = c["out_dir"] / f"det_mc_{cfg}_{kbps}.json"
    cache = dict(lossless["det"])
    if cp.exists():
        cache.update(json.loads(cp.read_text()))
    ctx = {"c": c, "cfg": cfg, "kbps": kbps, "st": st, "pk": packetize(st, tf, False), "Y0": Y0, "cache": cache,
           "det": L.Detector(c["flight"]), "n_new": 0}
    out = c["out_dir"] / f"mc_{cfg}_{kbps}.jsonl"
    done = set()
    if out.exists():                # resume: keep only complete rows whose altered pictures are all in the cache
        keep = []
        for l in out.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if all(h in cache for h in r["kh"].values()) and (r["cond"], r["mc"]) not in done:
                done.add((r["cond"], r["mc"])); keep.append(l)
        out.write_text("".join(x + chr(10) for x in keep), encoding="utf-8")
    t0 = time.time()
    with out.open("a", encoding="utf-8") as fo:
        for cond in conds:
            for mc in range(L.n_rep(cond)):
                if (cond, mc) in done:
                    continue
                fo.write(json.dumps(rollout(ctx, cond, mc)) + "\n"); fo.flush()
            mc_only = {h: v for h, v in ctx["cache"].items() if h not in lossless["det"]}
            cp.write_text(json.dumps(mc_only))
            print(f"{cid} {cfg} {kbps} {cond}: done ({time.time() - t0:.0f} s, {ctx['n_new']} new pictures)", flush=True)


def launch(a):
    logs = L.V4 / "logs"; logs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for c in L.clips():
        if a.clips and c["clip"] not in a.clips:
            continue
        if not (c["out_dir"] / "prep_meta.json").exists():     # s132 not finished for this clip
            print("skip (no prep):", c["clip"]); continue
        for cfg, kbps, conds in L.streams(c):
            jobs.append((c["clip"], cfg, kbps, conds))
    jobs.sort(key=lambda j: -len(j[3]))                 # long jobs first
    running = []; t0 = time.time()
    while jobs or running:
        running = [(j, pr) for j, pr in running if pr.poll() is None]
        while jobs and len(running) < a.workers:
            cid, cfg, kbps, conds = jobs.pop(0)
            cmd = [sys.executable, str(S / "s133_v4_video_mc.py"), "--clip", cid, "--config", cfg, "--kbps", str(kbps), "--conds", *conds]
            pr = subprocess.Popen(cmd, stdout=open(logs / f"s133_{cid}_{cfg}_{kbps}.log", "a"), stderr=subprocess.STDOUT)
            running.append(((cid, cfg, kbps), pr))
            print(f"[{time.time() - t0:6.0f} s] start {cid} {cfg} {kbps} ({len(jobs)} queued)", flush=True)
        time.sleep(10)
    print(f"all done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true"); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--clip"); ap.add_argument("--config"); ap.add_argument("--kbps", type=int)
    ap.add_argument("--conds", nargs="+", default=list(L.CONDS))
    a = ap.parse_args()
    if a.launch:
        assert a.workers <= 5
        launch(a)
    else:
        run_job(a.clip, a.config, a.kbps, a.conds)


if __name__ == "__main__":
    main()
