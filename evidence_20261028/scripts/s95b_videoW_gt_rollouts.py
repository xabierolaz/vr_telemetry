# -*- coding: utf-8 -*-
"""S95b - agent V3 (round-2 verdict, F-01 extended): video rollouts that record, at every sampled instant, which
SURVEYED supports the displayed picture shows, so that video and twin can be scored on a COMMON ground-truth task.

Common task (scored in s95c): a pair (sampled instant i, surveyed support j) with j inside the TRUE frustum at i.
  * True frustum at i: Eq. (3) (s30.cam_geometry + vis_from_geom, 4 deg margin, support at mid-height) with agent G's
    synced pose (trajectory row f_i + dt_G, f_i = source video frame shown by the reference at i) and G's
    flight-held-out mount (s73.g_calibration) - the geometry of s73 / s45.
  * Video hit: the picture displayed at i (s22 display model, same channel realisation) is <= 1 s old AND contains a
    YOLOE-26s-seg box (conf 0.06, imgsz 640, all boxes; the s21/s22 detector) associated with support j by
    s40.associate_reprojection (tau = 3 deg; sensitivity tau = 8 deg), using the pose and mount of the DISPLAYED
    picture's own source frame (row f_k + dt_G) and the 720x1280 image geometry (same vertical FoV, H = 1280).
    No horizon/range gate and no geolocation: identity comes from reprojection only.

The rollout below is a copy of s22.rollout (s22 is not modified) with two additions: (a) the set of instants at which
the displayed picture is examined is extended from the reference-positive instants to every instant with >= 1 support
in the true frustum; (b) the boxes of the displayed picture (lossless boxes of s21 if the picture is bit-identical to the
lossless decode, otherwise a fresh YOLOE pass) are associated with the supports. The s22 metrics are recomputed and
checked against the s22 rows of the same (clip, config, kbps, p, T_B, mc) in s95c (validation of the copy).

Usage (from local_data/evidence_20261028/weights):
  PY s95b_videoW_gt_rollouts.py --launch [--workers 6]          # 4 clips x 4 configs, 500 kbps, lossless + Ccal + C1, 50 MC
  PY s95b_videoW_gt_rollouts.py --clip A1 --config h264 [--kbps 500] [--mc 50]
  PY s95b_videoW_gt_rollouts.py --ref                           # ceiling: 720p reference (crf 12), all YOLOE boxes, no loss
Output: local_data/evidence_20261028/V3/gt/<clip>/gt_<config>_<kbps>.jsonl (resumable), plus V3/gt/<clip>/frustum.npz
(V_q: (200, P) true-frustum matrix, pids, src_f, rows).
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

from common import FLIGHTS_CFG, HEAVY, load_gt, load_traj  # noqa: E402
from s20_select_clips import FPS, NF, VDIR, channel, clip_phys_times, load_clips, seed_of  # noqa: E402
from s21_encode import (EXT, FEC_BLOCK, N_SL, SAMP, AUDecoder, bgr_of, detect, hit, load_stream, packetize,  # noqa: E402
                        slice_loss, y_of)
import av  # noqa: E402

GTD = HEAVY / "V3" / "gt"
S = Path(__file__).resolve().parent
TAU_S = 1.0
RING = 8
TAUS = (3.0, 8.0)
CONDS = ((0.0, 0.0), (0.0579, 2.3919), (0.15, 1.0286))
H_IMG, W_IMG = 1280, 720


def clip_geometry(clip_rec):
    """True frustum at the 200 sampled instants and the support projections of every output frame (G's chain)."""
    import s30_twin2_core as C
    import s40_geo_core as G40
    from s73_twinG_feed import g_calibration
    fid = clip_rec["flight"]; fcfg = FLIGHTS_CFG[fid]; corr = fcfg["corridor"]
    mount, dt, _ = g_calibration()
    traj = load_traj(fid); n = len(traj)
    g = [x for x in load_gt() if x["corridor"] == corr]
    gp = G40.GT_BY_CORR[corr]
    assert [x["id"] for x in g] == [x["id"] for x in gp]
    _, src_f = clip_phys_times(fid, clip_rec["t0_video_s"])
    rows = np.clip(src_f + dt[fid], 0, n - 1)
    fcfg_G = dict(fcfg, mount=(mount[fid][0], mount[fid][1], 0.0), df_sync=dt[fid])
    V_all = C.vis_from_geom(C.cam_geometry(traj, rows, g, fcfg_G), 4.0)     # (600, P)
    V_q = V_all[SAMP]
    proj = [G40.project_supports(G40.pose(fid, int(src_f[k]), dt[fid]), mount[fid], gp, H_IMG, W_IMG) for k in range(NF)]
    return {"V_q": V_q, "pids": [x["id"] for x in g], "src_f": src_f, "rows": rows, "proj": proj, "dt_G": dt[fid],
            "mount": mount[fid], "assoc": G40.associate_reprojection}


def assoc_ids(boxes, proj, assoc, tau):
    out = set()
    for b in boxes or []:
        a = assoc(b, proj, H_IMG, tau, tau)
        if a["assoc_id"]:
            out.add(a["assoc_id"])
    return sorted(out)


def rollout(ctx, p, tb, mc):
    """Copy of s22.rollout (display model, decoding, metrics) + capture of the displayed picture at every needed instant."""
    st, pk, fec, clean_boxes, ref_box, pos_set, refY, cleanY = (ctx[k] for k in ("st", "pk", "fec", "clean_boxes", "ref_box",
                                                                                "pos_set", "refY", "cleanY"))
    need = ctx["need_set"] | pos_set
    seed = seed_of(ctx["clip"], p, tb, mc)
    ch = channel(ctx["clip"], ctx["flight"], p, tb, mc)
    lost_src = ch.lost(pk["t"])
    lost_par = ch.lost(pk["par_t"]) if fec else None
    sl_lost = slice_loss(pk, lost_src, lost_par)
    sl_lost[:N_SL] = False
    if fec:
        raw = slice_loss(pk, lost_src).reshape(NF, N_SL).any(1)
        raw[0] = False
        avail = np.where(raw, (np.arange(NF) // FEC_BLOCK) * FEC_BLOCK + FEC_BLOCK + 1, np.arange(NF))
        disp = np.maximum.accumulate(avail)
    else:
        disp = np.arange(NF)
    K_of = np.searchsorted(disp, np.arange(NF), side="right") - 1
    dl = AUDecoder(st)
    ring = [None] * RING
    new = np.zeros(NF, bool)
    shown_k = -1; shown = None; shown_ident = False; scanned = -1
    age_new = np.full(NF, np.inf)
    at = {}; pending = {}
    for i in range(NF):
        fr = dl.decode(i, sl_lost)
        if fr is not None:
            new[i] = True
            y = y_of(fr)
            ident = bool(np.array_equal(y, cleanY[i]))
            ring[i % RING] = (fr, y, ident)
        else:
            ring[i % RING] = None
        for k in range(scanned + 1, K_of[i] + 1):
            if new[k]:
                assert k > i - RING
                shown = ring[k % RING]; shown_k = k; shown_ident = shown[2]
        scanned = max(scanned, K_of[i])
        if shown_k >= 0:
            age_new[i] = (i - shown_k) / FPS
        if i % 3 == 0:
            si = i // 3
            if si in need:
                at[si] = (shown_k, shown_ident, age_new[i])
                if shown_k >= 0 and not shown_ident and shown_k not in pending:
                    pending[shown_k] = bgr_of(shown[0])
    del dl, ring, shown
    det = dict(zip(pending.keys(), detect(list(pending.values())))) if pending else {}
    h_fresh = []
    for si in sorted(pos_set):
        k, ident, a = at[si]
        h = False if k < 0 else hit(clean_boxes[k] if ident else det[k], ref_box[si])
        h_fresh.append(h and a <= TAU_S)
    gt = {}
    for si in sorted(ctx["need_set"]):
        k, ident, a = at[si]
        if k < 0:
            gt[str(si)] = [None, -1, [], []]
            continue
        boxes = clean_boxes[k] if ident else det[k]
        gt[str(si)] = [round(float(a), 4), int(k)] + [assoc_ids(boxes, ctx["geo"]["proj"][k], ctx["geo"]["assoc"], tau) for tau in TAUS]
    st_new = age_new > TAU_S
    return {"clip": ctx["clip"], "config": ctx["config"], "kbps": ctx["kbps"], "p": p, "tb": tb, "mc": mc, "seed": seed,
            "frozen_pct": round(100 * float((~new).mean()), 2), "stale_new_pct": round(100 * float(st_new.mean()), 2),
            "recall_fresh_pct": round(100 * float(np.mean(h_fresh)), 2) if h_fresh else None,
            "n_yolo_calls": len(pending), "taus_deg": list(TAUS), "gt": gt}


def run_job(clip, config, kbps, n_mc):
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    rec_c = [c for c in load_clips() if c["clip"] == clip][0]
    d = VDIR / clip
    geo = clip_geometry(rec_c)
    od = GTD / clip; od.mkdir(parents=True, exist_ok=True)
    fz = od / "frustum.npz"
    if not fz.exists():
        np.savez(fz, V_q=geo["V_q"], pids=np.array(geo["pids"]), src_f=geo["src_f"], rows=geo["rows"], dt_G=geo["dt_G"],
                 mount=np.array(geo["mount"]))
    st = load_stream(d / f"{config}_{kbps}.{EXT[config]}")
    t_frame = np.load(d / "t_frame.npy")
    fec = config == "h264fec"
    clean = json.loads((d / f"clean_{config}_{kbps}.json").read_text())
    ref_box = json.loads((d / "ref_boxes.json").read_text())
    ctx = {"clip": clip, "flight": rec_c["flight"], "config": config, "kbps": kbps, "st": st, "fec": fec,
           "pk": packetize(st, t_frame, fec), "clean_boxes": clean["boxes"], "ref_box": ref_box,
           "pos_set": {si for si, b in enumerate(ref_box) if b is not None}, "refY": None,
           "cleanY": np.load(d / f"cleanY_{config}_{kbps}.npy", mmap_mode="r"),
           "need_set": {int(si) for si in np.where(geo["V_q"].any(1))[0]}, "geo": geo}
    out = od / f"gt_{config}_{kbps}.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            done.add((round(r["p"], 4), round(r["tb"], 4), r["mc"]))
    t0 = time.time()
    with out.open("a", encoding="utf-8") as fo:
        for p, tb in CONDS:
            for mc in range(1 if p == 0 else n_mc):
                if (round(p, 4), round(tb, 4), mc) in done:
                    continue
                fo.write(json.dumps(rollout(ctx, p, tb, mc)) + "\n"); fo.flush()
            print(f"{clip} {config} {kbps} p={p} tb={tb}: done ({time.time() - t0:.0f} s)", flush=True)


def ref_row(clip):
    """Ceiling of the video detector at 720p: the 720p reference (crf 12, the s21 ref.mp4) instead of the 500 kbps
    stream, all YOLOE boxes, no loss (age 0). Written as one 'lossless' row of stream 'ref720'."""
    from s21_encode import decode_file
    rec_c = [c for c in load_clips() if c["clip"] == clip][0]
    geo = clip_geometry(rec_c)
    bgr, _ = decode_file(VDIR / clip / "ref.mp4")
    need = sorted(int(si) for si in np.where(geo["V_q"].any(1))[0])
    boxes = detect([bgr[SAMP[si]] for si in need])
    gt = {str(si): [0.0, SAMP[si]] + [assoc_ids(b, geo["proj"][SAMP[si]], geo["assoc"], tau) for tau in TAUS] for si, b in zip(need, boxes)}
    out = GTD / clip / "gt_ref720.jsonl"
    out.write_text(json.dumps({"clip": clip, "config": "ref720", "kbps": None, "p": 0.0, "tb": 0.0, "mc": 0, "frozen_pct": 0.0,
                               "stale_new_pct": 0.0, "recall_fresh_pct": None, "taus_deg": list(TAUS), "gt": gt}) + "\n", encoding="utf-8")
    print(clip, "ref720 row written", flush=True)


def launch(a):
    logs = GTD / "logs"; logs.mkdir(parents=True, exist_ok=True)
    jobs = [(c["clip"], cfg) for c in load_clips() for cfg in ("h264", "h265", "h264ir", "h264fec")]
    running = []; t0 = time.time()
    while jobs or running:
        running = [(j, pr) for j, pr in running if pr.poll() is None]
        while jobs and len(running) < a.workers:
            c, cfg = jobs.pop(0)
            cmd = [sys.executable, str(S / "s95b_videoW_gt_rollouts.py"), "--clip", c, "--config", cfg, "--kbps", str(a.kbps), "--mc", str(a.mc)]
            running.append(((c, cfg), subprocess.Popen(cmd, stdout=open(logs / f"s95b_{c}_{cfg}_{a.kbps}.log", "a"), stderr=subprocess.STDOUT)))
            print(f"[{time.time() - t0:6.0f} s] start {c} {cfg}", flush=True)
        time.sleep(5)
    print(f"all done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--clip"); ap.add_argument("--config"); ap.add_argument("--kbps", type=int, default=500)
    ap.add_argument("--mc", type=int, default=50)
    ap.add_argument("--ref", action="store_true", help="write the 720p-reference ceiling rows (gt_ref720.jsonl) for all clips")
    a = ap.parse_args()
    if a.ref:
        for c in load_clips():
            ref_row(c["clip"])
    elif a.launch:
        assert a.workers <= 6
        launch(a)
    else:
        run_job(a.clip, a.config, a.kbps, a.mc)


if __name__ == "__main__":
    main()
