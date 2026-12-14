# -*- coding: utf-8 -*-
"""S42 (agent G) - Ground-truth-free video<->telemetry offset Delta t_sync per flight (F-10, F-32).

The authors hard-code df_sync = 0 / 30 / 0 / 90 frames (run_multiflight_evaluation.py:456,484)
tuned on the same flights that are evaluated. Here the offset is estimated WITHOUT any support
coordinate: the global inter-frame image motion of the video (phase correlation on a 1/16
downscaled grey frame, every frame) is regressed on the logged body angular rates
(d roll/dt, d pitch/dt, d yaw/dt from the trajectory CSV) at lag tau, and tau is chosen to
maximise R^2 over tau in [-3, +3] s (1-frame resolution). Convention: the pose row used for
video frame f is f + dt_frames (same as the authors' t_idx = fidx + df_sync).

Usage: PY s42_sync_xcorr.py [FLIGHT ...] [--cv2]   (default decoder: ffmpeg -hwaccel cuda, 1/16 grey;
       --cv2 = OpenCV software decode, used once on M_20_1RR as a cross-check of the decoder)
Output: local_data/evidence_20261028/G/sync/flow_<fid>.npz, G/sync/sync_<fid>.json,
        tables/t_geo_sync.csv (written when all four are present).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s40_geo_core import DF_SYNC_AUTHORS, FLIGHT_ORDER, FLIGHTS_CFG, G, TABLES, traj_arrays  # noqa: E402

OUT = G / "sync"
MAXLAG_S = 3.0
SCALE = 16


def _frames_ffmpeg(path):
    """Decode with ffmpeg (NVDEC if available), area-downscale to 1/16 grey, no autorotate;
    then rotate to the upright portrait that OpenCV's auto-orientation (rotation metadata 270) gives the
    detectors: np.rot90(k=1). Verified: corr(cv2 frame 0, ffmpeg frame 0) = 0.80 for k=1, -0.06 for k=-1."""
    import subprocess
    w, h = 3840 // SCALE, 2160 // SCALE
    cmd = ["ffmpeg", "-v", "fatal", "-noautorotate", "-hwaccel", "cuda", "-i", str(path),
           "-fps_mode", "passthrough", "-vf", f"scale={w}:{h}:flags=area,format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h
    while True:
        buf = pr.stdout.read(n)
        if len(buf) < n:
            break
        yield np.rot90(np.frombuffer(buf, np.uint8).reshape(h, w), k=1).astype(np.float32)
    pr.wait()


def _frames_cv2(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(fr, (fr.shape[1] // SCALE, fr.shape[0] // SCALE), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        yield g.astype(np.float32)  # OpenCV already applies the rotation metadata (CAP_PROP_ORIENTATION_AUTO=1)
    cap.release()


def flow_series(fid, decoder="ffmpeg"):
    tag = "" if decoder == "ffmpeg" else "cv2_"
    p = OUT / f"flow_{tag}{fid}.npz"
    if p.exists():
        z = np.load(p)
        return z["dx"], z["dy"], z["resp"]
    gen = _frames_ffmpeg if decoder == "ffmpeg" else _frames_cv2
    prev, win = None, None
    dx, dy, resp = [], [], []
    t0 = time.time()
    for g in gen(FLIGHTS_CFG[fid]["video"]):
        g = np.ascontiguousarray(g)
        if win is None:
            win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
        if prev is None:
            dx.append(np.nan); dy.append(np.nan); resp.append(0.0)
        else:
            (sx, sy), r = cv2.phaseCorrelate(prev, g, win)
            dx.append(sx); dy.append(sy); resp.append(r)
        prev = g
    dx, dy, resp = np.array(dx), np.array(dy), np.array(resp)
    n_meta = int(traj_arrays(fid)["meta"]["frames"])
    assert len(dx) == n_meta, f"{fid}: decoded {len(dx)} frames, meta says {n_meta}"  # every frame, no CFR resampling
    np.savez_compressed(p, dx=dx, dy=dy, resp=resp)
    print(f"[{fid}] {decoder}: decoded {len(dx)} frames in {time.time() - t0:.0f} s")
    return dx, dy, resp


def body_rates(fid):
    a = traj_arrays(fid)
    t = a["t_rel_s"]
    out = []
    for k in ("roll", "pitch", "yaw"):
        ang = np.degrees(np.unwrap(np.radians(a[k])))
        out.append(np.gradient(ang, t))
    return np.stack(out, 1)  # deg/s, one row per trajectory row (= per video frame)


def best_lag(fid, decoder="ffmpeg"):
    dx, dy, resp = flow_series(fid, decoder)
    tag = "" if decoder == "ffmpeg" else "cv2_"
    a = traj_arrays(fid)
    fps = a["fps"]
    W = body_rates(fid)
    n = min(len(dx), len(W))
    y = np.stack([dx[:n], dy[:n]], 1) * fps  # px/s at 1/16 scale
    ok_y = np.isfinite(y).all(1) & (resp[:n] > 0.05)
    # robust: clip flow outliers (scene cuts / motion blur)
    for j in range(2):
        q = np.nanpercentile(np.abs(y[ok_y, j]), 99.5)
        ok_y &= np.abs(y[:, j]) <= q
    maxlag = int(round(MAXLAG_S * fps))
    lags = np.arange(-maxlag, maxlag + 1)
    r2 = []
    for L in lags:
        # pose row used for video frame f is f + L  ->  X[f] = W[f + L]
        idx = np.arange(n) + L
        m = ok_y & (idx >= 0) & (idx < len(W))
        X = np.column_stack([W[idx[m]], np.ones(m.sum())])
        Y = y[m]
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        res = Y - X @ beta
        r2.append(1 - (res ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
    r2 = np.array(r2)
    i = int(np.argmax(r2))
    # moving-block bootstrap over 10 s segments of the flight (seed fixed): CI of the arg-max lag
    rng = np.random.default_rng(42)
    seg = int(round(10.0 * fps)); nseg = n // seg
    Xs = {L: None for L in lags}
    stats_by_lag = []
    for L in lags:
        idx = np.arange(n) + L
        m = ok_y & (idx >= 0) & (idx < len(W))
        stats_by_lag.append((m, idx))
    boot = []
    for _ in range(200):
        pick = rng.integers(0, nseg, nseg)
        sel = np.zeros(n, bool)
        w = np.zeros(n)
        for s_ in pick:
            w[s_ * seg:(s_ + 1) * seg] += 1.0
        best, bl = -np.inf, 0
        for L, (m, idx) in zip(lags[::2], stats_by_lag[::2]):  # 2-frame grid for speed
            mm = m & (w > 0)
            sw = np.sqrt(w[mm])[:, None]
            X = np.column_stack([W[idx[mm]], np.ones(mm.sum())]) * sw
            Y = y[mm] * sw
            beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
            res = Y - X @ beta
            yc = Y - (sw * (Y / sw).mean(0))
            v = 1 - (res ** 2).sum() / max((yc ** 2).sum(), 1e-9)
            if v > best:
                best, bl = v, L
        boot.append(bl)
    ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    # peak sharpness: R^2 drop at +/- 0.25 s
    k = int(round(0.25 * fps))
    side = np.nanmax([r2[max(0, i - k)], r2[min(len(r2) - 1, i + k)]])
    res = {"flight_id": fid, "fps": fps, "n_frames_used": int(ok_y.sum()), "dt_frames_gtfree": int(lags[i]),
           "dt_s_gtfree": float(lags[i] / fps),
           "dt_frames_boot95": ci, "dt_s_boot95": (ci[0] / fps, ci[1] / fps), "n_boot": 200, "r2_peak": float(r2[i]), "r2_at_pm0.25s": float(side),
           "r2_at_lag0": float(r2[lags == 0][0]),
           "decoder": decoder, "dt_frames_authors": DF_SYNC_AUTHORS[fid], "dt_s_authors": DF_SYNC_AUTHORS[fid] / fps,
           "r2_at_authors": float(r2[lags == DF_SYNC_AUTHORS[fid]][0])}
    np.savez_compressed(OUT / f"lagcurve_{tag}{fid}.npz", lags=lags, r2=r2)
    (OUT / f"sync_{tag}{fid}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res))
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dec = "cv2" if "--cv2" in sys.argv else "ffmpeg"
    fids = [a for a in sys.argv[1:] if not a.startswith("--")] or FLIGHT_ORDER
    for fid in fids:
        best_lag(fid, dec)
    if all((OUT / f"sync_{f}.json").exists() for f in FLIGHT_ORDER):
        import csv
        rows = [json.loads((OUT / f"sync_{f}.json").read_text()) for f in FLIGHT_ORDER]
        with (TABLES / "t_geo_sync.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
