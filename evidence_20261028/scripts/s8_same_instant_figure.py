# -*- coding: utf-8 -*-
"""S8 - Figure 'same instant under burst loss': real degraded video frame vs twin state at that instant.

1. Re-creates the paper's video input from the ORIGINAL flight video with the paper's parameters
   (run_matched_degradation_benchmark.py:375-379 and :436-447: 20 s clip from t=15 s, 720x1280 @30 fps,
   libx264 500 kbps, maxrate 500k, bufsize 1000k, GOP 30, no B-frames, veryfast, zerolatency,
   4 slices, Annex-B) with the system ffmpeg and compares it with the authors' bitstream.
2. Draws ONE physical-time Gilbert-Elliott realisation (p=0.15, T_B=1.0286 s) with the seed that S3 uses
   for (H.264, 500 kbps, T, p=0.15, T_B=1.0286 s, mc=0). The same realisation drops (a) the RTP packets of
   the video by send time and (b) the 20 Hz pose packets and obstacle datagrams of M_20_1RR (authors' wire
   logs) by their timestamps.
3. Instants are chosen by a fixed rule, not by eye: the first Bad interval inside the clip that starts
   >= 1 s after the clip start and lasts >= 0.5 s; instants = start - 0.4 s ('before'), midpoint ('during'),
   end + 0.6 s ('after'). If mc=0 has no such burst, mc=1,2,... are tried (the used mc is printed and logged).
4. Video: decoded with libavcodec (cv2) after slice dropping; YOLOE-26s-seg run on the clean and degraded
   frame. Twin: the S5 ground service (Eq. 3 on the last received pose, Eq. 4 states, Eq. 5 belief) replayed
   up to each instant; nothing is set by hand. The map is a top-down schematic computed from the log
   (not a 3D render).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import EVID, FLIGHTS, FLIGHTS_CFG, HEAVY, REPRO, GeoProjector, TimeGE, load_gt, load_traj, sha256  # noqa: E402
import s5_ground_frustum_service as S5  # noqa: E402
from s3_video_matched import parse_annexb, decode, decode_aus, N_SL, MTU, CLIP_T0, FPS, NF  # noqa: E402

ENC = REPRO / "degradation_benchmark" / "encoded_videos"
P_LOSS, T_B = 0.15, 1.0286
COL = {"LIVE": "#009E73", "OOF": "#0072B2", "IFU": "#E69F00"}
NAMES = {"LIVE": "LIVE_CONFIRMED", "OOF": "OUT_OF_FOV_RETAINED", "IFU": "IN_FRUSTUM_UNCONFIRMED"}


def s3_seed(mc):
    kbps, is265, p, burst = 500, False, P_LOSS, T_B
    return 900000 + (kbps * 10 + (5 if is265 else 4)) * 1000 + int(p * 100) * 10 + mc + 100000 + int(round(burst * 1000)) * 7


def encode():
    ff = shutil.which("ffmpeg")
    ver = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    src = FLIGHTS_CFG["M_20_1RR"]["video"]
    ref = HEAVY / "reenc_ref_720p30_20s.mp4"; h264 = HEAVY / "reenc_h264_500kbps_4slice.h264"
    if not ref.exists():
        subprocess.run([ff, "-y", "-ss", "15.0", "-t", "20.0", "-i", str(src), "-vf", "scale=720:1280,fps=30", "-c:v", "libx264",
                        "-crf", "12", "-preset", "fast", "-an", str(ref)], capture_output=True, check=True)
    if not h264.exists():
        subprocess.run([ff, "-y", "-i", str(ref), "-c:v", "libx264", "-b:v", "500k", "-maxrate", "500k", "-bufsize", "1000k",
                        "-g", "30", "-bf", "0", "-preset", "veryfast", "-tune", "zerolatency",
                        "-x264-params", "threads=4:slices=4:keyint=30:min-keyint=30:bframes=0", "-an", "-f", "h264", str(h264)],
                       capture_output=True, check=True)
    a = decode(ENC / "ref_720p30_20s.mp4")[:NF]; b = decode(ref)[:NF]
    ref_psnr = float(np.mean([cv2.PSNR(x, y) for x, y in zip(a[::30], b[::30])]))
    info = {"ffmpeg": ver, "reencoded_ref_sha256": sha256(ref), "authors_ref_sha256": sha256(ENC / "ref_720p30_20s.mp4"),
            "ref_psnr_reenc_vs_authors_db": round(ref_psnr, 2),
            "reencoded_h264_bytes": h264.stat().st_size, "authors_h264_bytes": (ENC / "h264_500kbps_4slice.h264").stat().st_size,
            "reencoded_h264_sha256": sha256(h264), "authors_h264_sha256": sha256(ENC / "h264_500kbps_4slice.h264"),
            "reencoded_kbps": round(8 * h264.stat().st_size / 20 / 1000, 1)}
    return h264, info


def packet_times(vcl):
    nfr = min(NF, len(vcl) // N_SL)
    sl_pk = [max(1, int(math.ceil(s["size"] / MTU))) for s in vcl[: nfr * N_SL]]
    pk_t, pk_slice = [], []
    for fi in range(nfr):
        n_f = sum(sl_pk[fi * N_SL:(fi + 1) * N_SL]); j = 0
        for s in range(N_SL):
            for _ in range(sl_pk[fi * N_SL + s]):
                pk_t.append(CLIP_T0 + (fi + j / n_f) / FPS); pk_slice.append(fi * N_SL + s); j += 1
    return nfr, np.asarray(pk_t), np.asarray(pk_slice)


def pick_instants():
    for mc in range(20):
        ch = TimeGE(0.0, 75.0, P_LOSS, T_B, np.random.default_rng(s3_seed(mc)))
        for (a, b) in ch.bursts():
            if a >= CLIP_T0 + 1.0 and (b - a) >= 0.5 and b + 0.6 < CLIP_T0 + 20.0:
                return mc, ch, (a, b), [a - 0.4, 0.5 * (a + b), b + 0.6]
    raise RuntimeError("no qualifying burst")


def twin_at(ch, t_query):
    poses = S5.split_pose_log()["M_20_1RR"]
    obs = [json.loads(l) for l in S5.OBS_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    obs = [o for o in obs if o["flight_id"] == "M_20_1RR"]
    t_pose = np.array([p["t_unix"] - S5.T_BASE for p in poses]); t_obs = np.array([o["t_rel_s"] for o in obs])
    lp, lo = ch.lost(t_pose), ch.lost(t_obs)
    events = sorted([(t, 0, i) for i, t in enumerate(t_pose) if not lp[i]] + [(t, 1, i) for i, t in enumerate(t_obs) if not lo[i]])
    out = []
    for tq in t_query:
        svc = S5.GroundService("M_20_1RR")
        for t, k, i in events:
            if t > tq:
                break
            (svc.on_pose(poses[i]) if k == 0 else svc.on_obstacles(obs[i]))
        rows = svc.render(tq, 0.2)
        out.append((svc.pose, rows, {e: dict(v) for e, v in svc.ent.items()}))
    stats = {"pose_pkts_in_clip": int(((t_pose >= 15) & (t_pose < 35)).sum()), "pose_lost_in_clip": int((lp & (t_pose >= 15) & (t_pose < 35)).sum()),
             "obs_pkts_in_clip": int(((t_obs >= 15) & (t_obs < 35)).sum()), "obs_lost_in_clip": int((lo & (t_obs >= 15) & (t_obs < 35)).sum())}
    return out, stats, (t_pose, lp, t_obs, lo)


def footprint(pose, cal, h, half=230, step=3.0):
    """Ground-plane region (at height h) inside the frustum, computed with GeoProjector on a grid."""
    xs = np.arange(-half, half + step, step)
    E, N = np.meshgrid(xs, xs); vis = np.zeros(E.shape, bool)
    lat0, lon0 = pose["lat"], pose["lon"]
    for i in range(E.shape[0]):
        for j in range(E.shape[1]):
            lat = lat0 + math.degrees(N[i, j] / 6371000.0); lon = lon0 + math.degrees(E[i, j] / (6371000.0 * math.cos(math.radians(lat0))))
            vis[i, j] = GeoProjector.frustum_visibility_3d(pose["lat"], pose["lon"], pose["alt_msl"] - cal["terrain_msl"], pose["yaw"], pose["pitch"],
                                                           pose["roll"], lat, lon, h, mount_yaw_deg=cal["mount_yaw_deg"],
                                                           mount_pitch_deg=cal["mount_pitch_deg"], mount_roll_deg=0.0, **S5.CAL["frustum"])[0]
    return E, N, vis


def enu(lat, lon, lat0, lon0):
    return (math.radians(lon - lon0) * 6371000.0 * math.cos(math.radians(lat0)), math.radians(lat - lat0) * 6371000.0)


def main():
    from ultralytics import YOLO
    h264, enc_info = encode()
    raw = h264.read_bytes(); nals = parse_annexb(raw, False)
    hdr = b"".join(n["bytes"] for n in nals if not n["vcl"]); vcl = [n for n in nals if n["vcl"]]
    nfr, pk_t, pk_slice = packet_times(vcl)
    mc, ch, burst, tq = pick_instants()
    lost = ch.lost(pk_t)
    sl_lost = np.zeros(nfr * N_SL, bool); np.logical_or.at(sl_lost, pk_slice, lost)
    all_lost = sl_lost.reshape(nfr, N_SL).all(1)
    deg_path = HEAVY / "same_instant_degraded.h264"
    deg_path.write_bytes(hdr + b"".join(vcl[i]["bytes"] for i in range(nfr * N_SL) if not sl_lost[i]))
    clean = decode_aus(hdr, vcl, nfr, np.zeros(nfr * N_SL, bool), False)
    dec = decode_aus(hdr, vcl, nfr, sl_lost, False)       # exact per-access-unit decoding (see S3)
    no_out = np.array([d is None for d in dec])
    mapped = []; last = clean[0] * 0
    for d in dec:
        if d is not None:
            last = d
        mapped.append(last)
    all_lost = no_out  # 'frozen' = decoder returned no new picture for this frame
    yoloe = YOLO(str(FLIGHTS / "yoloe-26s-seg.pt"), task="segment")
    yoloe.set_classes(["power transmission tower", "electric pylon", "utility pole", "antenna tower"])
    twins, tstats, (t_pose, lp, t_obs, lo) = twin_at(ch, tq)
    traj = load_traj("M_20_1RR"); gts = [g for g in load_gt() if g["corridor"] == "A"]
    cal = S5.CAL["flights"]["M_20_1RR"]

    fig = plt.figure(figsize=(7.2, 10.2))
    gs = fig.add_gridspec(4, 3, height_ratios=[0.55, 2.6, 2.6, 2.6], hspace=0.38, wspace=0.08)
    ax0 = fig.add_subplot(gs[0, :])
    for (a, b) in ch.bursts():
        if b > 15 and a < 35:
            ax0.axvspan(max(a, 15), min(b, 35), color="#D55E00", alpha=0.25, lw=0)
    ax0.plot(pk_t, np.where(lost, 2, np.nan), "|", color="#D55E00", ms=4)
    ax0.plot(pk_t, np.where(~lost, 2, np.nan), "|", color="#999999", ms=4)
    ax0.plot(t_pose, np.where(lp, 1, np.nan), "|", color="#D55E00", ms=4); ax0.plot(t_pose, np.where(~lp, 1, np.nan), "|", color="#999999", ms=4)
    ax0.plot(t_obs, np.where(lo, 0, np.nan), "|", color="#D55E00", ms=6); ax0.plot(t_obs, np.where(~lo, 0, np.nan), "|", color="#999999", ms=6)
    for k, t in enumerate(tq):
        ax0.axvline(t, color="k", lw=0.8); ax0.text(t, 2.75, "abc"[k], ha="center", fontsize=7)
    ax0.set_xlim(15, 35); ax0.set_ylim(-0.6, 3.1); ax0.set_yticks([0, 1, 2]); ax0.set_yticklabels(["obstacle dgrams", "pose 20 Hz", "video RTP"], fontsize=6)
    ax0.set_xlabel("Flight time t_rel (s); shaded = channel in Bad state (lost packets in orange)", fontsize=6.5, labelpad=1)
    ax0.tick_params(labelsize=6)
    info_frames = []
    for k, t in enumerate(tq):
        fi = int(round((t - CLIP_T0) * FPS)); fi = min(nfr - 1, max(0, fi))
        for row, (img, lab) in enumerate(((clean[fi], "lossless decode"), (mapped[fi], "decoded after GE loss"))):
            ax = fig.add_subplot(gs[1 + row, k])
            r = yoloe.predict(img, verbose=False, conf=0.06, imgsz=640)[0]
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
            nb = 0
            if r.boxes is not None and len(r.boxes):
                b = max(r.boxes, key=lambda x: float(x.conf)); x1, y1, x2, y2 = b.xyxy[0].tolist(); nb = 1
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#F0E442", lw=1.2))
                ax.text(x1, y1 - 8, f"YOLOE {float(b.conf):.2f}", color="#F0E442", fontsize=5.5)
            psnr = cv2.PSNR(img, clean[fi])
            sub = f"({'abc'[k]}) t={t:.2f} s, {lab}" + ("" if row == 0 else f"\nPSNR vs lossless {min(psnr, 99):.1f} dB" + (" (no new picture: frozen)" if all_lost[fi] else ""))
            ax.set_title(sub, fontsize=6)
            info_frames.append({"instant": "abc"[k], "t": round(t, 3), "frame": fi, "row": lab, "psnr_vs_lossless": round(min(psnr, 99), 2),
                                "frame_all_slices_lost": bool(all_lost[fi]), "yoloe_box": nb})
        ax = fig.add_subplot(gs[3, k])
        pose, rows, ents = twins[k]
        lat0, lon0 = pose["lat"], pose["lon"]
        E, N, vis = footprint(pose, cal, 5.25)
        ax.contourf(E, N, vis.astype(float), levels=[0.5, 1.5], colors=["#CCCCCC"], alpha=0.6)
        tr = np.array([enu(r_["lat"], r_["lon"], lat0, lon0) for r_ in traj[::10]])
        ax.plot(tr[:, 0], tr[:, 1], color="#BBBBBB", lw=0.6, ls=":")
        for g in gts:
            x, y = enu(g["lat"], g["lon"], lat0, lon0)
            ax.plot(x, y, "+", color="black", ms=4, mew=0.6); ax.text(x + 4, y + 4, g["id"], fontsize=5, color="#444444", clip_on=True)
        ax.plot(0, 0, marker=(3, 0, -pose["yaw"]), color="black", ms=7)
        t_pose_age = tq[k] - (pose["t_unix"] - S5.T_BASE)
        for r_ in rows:
            e = ents[r_["entity"]]; x, y = enu(e["lat"], e["lon"], lat0, lon0)
            c = COL[r_["state_ground"]]
            ax.add_patch(plt.Circle((x, y), e["r95"], fc=c, ec=c, alpha=0.25)); ax.plot(x, y, "o", color=c, ms=5, mec="black", mew=0.4)
            ax.text(x + 6, y - 14, f"{r_['entity'].replace('vision:', '')}\n{NAMES[r_['state_ground']]}\nage {r_['age']:.1f} s, b={r_['belief_eq5']:.2f}\nplugin: {NAMES[r_['state_plugin']]}",
                    fontsize=4.6, color="black")
        ax.set_xlim(-230, 230); ax.set_ylim(-230, 230); ax.set_aspect("equal"); ax.tick_params(labelsize=5)
        ax.set_title(f"({'abc'[k]}) twin at t={tq[k]:.2f} s (ground service)\nlast pose received {t_pose_age:.2f} s ago", fontsize=6)
        if k == 0:
            ax.set_ylabel("North (m), centred on last received pose", fontsize=5.5)
        ax.set_xlabel("East (m)", fontsize=5.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, mec="black", mew=0.4) for c in COL.values()] + \
              [plt.Rectangle((0, 0), 1, 1, fc="#CCCCCC"), plt.Line2D([], [], marker="+", ls="", color="black")]
    fig.legend(handles, list(NAMES.values()) + ["ground-computed frustum (h=5.25 m)", "GT support (not used by the twin)"],
               loc="lower center", ncol=3, fontsize=5.5, frameon=False, bbox_to_anchor=(0.5, 0.06))
    out = EVID / "figures" / "fig_same_instant_burst_loss"
    fig.savefig(str(out) + ".pdf", bbox_inches="tight"); fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight"); plt.close(fig)
    log = {"mc_used": mc, "seed": s3_seed(mc), "p_loss": P_LOSS, "T_B_s": T_B, "burst_used": [round(burst[0], 3), round(burst[1], 3)],
           "instants": [round(x, 3) for x in tq], "video_pkt_loss_in_clip": round(float(lost.mean()), 3),
           "frames_all_slices_lost_pct": round(100 * float(all_lost.mean()), 2), "encode": enc_info, "twin_packets": tstats,
           "frames": info_frames,
           "twin_states": [[{k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in r_.items()} for r_ in tw[1]] for tw in twins]}
    (EVID / "tables" / "fig_same_instant_log.json").write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in log.items() if k != "twin_states"}, indent=1, default=str))
    print(json.dumps(log["twin_states"], indent=1))


if __name__ == "__main__":
    main()
