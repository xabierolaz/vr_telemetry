# -*- coding: utf-8 -*-
"""S130 (agent V4) - NEUTRAL, geometry-only selection of the video clips of the matched common task (REVB-03).

PRE-REGISTERED RULE (written in this docstring on 2026-10-29 before any V4 detector, video or twin output was computed;
the cost measurement that fixed N_MAX was run on the existing clip A1 only):
  * Flights: all four (M_20_1RR, M_20_1R, M_20_1, M_1_LiDAR+RGB), both corridors. No detector output of any kind
    (S1 candidates, dense / dense_G feeds, YOLOE positives, tracks) is read by this script.
  * Tiles: consecutive NON-OVERLAPPING 20 s windows of the ORIGINAL flight video, start T0 = 20 m s (m = 0, 1, 2, ...;
    video PTS). A tile is kept iff T0 + 20.2 s <= video duration and every one of its 600 output frames (30 fps; output
    frame k -> source frame with the nearest PTS to T0 + k/30, s20.clip_phys_times) has a trajectory row under both
    clocks used downstream: f + df_sync_authors (channel/video clock) and f + dt_G (G's GT-free sync, pose of the
    geometry), i.e. 0 <= row <= n_rows - 1.
  * Geometry of a tile: the 200 sampled instants (output frames 0, 3, ..., 597); support j (surveyed inventory of the
    flight's corridor, nominal heights) is IN VIEW at instant i iff Eq. (3) holds with margin delta = 0 deg
    (s30.cam_geometry + s30.vis_from_geom(., 0.0): support at mid-height, 18 m <= slant <= 215 m), on G's synced pose
    (row src_f + dt_G) and G's flight-held-out mount (s73.g_calibration). pairs(tile) = number of (instant, support)
    pairs in view.
  * Eligible tile: pairs(tile) >= K_MIN = 20 (at least 2 support-seconds in view).
  * Selection: if the number of eligible tiles is <= N_MAX = 12, all of them. Otherwise a random sample of N_MAX tiles
    without replacement, numpy.random.default_rng(130130): first one tile per flight with >= 1 eligible tile (flights in
    FLIGHT_ORDER, rng.choice among that flight's eligible tiles in T0 order), then the remaining slots by rng.choice
    among the not yet chosen eligible tiles (sorted by flight order and T0), without replacement.
  * Clip ids: N<k>_<flight short name>_<T0>, e.g. N03_m20_1_040. The four clips of agent V (A1, A2, A3, B1; A1 chosen
    by the authors, A2/A3/B1 by maximising the twin detector's positive ticks, s20) are NOT part of the neutral set;
    they are re-run only as a secondary analysis.
N_MAX was fixed from the measured cost (A1: PyAV decode of one 600-frame rollout 3.9-4.4 s; LOFO + YOLOE at imgsz 1280
on 200 frames 2.3 s on the RTX 5090): about 600 rollouts per clip (2 codecs x 500 kbps x {lossless, Ccal, Ctrace_shift,
Ccell, C1} x 50 MC + 250/1000 kbps x {lossless, Ccal} x 50 MC) ~ 30 CPU-min per clip.

Outputs: tables/t_v4_clips.json (rule, timestamp, every tile with its pairs, the selection), and
local_data/evidence_20261028/V4/clips/<clip>/t_frame.npy, src_f.npy (geometry of the chosen clips), V4/pts_<fid>.npy.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHT_ORDER, FLIGHTS_CFG, HEAVY, load_gt, load_traj  # noqa: E402

V4 = HEAVY / "V4"
CLIP_LEN = 20.0
NF = 600
K_MIN = 20
N_MAX = 12
SEED = 130130
SHORT = {"M_20_1RR": "m20_1rr", "M_20_1R": "m20_1r", "M_20_1": "m20_1", "M_1_LiDAR+RGB": "m1"}


def video_pts(fid):
    p = V4 / f"pts_{fid}.npy"
    if p.exists():
        return np.load(p)
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", str(FLIGHTS_CFG[fid]["video"])], capture_output=True, text=True, check=True).stdout
    pts = np.sort(np.array([float(x) for x in out.split() if x.strip() and x.strip() != "N/A"]))
    V4.mkdir(parents=True, exist_ok=True)
    np.save(p, pts)
    return pts


def src_frames(pts, t0):
    """s20.clip_phys_times frame mapping (output frame k -> source frame with the nearest PTS to t0 + k/30)."""
    tau = t0 + np.arange(NF) / 30.0
    f = np.clip(np.searchsorted(pts, tau), 1, len(pts) - 1)
    return np.where(np.abs(pts[f - 1] - tau) <= np.abs(pts[f] - tau), f - 1, f)


def geometry(fid, src_f, margin=0.0, dt_shift=0, h_top=None):
    """True-frustum matrix V (len(src_f), P) on G's synced pose and held-out mount; supports at mid-height."""
    import s30_twin2_core as C
    from s73_twinG_feed import g_calibration
    mount, dt, _ = g_calibration()
    traj = load_traj(fid); n = len(traj)
    corr = FLIGHTS_CFG[fid]["corridor"]
    g = [dict(x) for x in load_gt() if x["corridor"] == corr]
    if h_top is not None:
        for x in g:
            x["h_top_m"] = float(h_top)
    rows = np.clip(np.asarray(src_f) + dt[fid] + int(dt_shift), 0, n - 1)
    fcfg = dict(FLIGHTS_CFG[fid], mount=(mount[fid][0], mount[fid][1], 0.0))
    return C.vis_from_geom(C.cam_geometry(traj, rows, g, fcfg), margin), [x["id"] for x in g]


def main():
    from s73_twinG_feed import g_calibration
    _, dt, _ = g_calibration()
    tiles = []
    for fid in FLIGHT_ORDER:
        pts = video_pts(fid)
        tr = np.array([r["t_rel_s"] for r in load_traj(fid)]); n = len(tr)
        dfa = FLIGHTS_CFG[fid]["df_sync"]
        m = 0
        while 20.0 * m + CLIP_LEN + 0.2 <= float(pts[-1]):
            t0 = 20.0 * m; m += 1
            sf = src_frames(pts, t0)
            ok = (sf + dfa).min() >= 0 and (sf + dfa).max() <= n - 1 and (sf + dt[fid]).min() >= 0 and (sf + dt[fid]).max() <= n - 1
            rec = {"flight": fid, "t0_video_s": t0, "valid": bool(ok)}
            if ok:
                V, pids = geometry(fid, sf[::3], 0.0)
                rec.update(pairs=int(V.sum()), inst_any=int(V.any(1).sum()),
                           supports_in_view=[p for j, p in enumerate(pids) if V[:, j].any()],
                           t_phys_start_s=round(float(tr[sf[0] + dfa]), 3), t_phys_end_s=round(float(tr[sf[-1] + dfa]), 3))
            tiles.append(rec)
    elig = [i for i, r in enumerate(tiles) if r["valid"] and r["pairs"] >= K_MIN]
    if len(elig) <= N_MAX:
        chosen = list(elig); how = "all eligible tiles"
    else:
        rng = np.random.default_rng(SEED); chosen = []
        for fid in FLIGHT_ORDER:
            fe = [i for i in elig if tiles[i]["flight"] == fid]
            if fe:
                chosen.append(int(rng.choice(fe)))
        rest = [i for i in elig if i not in chosen]
        chosen += [int(x) for x in rng.choice(rest, size=N_MAX - len(chosen), replace=False)]
        how = f"random sample of {N_MAX} of {len(elig)} eligible tiles (one per flight first), rng {SEED}"
    chosen = sorted(chosen, key=lambda i: (FLIGHT_ORDER.index(tiles[i]["flight"]), tiles[i]["t0_video_s"]))
    clips = []
    for k, i in enumerate(chosen):
        r = tiles[i]
        cid = f"N{k + 1:02d}_{SHORT[r['flight']]}_{int(r['t0_video_s']):03d}"
        d = V4 / "clips" / cid; d.mkdir(parents=True, exist_ok=True)
        pts = video_pts(r["flight"]); sf = src_frames(pts, r["t0_video_s"])
        tr = np.array([x["t_rel_s"] for x in load_traj(r["flight"])])
        np.save(d / "src_f.npy", sf); np.save(d / "t_frame.npy", tr[sf + FLIGHTS_CFG[r["flight"]]["df_sync"]])
        clips.append({"clip": cid, "flight": r["flight"], "corridor": FLIGHTS_CFG[r["flight"]]["corridor"], "t0_video_s": r["t0_video_s"],
                      "t_phys_start_s": r["t_phys_start_s"], "t_phys_end_s": r["t_phys_end_s"], "pairs_delta0": r["pairs"],
                      "inst_any_delta0": r["inst_any"], "supports_in_view": r["supports_in_view"]})
    out = {"rule": __doc__.split("PRE-REGISTERED RULE")[1].split("N_MAX was fixed")[0].strip(),
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), "K_MIN": K_MIN, "N_MAX": N_MAX, "seed": SEED, "selection": how,
           "n_tiles_valid": sum(r["valid"] for r in tiles), "n_eligible": len(elig), "tiles": tiles, "clips": clips,
           "secondary_clips": ["A1", "A2", "A3", "B1"]}
    (EVID / "tables" / "t_v4_clips.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in tiles:
        print(r["flight"], r["t0_video_s"], r.get("pairs"), r["valid"])
    print(how); print(json.dumps(clips, indent=1))


if __name__ == "__main__":
    main()
