# -*- coding: utf-8 -*-
"""S26 - F-01/F-02/F-04 (agent V2): copy of S23 (the twin at the SAME instants and under the SAME channel realisation as
the video rollouts of S22), fed by agent G's perception chain ('dense_G', agent T3: s73.build_timelines_G, cache
local_data/evidence_20261028/T3/timelines_G.pkl) instead of S2's 'dense' feed.

Usage: PY s26_twin_window_G.py [--clips A1 B1 ...] [--p ...] [--tb ...] [--mc 50] [--workers 4] [--naive-clock]
       (--naive-clock: diagnostic run WITHOUT the clock alignment, to V/twin_rollouts_G_naiveclock.jsonl)
Output: local_data/evidence_20261028/V/twin_rollouts_G.jsonl (resumable; written by the parent process only).

CLOCK ALIGNMENT (the only change of logic with respect to S23; see README_V2_twinG_window.md section 1)
  * Video side (s20.clip_phys_times, s21 -> V/<clip>/t_frame.npy, s22 packet send times): source video frame f is
    placed at t_rel_s of trajectory row f + df_sync_authors (0/30/0/90 frames for M_20_1RR/M_20_1R/M_20_1/M_1).
    This is the clock on which every channel realisation of S22 (and S23) is indexed.
  * 'dense' (S2, S23): tick of pose row idx = 0, 12, 24, ... carries the detections of video frame f = idx - df_sync_authors,
    at t = t_rel_s[idx] = t_rel_s[f + df_sync_authors]  -> identical convention to the video: no offset.
  * 'dense_G' (s73): tick of video frame f is placed at t_G = t_rel_s[f + dt_G] (dt_G = 38/31/40/35 frames, s42, GT-free);
    pose packets of that tick at t_rel_s[f + dt_G + 3k], k = 0..3; true frustum from pose row f + dt_G.
    Read on the video clock, every dense_G time is shifted by Delta = t_rel_s[f + dt_G] - t_rel_s[f + df_sync_authors]
    (trajectory rows are uniformly sampled, so Delta is one constant per flight: +0.650 s M_20_1RR, +0.017 s M_20_1R,
    -0.946 s M_1_LiDAR+RGB; asserted below to 1e-5 s, the rows being quantised to 1e-6 s).
  * Fix: a source frame f is ONE physical instant for both streams. S26 maps every dense_G time to the video
    (channel) clock, t' = t_G - Delta: t' = t_rel_s[f + df_sync_authors] (set exactly) for the obstacle datagram of frame
    f and t_rel_s[min(n-1, f + dt_G + 3k) - dt_G + df_sync_authors] (set exactly; = pose_t_G - Delta within 1e-5 s)
    for its four pose packets. The channel realisation (s20.channel, s20.seed_of) is then
    applied at those send instants, and the twin is queried at the clip's t_frame (frames 0,3,...,597). Hence the
    video RTP packets of source frame f, the twin datagram of frame f and its pose packets see the same channel state,
    and the twin state shown at query k is the one built from frames <= the source frame shown by the video at k.
    The pose used for the true and ground frusta stays G's (row f + dt_G): only the channel/query clock is relabelled.
  * Check (asserted): for every tick whose source frame f is one of the clip's output frames, t' equals that frame's
    t_frame exactly.

Model (identical to S23 / S2 'EpiR1' and 'HoldLast' on channel T): see s23_twin_window.py; metrics are the same keys.
Extra keys per row: 'feed' = 'dense_G', 'clock_shift_s' = Delta.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FLIGHTS_CFG, HEAVY, load_traj  # noqa: E402
from s20_select_clips import P_GRID, TB_GRID, VDIR, channel, clip_phys_times, load_clips, seed_of  # noqa: E402

TAU_S = 1.0
TL_G = HEAVY / "T3" / "timelines_G.pkl"
OUT = VDIR / "twin_rollouts_G.jsonl"


def run(tl, clip, flight, t_q, pos, p, tb, mc):
    """Verbatim S23.run, on a timeline whose 't' and 'pose_t' are already on the video (channel) clock."""
    t = tl["t"]; V = tl["V"]; F = tl["feeds"]["dense"]
    n, P = V.shape
    ch = channel(clip, flight, p, tb, mc)
    c1 = ch.lost(t); PS = ch.lost(tl["pose_t"])
    ls = np.full(P, -np.inf); ev = np.zeros(P, bool); lpt = 0
    LS = np.zeros((n, P)); EV = np.zeros((n, P), bool); VG = np.zeros((n, P), bool)
    for s in range(n):
        if not PS[s].all():
            lpt = s
        hit = F[s] & (not c1[s])
        ls = np.where(hit, t[s], ls); ev |= hit
        LS[s] = ls; EV[s] = ev; VG[s] = V[lpt]
    sq = np.clip(np.searchsorted(t, t_q, side="right") - 1, 0, n - 1)
    age = t_q[:, None] - LS[sq]                      # (Q, P)
    vin = V[sq]; disc = EV[sq]; vgs = VG[sq]
    live = age <= TAU_S
    m = vin & disc
    stale = m & ~live
    rec = {"clip": clip, "p": p, "tb": tb, "mc": mc, "seed": seed_of(clip, p, tb, mc), "feed": "dense_G",
           "clock_shift_s": round(float(tl["clock_shift_s"]), 6),
           "obs_loss_window": round(float(c1[(t >= t_q[0]) & (t <= t_q[-1])].mean()), 4),
           "pose_loss_window": round(float(PS[(t >= t_q[0]) & (t <= t_q[-1])].mean()), 4),
           "n_pos": int(len(pos)),
           "live_pos_pct": round(100 * float((live & vin)[pos].any(1).mean()), 2) if len(pos) else None,
           "infov_pos_pct": round(100 * float(vin[pos].any(1).mean()), 2) if len(pos) else None,
           "n_infov_pairs": int(m.sum()),
           "live_ent_pct": round(100 * float((m & live).sum() / max(1, m.sum())), 2),
           "stale_ent_pct": round(100 * float(stale.sum() / max(1, m.sum())), 2),
           "ff_contract_pct": 0.0 if stale.sum() == 0 else round(100 * float((stale & live).sum() / stale.sum()), 2),
           "ff_holdlast_ent_pct": round(100 * float(stale.sum() / max(1, m.sum())), 2),
           "unwarned_stale_pct": round(100 * float((stale & ~vgs).sum() / max(1, stale.sum())), 2) if stale.sum() else None,
           "inst_any_stale_pct": round(100 * float(stale.any(1)[m.any(1)].mean()), 2) if m.any() else None,
           "inst_none_live_pct": round(100 * float((~(m & live).any(1))[m.any(1)].mean()), 2) if m.any() else None}
    win = (t >= t_q[0]) & (t <= t_q[-1])
    sf = V & EV & ((t[:, None] - LS) > TAU_S)
    warn = sf & VG
    ttw = []; n_ep = 0
    for j in range(P):
        s = 0
        while s < n:
            if sf[s, j] and (s == 0 or not sf[s - 1, j]):
                e = s
                while e < n and sf[e, j]:
                    e += 1
                if win[s]:
                    n_ep += 1
                    w = np.where(warn[s:e, j])[0]
                    if len(w):
                        ttw.append(t[s + w[0]] - t[s])
                s = e
            else:
                s += 1
    rec.update({"stale_episodes": n_ep, "warned_ep_pct": round(100 * len(ttw) / n_ep, 2) if n_ep else None,
                "ttw_mean_s": round(float(np.mean(ttw)), 3) if ttw else None})
    if mc == 0:
        rec["live_any_samp"] = [int(x) for x in (live & vin).any(1)]
        rec["infov_samp"] = [int(x) for x in vin.any(1)]
        rec["min_age_samp"] = [None if not np.isfinite(x) else round(float(x), 3)
                               for x in np.where(m, age, np.inf).min(1)]
    return rec


def to_video_clock(tlG, clip_rec):
    """Return a shallow copy of the dense_G timeline with 't' and 'pose_t' on the video/channel clock (see docstring)."""
    fid = tlG["fid"]
    tr = np.array([r["t_rel_s"] for r in load_traj(fid)])
    dfa = FLIGHTS_CFG[fid]["df_sync"]; dtg = int(tlG["df_sync"])
    fr = np.asarray(tlG["frames"], int)
    ok = (fr + dfa >= 0) & (fr + dfa <= len(tr) - 1)
    d = tr[fr[ok] + dtg] - tr[fr[ok] + dfa]
    delta = float(np.median(d))
    assert np.max(np.abs(d - delta)) < 1e-5, (fid, "non-constant clock shift")   # rows are 1e-6 s quantised
    assert np.allclose(tlG["t"], tr[fr + dtg]), fid
    tl = dict(tlG)
    # obstacle datagram of frame f: exactly t_rel_s[f + df_sync_authors] (bit-identical to t_frame, so that
    # searchsorted ties at the query instants resolve as in S23); outside the trajectory: t_G - Delta
    tl["t"] = np.where(ok, tr[np.clip(fr + dfa, 0, len(tr) - 1)], tlG["t"] - delta)
    assert np.all(np.diff(tl["t"]) > 0), fid
    # 20 Hz pose packets of the tick: rows min(n-1, f + dt_G + 3k) (s73) shifted by dt_G - df_sync_authors rows, exactly
    pr = np.minimum(len(tr) - 1, fr[:, None] + dtg + 3 * np.arange(4)[None, :]) - (dtg - dfa)
    pin = (pr >= 0) & (pr <= len(tr) - 1)
    tl["pose_t"] = np.where(pin, tr[np.clip(pr, 0, len(tr) - 1)], tlG["pose_t"] - delta)
    assert np.allclose(tl["pose_t"], tlG["pose_t"] - delta, atol=1e-5), fid
    tl["clock_shift_s"] = delta
    # check: tick of source frame f lands exactly on the t_frame of the clip frame that shows source frame f
    t_frame = np.load(VDIR / clip_rec["clip"] / "t_frame.npy")
    _, src_f = clip_phys_times(fid, clip_rec["t0_video_s"])
    assert np.allclose(t_frame, tr[src_f + dfa])
    common = np.intersect1d(fr, src_f)
    assert len(common) > 0
    for f in common:
        k = int(np.where(src_f == f)[0][0]); s = int(np.where(fr == f)[0][0])
        assert tl["t"][s] == t_frame[k], (fid, f, tl["t"][s], t_frame[k])
    return tl, delta, len(common)


def job(args):
    c, conds, mc_n, done, naive = args
    TL = {x["fid"]: x for x in pickle.loads(TL_G.read_bytes())}
    tl, delta, n_chk = to_video_clock(TL[c["flight"]], c)
    if naive:     # diagnostic only: dense_G left on its own clock (t_rel_s[f + dt_G]) against the video's t_frame
        tl = dict(TL[c["flight"]], clock_shift_s=0.0); n_chk = 0
    d = VDIR / c["clip"]
    t_q = np.load(d / "t_frame.npy")[::3]
    ref_box = json.loads((d / "ref_boxes.json").read_text())
    pos = np.array([si for si, b in enumerate(ref_box) if b is not None], int)
    out = []
    for p, tb in conds:
        for mc in range(1 if p == 0 else mc_n):
            if (c["clip"], round(p, 4), round(tb, 4), mc) in done:
                continue
            out.append(run(tl, c["clip"], c["flight"], t_q, pos, p, tb, mc))
    return c["clip"], delta, n_chk, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=None)
    ap.add_argument("--p", type=float, nargs="+", default=list(P_GRID))
    ap.add_argument("--tb", type=float, nargs="+", default=list(TB_GRID))
    ap.add_argument("--mc", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--naive-clock", action="store_true",
                    help="diagnostic: no clock alignment (output twin_rollouts_G_naiveclock.jsonl)")
    a = ap.parse_args()
    out_p = VDIR / "twin_rollouts_G_naiveclock.jsonl" if a.naive_clock else OUT
    done = set()
    if out_p.exists():
        for l in out_p.read_text(encoding="utf-8").splitlines():
            r = json.loads(l); done.add((r["clip"], round(r["p"], 4), round(r["tb"], 4), r["mc"]))
    conds = []
    for p in [0.0] + [x for x in a.p if x != 0]:
        for tb in ([0.0] if p <= 0 else a.tb):   # p < 0: measured-trace replay (see s20.channel)
            conds.append((p, tb))
    clips = [c for c in load_clips() if not a.clips or c["clip"] in a.clips]
    with ProcessPoolExecutor(max_workers=min(a.workers, 6, len(clips))) as ex, out_p.open("a", encoding="utf-8") as fo:
        for clip, delta, n_chk, recs in ex.map(job, [(c, conds, a.mc, done, a.naive_clock) for c in clips]):
            for r in recs:
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{clip}: clock shift dense_G - video = {delta:+.4f} s; {n_chk} tick/frame coincidences checked; "
                  f"{len(recs)} rollouts written", flush=True)


if __name__ == "__main__":
    main()
