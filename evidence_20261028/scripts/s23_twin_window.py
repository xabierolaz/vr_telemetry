# -*- coding: utf-8 -*-
"""S23 - F-01/F-02/F-04 (agent V): the twin at the SAME instants and under the SAME channel realisation as
the video rollouts of S22, fed by the REAL dense detector (S1/S2 'dense' feed), not by the oracle.

Usage: PY s23_twin_window.py [--clips A1 B1 ...] [--p ...] [--tb ...] [--mc 50]
Output: local_data/evidence_20261028/V/twin_rollouts.jsonl (resumable).

Model (identical to S2 'EpiR1' / 'HoldLast' on channel T, dense feed): 5 Hz ticks of the whole flight;
obstacle datagram of tick s lost iff the link is Bad at its tick time; the four 20 Hz pose packets of the
tick lost iff Bad at their send times; ground frustum = Eq. 3 with the last received pose.
  age_p(t)   = t - time of the last RECEIVED detection datagram of support p
  contract   LIVE if age <= tau_s = 1 s; else WARN (IN_FRUSTUM_UNCONFIRMED) if the ground frustum contains p,
             else RET (OUT_OF_FOV_RETAINED)                          -> never shows stale data as LIVE (design)
  hold-last  always LIVE                                             -> shows every stale datum as LIVE (design)
Queried at the 200 sampled display instants of the clip (physical time of video frames 0,3,...,597).
Measured per rollout:
  live_pos_pct       share of reference-positive instants (same set as video recall) with >= 1 support in the
                     TRUE frustum shown LIVE (S3 definition)
  stale_ent_pct      share of (instant, discovered support in the true frustum) with age > tau_s
  ff_contract_pct    share of those stale pairs displayed LIVE by the contract (0 by design; computed as a check)
  ff_holdlast_ent_pct share of all in-frustum pairs displayed LIVE while stale by hold-last (= stale_ent_pct)
  unwarned_stale_pct share of stale pairs shown RET instead of WARN (pose lost -> wrong ground frustum)
  ttw_mean_s         contract: mean time from the onset of a stale in-frustum episode (tick resolution) to
                     the first WARN tick, over episodes starting inside the clip; warned_ep_pct = share warned
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s20_select_clips import P_GRID, TB_GRID, VDIR, channel, load_clips, seed_of  # noqa: E402

TAU_S = 1.0


def run(tl, clip, flight, t_q, pos, p, tb, mc):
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
    rec = {"clip": clip, "p": p, "tb": tb, "mc": mc, "seed": seed_of(clip, p, tb, mc),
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
    # time to warning (tick resolution) for stale in-frustum episodes that start inside the clip window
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=None)
    ap.add_argument("--p", type=float, nargs="+", default=list(P_GRID))
    ap.add_argument("--tb", type=float, nargs="+", default=list(TB_GRID))
    ap.add_argument("--mc", type=int, default=50)
    a = ap.parse_args()
    TL = {x["fid"]: x for x in pickle.loads((VDIR / "twin_timelines.pkl").read_bytes())}
    out = VDIR / "twin_rollouts.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(l); done.add((r["clip"], round(r["p"], 4), round(r["tb"], 4), r["mc"]))
    with out.open("a", encoding="utf-8") as fo:
        for c in load_clips():
            if a.clips and c["clip"] not in a.clips:
                continue
            d = VDIR / c["clip"]
            t_q = np.load(d / "t_frame.npy")[::3]
            ref_box = json.loads((d / "ref_boxes.json").read_text())
            pos = np.array([si for si, b in enumerate(ref_box) if b is not None], int)
            for p in [0.0] + [x for x in a.p if x != 0]:
                for tb in ([0.0] if p <= 0 else a.tb):   # p < 0: measured-trace replay (see s20.channel)
                    for mc in range(1 if p == 0 else a.mc):
                        if (c["clip"], round(p, 4), round(tb, 4), mc) in done:
                            continue
                        fo.write(json.dumps(run(TL[c["flight"]], c["clip"], c["flight"], t_q, pos, p, tb, mc)) + "\n")
            print(c["clip"], "done", flush=True)


if __name__ == "__main__":
    main()
