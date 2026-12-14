# -*- coding: utf-8 -*-
"""S110 (agent R) - Shared channel adapters for the "cellular trace" condition (Ccell) of the twin and the video.

Library (importing has no side effects). `python s110_cell_channels.py` writes the realisation check
local_data/evidence_20261028/R/cell_channel_check.json.

Channel = s99.CellTraceChannel.from_realization(flight, r, t0 = 0.0, source), i.e. the pre-drawn DUCC LTE uplink window
of agent C2 (seed s99.seed_of(flight, r, source) = 99000 + 10000*i_source + 1000*i_flight + r), replayed on the pose
clock of the flight (t_rel_s of the trajectory = 0 at the start of the video window; window duration = video window of
the flight, the same as the realisation). Packets sent after the end of the window (< 0.2 s at the end of a flight) are
loss-free. Sub-row placement: s99 default ('slots').
  Ccell      source = "pooled" (all three DUCC sites; r = 0..49 of the 500 pre-drawn windows per flight)
  Ccell_C    source = "C"      (site C, the lossiest DUCC site, p = 0.52 %; cellular stress; r = 0..49 of 200)
Replicate r of flight F is the SAME realisation everywhere:
  * twin (s111/s112): obstacle datagrams at the 5 Hz ticks tl["t"], the R = 2 copy (same send-time mask, as
    s30.channel_T) and the 20 Hz pose packets tl["pose_t"], on the pose clock;
  * video (s113) and twin in the video windows (s114): the video RTP packets (pk["t"], pk["par_t"]) and the twin times
    relabelled to the video/channel clock by s26.to_video_clock, i.e. the twin and the video of one window see the same
    Bad intervals. Clips A1 and A2 (both M_20_1RR) share the flight's realisation r (one flight, one link): replicates
    are independent across r, not across clips of the same flight.
Codes in rollout records (the s20/s22 'p' slot, as s20 uses p = -1/-2 for the C2 traces): p = -10 (Ccell), -13 (Ccell_C),
tb = 0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s99_cell_trace_channel import CellTraceChannel, seed_of  # noqa: E402

SOURCES = {"Ccell": "pooled", "Ccell_C": "C"}
P_CODE = {"Ccell": -10.0, "Ccell_C": -13.0}
CODE_COND = {v: k for k, v in P_CODE.items()}
N_MC = 50
_CACHE = {}


def cell(flight, r, source, t0=0.0):
    key = (flight, int(r), source, float(t0))
    if key not in _CACHE:
        _CACHE[key] = CellTraceChannel.from_realization(flight, int(r), t0, source=source)
    return _CACHE[key]


def video_channel_factory(cond):
    """Drop-in for s20.channel(clip, flight, p, tb, mc), used by s22.rollout / s95b.rollout / s88.run."""
    src = SOURCES[cond]; code = P_CODE[cond]

    def chan(clip, flight, p, tb, mc):
        assert round(p, 4) == code, (p, code)
        return cell(flight, mc, src)
    return chan


def twin_masks(TL, cond, n_mc=N_MC):
    """s30.channel_T-compatible masks: list (n_mc) of {fid: (c1, c2, pose_lost)}; also the realised datagram loss."""
    src = SOURCES[cond]
    masks, pe = [], []
    for r in range(n_mc):
        fm = {}
        for tl in TL:
            ch = cell(tl["fid"], r, src)
            c1 = ch.lost(tl["t"])
            fm[tl["fid"]] = (c1, c1.copy(), ch.lost(tl["pose_t"]))
            pe.append(float(c1.mean()))
        masks.append(fm)
    return masks, float(np.mean(pe))


def realisation_info(cond, flights, n_mc=N_MC):
    src = SOURCES[cond]
    rows = []
    for f in flights:
        for r in range(n_mc):
            ch = cell(f, r, src)
            i = ch.info
            rows.append(dict(condition=cond, flight=f, replicate=r, seed=int(i["seed"]), src_flight=i["src_flight"],
                             src_link=i["src_link"], src_site=i["src_site"], src_offset_s=float(i["src_offset_s"]),
                             p_bad_time=float(ch.p), n_bursts=len(ch.bursts()),
                             src_datagram_loss=float(i["src_lost"]) / max(1, int(i["src_sent"]))))
    return rows


def main():
    """Check: (1) seeds match s99.seed_of; (2) re-drawing with the seed reproduces the stored Bad intervals;
    (3) realised loss of a 5 Hz and a 20 Hz stream vs the Bad-time share."""
    from common import FLIGHT_ORDER, HEAVY
    from s99_cell_trace_channel import flight_window
    out = HEAVY / "R"; out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for cond, src in SOURCES.items():
        n_ok, n_tot, maxdiff = 0, 0, 0.0
        loss5, loss20, pbad = [], [], []
        for f in FLIGHT_ORDER:
            w0, w1 = flight_window(f)
            for r in range(N_MC):
                ch = cell(f, r, src)
                assert int(ch.info["seed"]) == seed_of(f, r, src)
                if r < 5:   # re-draw from the seed (s99.realize draws with t0 = 0)
                    ch2 = CellTraceChannel(0.0, w1 - w0, np.random.default_rng(seed_of(f, r, src)), source=src)
                    a, b = np.array(ch.bursts()).reshape(-1, 2), np.array(ch2.bursts()).reshape(-1, 2)
                    n_tot += 1
                    if a.shape == b.shape:
                        d = float(np.abs(a - b).max()) if len(a) else 0.0
                        maxdiff = max(maxdiff, d); n_ok += d < 1e-5
                loss5.append(ch.lost(np.arange(0.0, w1 - w0, 0.2)).mean())
                loss20.append(ch.lost(np.arange(0.0, w1 - w0, 0.05)).mean())
                pbad.append(ch.p)
        rep[cond] = {"source": src, "redraw_identical": f"{n_ok}/{n_tot}", "redraw_max_abs_diff_s": maxdiff,
                     "mean_bad_time_share": float(np.mean(pbad)), "mean_loss_5Hz": float(np.mean(loss5)),
                     "mean_loss_20Hz": float(np.mean(loss20)), "share_windows_lossfree_5Hz": float(np.mean(np.array(loss5) == 0))}
    (out / "cell_channel_check.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
