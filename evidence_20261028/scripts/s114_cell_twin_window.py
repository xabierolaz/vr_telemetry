# -*- coding: utf-8 -*-
"""S114 (agent R) - The twin in the four video windows under the cellular-trace condition (link vs detector, as s88)
and the twin side of the common ground-truth task (as s95c), on the SAME channel realisation as the video (s113).

Imported, not modified: s88_twinB_window (ground, query, run: blind tracks, lossless pairing, link/detector split),
s83 (load_blind, vis_versions), s26.to_video_clock, s95c (frustum, TAU_S). The channel factory seen by s88.run is
replaced in-process by a dispatcher: p = -10 / -13 -> s110 cell channel (s99 realisation of the flight, replicate mc,
video/channel clock, t0 = 0); any other p -> the original s20.channel (unchanged seeds). Conditions:
  lossless (p = 0), Ccal (0.0579, 2.3919), Ctrace_shift (-2, 0), Ccell (-10, 0), Ccell_C (-13, 0); 50 rollouts per clip.
Lossless, Ccal and Ctrace_shift are recomputed and checked against V/twin_rollouts_B.jsonl (s88).
Common GT task, twin side (pairs (instant, surveyed support) in the true frustum, V3/gt/<clip>/frustum.npz of s95b):
  twin_B : blind tracks, support LIVE (assigned-track detection delivered <= 1 s before the instant), as s95c;
  twin_G : dense_G feed (reprojection identity), tau = 3 deg (T3/timelines_G.pkl) and 8 deg (V3/gt/tau8/timelines_G_tau8.pkl,
           read with pickle; nothing rebuilt), as s95c.twin_hits.
Usage: PY s114_cell_twin_window.py   (from evidence_20261028/scripts/; single process)
Outputs: local_data/evidence_20261028/R/twin_window_cell.jsonl, R/twin_gt_cell.csv, R/s114_checks.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s20_select_clips as s20  # noqa: E402
import s83_twinB_core as B  # noqa: E402
import s88_twinB_window as S88  # noqa: E402
import s110_cell_channels as CC  # noqa: E402
from s26_twin_window_G import to_video_clock  # noqa: E402
from common import HEAVY  # noqa: E402

RDIR = HEAVY / "R"
GTD = HEAVY / "V3" / "gt"
TAU_S = 1.0
CONDS = {"lossless": (0.0, 0.0), "Ccal": (0.0579, 2.3919), "Ctrace_shift": (-2.0, 0.0), "Ccell": (-10.0, 0.0), "Ccell_C": (-13.0, 0.0)}
_ORIG = s20.channel


def dispatch(clip, flight, p, tb, mc):
    code = round(p, 4)
    if code in CC.CODE_COND:
        return CC.video_channel_factory(CC.CODE_COND[code])(clip, flight, p, tb, mc)
    return _ORIG(clip, flight, p, tb, mc)


def frustum(clip):
    z = np.load(GTD / clip / "frustum.npz")
    return z["V_q"], [str(x) for x in z["pids"]]


def main():
    t0 = time.time()
    S88.channel = dispatch                # in-process substitution (s88 unmodified)
    TL, _ = B.load_blind("dt0", log=lambda *a: None)
    TLd = {x["fid"]: x for x in TL}
    TLG = {3.0: {x["fid"]: x for x in pickle.loads((HEAVY / "T3" / "timelines_G.pkl").read_bytes())},
           8.0: {x["fid"]: x for x in pickle.loads((GTD / "tau8" / "timelines_G_tau8.pkl").read_bytes())}}
    out_w, gt_rows = [], []
    for c in s20.load_clips():
        tl, delta, n_chk = to_video_clock(TLd[c["flight"]], c)
        visv = B.vis_versions(tl, 4.0)
        d = s20.VDIR / c["clip"]
        t_q = np.load(d / "t_frame.npy")[::3]
        ref_box = json.loads((d / "ref_boxes.json").read_text())
        pos = np.array([si for si, b in enumerate(ref_box) if b is not None], int)
        n = len(tl["t"])
        LS0, EV0, VG0 = S88.ground(tl, np.zeros(n, bool), np.zeros(tl["pose_t"].shape, bool), visv)
        Q0 = S88.query(tl, LS0, EV0, VG0, t_q)
        V, pids = frustum(c["clip"])
        assert list(tl["pids"]) == pids
        t = tl["t"]; sq = np.clip(np.searchsorted(t, t_q, side="right") - 1, 0, n - 1)
        tlg = {tau: to_video_clock(TLG[tau][c["flight"]], c)[0] for tau in (3.0, 8.0)}
        for cname, (p, tb) in CONDS.items():
            for mc in range(1 if p == 0 else CC.N_MC):
                rec = S88.run(tl, c["clip"], c["flight"], t_q, pos, p, tb, mc, Q0, visv)
                rec["condition"] = cname
                if cname in CC.SOURCES:
                    ch = CC.cell(c["flight"], mc, CC.SOURCES[cname]); rec["seed"] = int(ch.info["seed"])
                out_w.append(rec)
                ch = dispatch(c["clip"], c["flight"], p, tb, mc)
                LSs, _, _ = S88.ground(tl, ch.lost(t), ch.lost(tl["pose_t"]), visv)
                live = (t_q[:, None] - LSs[sq]) <= TAU_S
                gt_rows.append({"clip": c["clip"], "stream": "twin_B", "condition": cname, "p": p, "tb": tb, "mc": mc, "tau": 3.0,
                                "hits": int((live & V).sum()), "pairs": int(V.sum())})
                for tau, tg in tlg.items():
                    tg_t = tg["t"]; F = tg["feeds"]["dense"]
                    lost = ch.lost(tg_t)
                    hitm = F & ~lost[:, None]
                    idx = np.where(hitm, np.arange(len(tg_t))[:, None], -1)
                    last = np.maximum.accumulate(idx, axis=0)
                    LSg = np.where(last >= 0, tg_t[np.clip(last, 0, None)], -np.inf)
                    sqg = np.clip(np.searchsorted(tg_t, t_q, side="right") - 1, 0, len(tg_t) - 1)
                    liveg = (t_q[:, None] - LSg[sqg]) <= TAU_S
                    gt_rows.append({"clip": c["clip"], "stream": "twin_G", "condition": cname, "p": p, "tb": tb, "mc": mc, "tau": tau,
                                    "hits": int((liveg & V).sum()), "pairs": int(V.sum())})
        print(f"{c['clip']}: clock shift {delta:+.4f} s, done ({time.time() - t0:.0f} s)", flush=True)
    RDIR.mkdir(parents=True, exist_ok=True)
    with (RDIR / "twin_window_cell.jsonl").open("w", encoding="utf-8") as f:
        for r in out_w:
            f.write(json.dumps(r) + "\n")
    G = pd.DataFrame(gt_rows); G.to_csv(RDIR / "twin_gt_cell.csv", index=False)
    # checks: recomputed lossless / Ccal / Ctrace_shift window rows == s88's file; twin GT rows == s95c's published table
    old = {}
    for l in (s20.VDIR / "twin_rollouts_B.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l); old[(r["clip"], round(r["p"], 4), round(r["tb"], 4), r["mc"])] = r
    n_cmp, n_bad = 0, 0
    for r in out_w:
        o = old.get((r["clip"], round(r["p"], 4), round(r["tb"], 4), r["mc"]))
        if o is None:
            continue
        n_cmp += 1
        n_bad += any(o.get(k) != r.get(k) for k in ("inst_none_live_all_pct", "inst_none_live_link_all_pct", "live_pos_pct", "stale_ent_pct"))
    pub = pd.read_csv(B.TABLES / "t_videoW_gt_task.csv")
    chk_gt = {}
    for stream, tau in (("twin_B", 3.0), ("twin_G", 3.0), ("twin_G", 8.0)):
        g = G[(G.stream == stream) & (G.tau == tau) & (G.condition == "Ccal")]
        H = g.pivot_table(index="mc", columns="clip", values="hits", aggfunc="first"); N = g.groupby("clip").pairs.first()
        mine = float((100 * H.sum(axis=1) / N.sum()).mean())
        q = pub[(pub.stream == stream) & (pub.tau_deg == tau) & (pub.condition == "Ccal") & (pub.stat == "pairW_ALL4")]
        chk_gt[f"{stream}_tau{tau:g}_Ccal_pairW"] = {"recomputed": round(mine, 4), "published": round(float(q["mean"].iloc[0]), 4) if len(q) else None}
    chk = {"window_rows_compared_with_s88": n_cmp, "window_rows_mismatched": n_bad, "gt_twin_check": chk_gt,
           "runtime_s": round(time.time() - t0, 1)}
    (RDIR / "s114_checks.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print(json.dumps(chk, indent=2))


if __name__ == "__main__":
    main()
