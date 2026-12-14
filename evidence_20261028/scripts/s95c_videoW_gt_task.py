# -*- coding: utf-8 -*-
"""S95c - agent V3 (round-2 verdict, F-01 extended): COMMON ground-truth task for video and twin.

Denominator (same for every stream): pairs (sampled instant i, surveyed support j) with j in the TRUE frustum at i
(Eq. 3 with G's synced pose and flight-held-out mount; V3/gt/<clip>/frustum.npz written by s95b). 200 instants per
clip on the clip's t_frame[0::3]; the pairs per clip are A1 553, A2 92, A3 89, B1 200.
Hits:
  <config>_mem1s         symmetric variant: hit at i if a picture displayed at a sampled instant i' in [i - 1 s, i] held a
                         box associated with j and that picture is still <= 1 s old at i (the twin's LIVE window is 1 s
                         of persistence; the plain video hit needs the box in the picture displayed now).
  ref720 (s95b --ref)    ceiling of the video detector: the 720p reference (crf 12) at every instant, no loss.
  video (s95b rows)      the displayed picture is <= 1 s old and holds a YOLOE box associated with j by reprojection
                         (s40.associate_reprojection, tau = 3 deg; sensitivity 8 deg).
  twin dense_G           support j is LIVE at i: a datagram of the dense_G feed associated with j (primary observation
                         of the tick, reprojection identity tau = 3 deg as in s73) was delivered <= 1 s before i, on the
                         video/channel clock (s26.to_video_clock) and under the same channel realisation (s20.channel,
                         s20.seed_of). tau = 8 deg: the same feed rebuilt with s73's code and tau = 8 deg (s73 globals
                         redirected to V3/gt/tau8; T3 files untouched).
  twin blind tracks (T4) read from V/twin_rollouts_B.jsonl if it exists. Required per row: clip, p, tb, mc and
                         'live_pairs_samp' = list of 200 lists with the ids of the supports whose ASSIGNED track had a
                         detection delivered <= 1 s before sampled instant i (optional 'tau_deg', default 3). If the file
                         or the key is missing the stream is skipped (re-run this script when T4 has written it).
Pooling per Monte Carlo replicate m (rollout m of every clip; independent seeds across clips):
  pairW = sum_c hits_cm / sum_c pairs_c ; clipEW = mean_c (hits_cm / pairs_c) ; A1B1 = pairW over A1 and B1.
  Mean and 95 % t interval over the 50 replicates; lossless = one deterministic rollout.
Validation: the s95b copy of the s22 rollout must reproduce frozen_pct, stale_new_pct and recall_fresh_pct of every s22
row with the same (clip, config, kbps, p, T_B, mc).
Outputs: tables/t_videoW_gt_task.csv (long), tables/t_videoW_gt_task.tex, tables/t_videoW_gt_task_checks.json.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, HEAVY  # noqa: E402
from s20_select_clips import VDIR, channel, load_clips  # noqa: E402
from s92_videoW_means import CFG_LAB, CFGS, CLIPS, INFO, fmt, tci  # noqa: E402

T = EVID / "tables"
GTD = HEAVY / "V3" / "gt"
TAU_S = 1.0
CONDS = {"lossless": (0.0, 0.0), "Ccal": (0.0579, 2.3919), "C1": (0.15, 1.0286)}
TAUS = (3.0, 8.0)
LAB = dict(CFG_LAB, twin_G="Twin contract, dense_G", twin_B="Twin contract, blind tracks (T4)",
           ref720="Video 720p reference, crf 12 (ceiling)",
           h264_mem1s="H.264, 1 s memory", h265_mem1s="H.265, 1 s memory", h264ir_mem1s="H.264 intra-refresh, 1 s memory",
           h264fec_mem1s="H.264 + RS-FEC, 1 s memory")


def frustum(clip):
    z = np.load(GTD / clip / "frustum.npz")
    return z["V_q"], [str(x) for x in z["pids"]]


def video_hits():
    rows = []
    for c in CLIPS:
        V, pids = frustum(c)
        for cfg in CFGS + ("ref720",):
            f = GTD / c / (f"gt_{cfg}_500.jsonl" if cfg != "ref720" else "gt_ref720.jsonl")
            if not f.exists():
                continue
            seen = set()
            for l in f.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                key = (round(r["p"], 4), round(r["tb"], 4), r["mc"])
                if key in seen:
                    continue
                seen.add(key)
                for ti, tau in enumerate(r["taus_deg"]):
                    # A[si, j]: displayed picture at si (age <= 1 s) holds a box associated with j; K[si]: its frame index
                    A = np.zeros(V.shape, bool); K = np.full(V.shape[0], -10 ** 6)
                    for si, (a, k, *ids) in r["gt"].items():
                        if a is None or a > TAU_S:
                            continue
                        hs = set(ids[ti]); K[int(si)] = k
                        A[int(si)] = [pid in hs for pid in pids]
                    h = int((A & V).sum())
                    # '1 s memory' variant (symmetry with the twin's LIVE window): hit at i if some displayed picture at a
                    # sampled instant i' in [i - 1 s, i] held an associated box and that picture is <= 1 s old at i
                    M = np.zeros(V.shape, bool)
                    for si in range(V.shape[0]):
                        for sj in range(max(0, si - 10), si + 1):
                            if A[sj].any() and (3 * si - K[sj]) / 30.0 <= TAU_S + 1e-9:
                                M[si] |= A[sj]
                    for stream, hh in ((cfg, h), (cfg + "_mem1s", int((M & V).sum()))):
                        if cfg == "ref720" and stream.endswith("_mem1s"):
                            continue
                        rows.append({"clip": c, "stream": stream, "p": key[0], "tb": key[1], "mc": r["mc"], "tau": tau, "hits": hh,
                                     "pairs": int(V.sum()), "frozen_pct": r["frozen_pct"], "stale_new_pct": r["stale_new_pct"],
                                     "recall_fresh_pct": r["recall_fresh_pct"]})
    return pd.DataFrame(rows)


def validate(D):
    """s95b metrics vs s22 rows (same key)."""
    bad, n = [], 0
    for c in CLIPS:
        for cfg in CFGS:
            s22 = {}
            for l in (VDIR / c / f"mc_{cfg}_500.jsonl").read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                s22.setdefault((round(r["p"], 4), round(r["tb"], 4), r["mc"]), r)
            q = D[(D["clip"] == c) & (D.stream == cfg) & (D.tau == TAUS[0])]
            for _, r in q.iterrows():
                o = s22.get((r.p, r.tb, r.mc))
                if o is None:
                    continue
                n += 1
                for m in ("frozen_pct", "stale_new_pct", "recall_fresh_pct"):
                    if o[m] != r[m]:
                        bad.append((c, cfg, r.p, r.tb, int(r.mc), m, o[m], r[m]))
    return n, bad


def twin_tl(tau):
    """dense_G timelines (s73), tau = 3: the published T3 cache; tau = 8: rebuilt with s73's code, redirected output."""
    if tau == 3.0:
        return {x["fid"]: x for x in pickle.loads((HEAVY / "T3" / "timelines_G.pkl").read_bytes())}
    import s73_twinG_feed as s73
    d = GTD / "tau8"; d.mkdir(parents=True, exist_ok=True)
    s73.T3 = d; s73.CACHE = d / "timelines_G_tau8.pkl"; s73.TAU = float(tau)
    return {x["fid"]: x for x in s73.build_timelines_G(force=not s73.CACHE.exists(), log=lambda *a: None)}


def twin_hits(n_mc=50):
    from s26_twin_window_G import to_video_clock
    rows = []
    for tau in TAUS:
        TL = twin_tl(tau)
        for c in load_clips():
            V, pids = frustum(c["clip"])
            tl, _, _ = to_video_clock(TL[c["flight"]], c)
            assert list(tl["pids"]) == pids, (c["clip"], tl["pids"], pids)
            t = tl["t"]; F = tl["feeds"]["dense"]
            t_q = np.load(VDIR / c["clip"] / "t_frame.npy")[::3]
            sq = np.clip(np.searchsorted(t, t_q, side="right") - 1, 0, len(t) - 1)
            for cname, (p, tb) in CONDS.items():
                for mc in range(1 if p == 0 else n_mc):
                    lost = channel(c["clip"], c["flight"], p, tb, mc).lost(t)
                    hitm = F & ~lost[:, None]
                    idx = np.where(hitm, np.arange(len(t))[:, None], -1)
                    last = np.maximum.accumulate(idx, axis=0)            # last delivered tick per support
                    LS = np.where(last >= 0, t[np.clip(last, 0, None)], -np.inf)
                    live = (t_q[:, None] - LS[sq]) <= TAU_S
                    rows.append({"clip": c["clip"], "stream": "twin_G", "p": p, "tb": tb, "mc": mc, "tau": tau,
                                 "hits": int((live & V).sum()), "pairs": int(V.sum())})
    return pd.DataFrame(rows)


def twin_blind_from_tracks(n_mc=50):
    """Blind-track twin (agent T4) recomputed with T4's own code, read only: s83.load_blind('dt0') (cache
    T4/tracks_dt0.pkl; never rebuilt here), s26.to_video_clock, s88.ground (support = freshest of its assigned tracks).
    Hit = pair in the true frustum (V_q) and the support's assigned-track detection delivered <= 1 s before the instant."""
    if not (HEAVY / "T4" / "tracks_dt0.pkl").exists():
        return None, "T4/tracks_dt0.pkl not found"
    import s83_twinB_core as B
    import s88_twinB_window as S88
    from s26_twin_window_G import to_video_clock
    TL, _ = B.load_blind("dt0", log=lambda *a: None)
    TLd = {x["fid"]: x for x in TL}
    rows = []
    for c in load_clips():
        V, pids = frustum(c["clip"])
        tl, _, _ = to_video_clock(TLd[c["flight"]], c)
        assert list(tl["pids"]) == pids and len(tl["sup_set"]) == len(pids), (c["clip"], tl["pids"], pids)
        visv = B.vis_versions(tl, 4.0)
        t = tl["t"]; t_q = np.load(VDIR / c["clip"] / "t_frame.npy")[::3]
        sq = np.clip(np.searchsorted(t, t_q, side="right") - 1, 0, len(t) - 1)
        for cname, (p, tb) in CONDS.items():
            for mc in range(1 if p == 0 else n_mc):
                ch = channel(c["clip"], c["flight"], p, tb, mc)
                LSs, _, _ = S88.ground(tl, ch.lost(t), ch.lost(tl["pose_t"]), visv)
                live = (t_q[:, None] - LSs[sq]) <= TAU_S
                rows.append({"clip": c["clip"], "stream": "twin_B", "p": p, "tb": tb, "mc": mc, "tau": 3.0,
                             "hits": int((live & V).sum()), "pairs": int(V.sum())})
    return pd.DataFrame(rows), "ok (recomputed from T4/tracks_dt0.pkl with s83/s88 functions; identity is blind, tau n/a)"


def twin_blind():
    D, msg = twin_blind_from_tracks()
    if D is not None:
        return D, msg
    f = VDIR / "twin_rollouts_B.jsonl"
    if not f.exists():
        return None, "V/twin_rollouts_B.jsonl not found (T4): blind-track twin skipped"
    rows, frus = [], {c: frustum(c) for c in CLIPS}
    for l in f.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if "live_pairs_samp" not in r or r.get("clip") not in frus:
            continue
        V, pids = frus[r["clip"]]
        h = sum(1 for si, ids in enumerate(r["live_pairs_samp"]) for j, pid in enumerate(pids) if V[si, j] and pid in set(ids))
        rows.append({"clip": r["clip"], "stream": "twin_B", "p": round(r["p"], 4), "tb": round(r["tb"], 4), "mc": r["mc"],
                     "tau": float(r.get("tau_deg", 3.0)), "hits": h, "pairs": int(V.sum())})
    if not rows:
        return None, "V/twin_rollouts_B.jsonl has no 'live_pairs_samp' rows: blind-track twin skipped"
    return pd.DataFrame(rows).drop_duplicates(subset=["clip", "p", "tb", "mc", "tau"]), "ok"


def summarise(D):
    out = []
    for (stream, tau), g0 in D.groupby(["stream", "tau"]):
        for cname, (p, tb) in CONDS.items():
            g = g0[(g0.p.round(4) == p) & (g0.tb.round(4) == tb)]
            if not len(g):
                continue
            H = g.pivot_table(index="mc", columns="clip", values="hits", aggfunc="first")
            N = g.groupby("clip").pairs.first()
            res = {}
            for c in CLIPS:
                if c in H:
                    res["rate_" + c] = 100 * H[c].dropna().values / N[c]
            full = H.dropna()
            if set(CLIPS) <= set(full.columns):
                res["pairW_ALL4"] = 100 * full[list(CLIPS)].sum(axis=1).values / N[list(CLIPS)].sum()
                res["clipEW_ALL4"] = np.mean([100 * full[c].values / N[c] for c in CLIPS], axis=0)
            if set(INFO) <= set(full.columns):
                res["pairW_A1B1"] = 100 * full[list(INFO)].sum(axis=1).values / N[list(INFO)].sum()
            for k, v in res.items():
                mu, lo, hi = tci(v)
                out.append({"stream": stream, "tau_deg": tau, "condition": cname, "stat": k, "mean": mu, "lo": lo, "hi": hi,
                            "n_rep": len(v), "pairs": int(N.sum()) if "ALL4" in k else (int(N[list(INFO)].sum()) if "A1B1" in k else int(N[k[5:]]))})
    return pd.DataFrame(out)


def main():
    Dv = video_hits()
    n_val, bad = validate(Dv)
    print(f"validation vs s22: {n_val} rollouts compared, {len(bad)} mismatches", bad[:5])
    Dt = twin_hits()
    Db, msg_b = twin_blind()
    print("twin blind:", msg_b)
    D = pd.concat([Dv[["clip", "stream", "p", "tb", "mc", "tau", "hits", "pairs"]], Dt] + ([Db] if Db is not None else []), ignore_index=True)
    D["p"] = D.p.round(4); D["tb"] = D.tb.round(4)
    S = summarise(D)
    S.round(4).to_csv(T / "t_videoW_gt_task.csv", index=False)
    pairs = {c: int(frustum(c)[0].sum()) for c in CLIPS}
    (T / "t_videoW_gt_task_checks.json").write_text(json.dumps({"validation_rollouts": n_val, "validation_mismatches": len(bad),
                                                                 "mismatch_examples": bad[:20], "pairs_per_clip": pairs,
                                                                 "twin_blind": msg_b}, indent=2), encoding="utf-8")

    def cell(stream, tau, cond, stat):
        q = S[(S.stream == stream) & (S.tau_deg == tau) & (S.condition == cond) & (S.stat == stat)]
        return "--" if not len(q) else fmt(q.iloc[0]["mean"], q.iloc[0].lo, q.iloc[0].hi)

    streams = ["ref720"] + list(CFGS) + ["h264_mem1s", "h265_mem1s", "twin_G"] + (["twin_B"] if Db is not None else [])
    L = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\caption{Common ground-truth task: share (\%) of (instant, surveyed support) pairs with the support inside the true frustum "
         r"(Eq.~3, synchronised pose, flight-held-out mount) in which the stream shows that support as current. Video: the displayed "
         r"picture is at most 1~s old and holds a YOLOE-26s-seg box associated with the support by reprojection; twin: the support is LIVE "
         r"(a detection associated with it delivered within 1~s). Association threshold $\tau=3^\circ$ (second line: $8^\circ$; the blind-track twin has no reprojection threshold). The twin detects on the full-resolution onboard frames; the video detector sees the 720p, 500~kbps stream. "
         r"Pairs: A1 " + str(pairs["A1"]) + ", A2 " + str(pairs["A2"]) + ", A3 " + str(pairs["A3"]) + ", B1 " + str(pairs["B1"]) +
         r". Pair-weighted: pooled over all pairs; clip-EW: equal weight per clip. 500~kbps; mean [95\,\% CI] over 50 replicates.}",
         r"\label{tab:common-gt-task}", r"\begin{tabular}{llcccccc}", r"\toprule",
         r"Channel & Stream & A1 & A2 & A3 & B1 & Pair-weighted (4 clips) & Clip-EW (4 clips) \\", r"\midrule"]
    for cond in CONDS:
        for s in streams:
            if s == "ref720" and cond != "lossless":
                continue
            L.append(f"{cond} & {LAB[s]} & " + " & ".join(cell(s, 3.0, cond, "rate_" + c) for c in CLIPS) + " & " +
                     cell(s, 3.0, cond, "pairW_ALL4") + " & " + cell(s, 3.0, cond, "clipEW_ALL4") + r" \\")
            if s == "twin_B":          # blind identity: no reprojection threshold
                continue
            L.append(r" & \quad $\tau=8^\circ$ & " + " & ".join(cell(s, 8.0, cond, "rate_" + c) for c in CLIPS) + " & " +
                     cell(s, 8.0, cond, "pairW_ALL4") + " & " + cell(s, 8.0, cond, "clipEW_ALL4") + r" \\")
        if cond != list(CONDS)[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (T / "t_videoW_gt_task.tex").write_text("\n".join(L).replace("dense_G", r"dense\_G") + "\n", encoding="utf-8")
    for cond in CONDS:
        for s in streams:
            for tau in TAUS:
                print(f"{cond:8s} {s:8s} tau={tau:.0f}", " | ".join(f"{k}: {cell(s, tau, cond, k)}" for k in
                                                                     ["rate_" + c for c in CLIPS] + ["pairW_ALL4", "clipEW_ALL4", "pairW_A1B1"]))


if __name__ == "__main__":
    main()
