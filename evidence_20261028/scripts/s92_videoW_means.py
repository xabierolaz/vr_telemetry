# -*- coding: utf-8 -*-
"""S92 - agent V3 (REVB-01, REVC-01, REVD-01): pooled means over the 4 clips, weighted by reference-positive instants.

Inputs (read only): local_data/evidence_20261028/V/{A1,A2,A3,B1}/mc_<config>_<kbps>.jsonl (s22 rows; the folder
V/_discarded_v1_hdr_at_frame0 is NOT read), V/twin_rollouts_G.jsonl (s26, twin dense_G, reference rows only),
tables/t_video2_all.csv (cross-check of the equal-weight means against s24).

Pooling (per Monte Carlo replicate, then a t interval over replicates):
  Rollout mc of clip c uses seed s20.seed_of(c, p, T_B, mc); the realisations of different clips are independent, so
  replicate m = {rollout m of every clip} is one draw of the pooled statistic. For each replicate:
    EW  = mean over clips (equal weight; the s24/s27 "ALL" statistic)
    PW  = sum_c n_pos_c x_cm / sum_c n_pos_c (weight = reference-positive instants: 112/30/7/190).
          For the task (recall) this is the pooled hit rate over all reference-positive instants.
    A1B1_EW, A1B1_PW = the same over the two informative clips (A1, B1) only.
  Mean over the 50 replicates and 95 % t interval (channel variability only; clip and encoder are fixed).
  For the per-instant freshness metrics (frozen, stale without cue) every clip has the same number of instants
  (600 frames, 200 sampled instants), so EW is already the per-instant pooled mean; PW is reported in the CSV only.
  Lossless rows (p = 0): one deterministic rollout, no interval.

Outputs: tables/t_videoW_means.csv (long: every metric x weighting), tables/t_videoW_means.tex (compact table).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID  # noqa: E402
from s20_select_clips import VDIR  # noqa: E402

T = EVID / "tables"
CLIPS = ("A1", "A2", "A3", "B1")
INFO = ("A1", "B1")
CFGS = ("h264", "h265", "h264ir", "h264fec")
CFG_LAB = {"h264": "H.264 (GOP 1 s)", "h265": "H.265 (GOP 1 s)", "h264ir": "H.264 intra-refresh", "h264fec": "H.264 + RS-FEC",
           "twin_contract": "Twin contract, dense_G (ref.)", "twin_hold": "Twin hold-last, dense_G (ref.)"}
CCAL = (0.0579, 2.3919)
C1 = (0.15, 1.0286)
COND = {"Ccal": CCAL, "C1": C1}
MET = ["recall_fresh_pct", "recall_disp_pct", "frozen_pct", "stale_new_pct", "corrupt30_pct", "stale_int_pct", "slice_loss_pct",
       "pkt_loss_realised"]


def tci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def load_video(base=VDIR, pattern="mc_{cfg}_{kbps}.jsonl", kbps_list=(250, 500, 1000), clips=CLIPS, cfgs=CFGS):
    rows = []
    for c in clips:
        for cfg in cfgs:
            for k in kbps_list:
                f = base / c / pattern.format(cfg=cfg, kbps=k)
                if not f.exists():
                    continue
                for l in f.read_text(encoding="utf-8").splitlines():
                    try:
                        r = json.loads(l)
                    except json.JSONDecodeError:
                        continue
                    r.pop("age_samp", None); r.pop("hit_disp_pos", None)
                    rows.append(r)
    V = pd.DataFrame(rows)
    V["p"] = V["p"].round(4); V["tb"] = V["tb"].round(4)
    keys = ["clip", "config", "kbps", "p", "tb", "mc"] + (["p_good"] if "p_good" in V else [])
    return V.drop_duplicates(subset=keys)


def npos_of(V):
    n = V.groupby("clip").n_pos.first().to_dict()
    assert n == {"A1": 112, "A2": 30, "A3": 7, "B1": 190}, n
    return n


def pooled(g, metric, npos, clips):
    """g: rows of one (config, kbps, condition) for several clips. Returns dict weighting -> (mean, lo, hi, n_rep)."""
    P = g[g["clip"].isin(clips)].pivot_table(index="mc", columns="clip", values=metric, aggfunc="first")
    P = P.dropna()            # replicates present in every clip
    P = P[[c for c in clips if c in P.columns]]
    if P.shape[1] != len(clips) or len(P) == 0:
        return {}
    w = np.array([npos[c] for c in P.columns], float)
    ew = P.mean(axis=1).values
    pw = (P.values * w).sum(1) / w.sum()
    return {"EW": (*tci(ew), len(P)), "PW": (*tci(pw), len(P))}


def summarise(V, cond_map, kbps_list, twin=None):
    npos = npos_of(V)
    out = []
    for cname, (p, tb) in cond_map.items():
        for kbps in kbps_list:
            for cfg in CFGS:
                g = V[(V.config == cfg) & (V.kbps == kbps) & (V.p == p) & (V.tb == tb)]
                g0 = V[(V.config == cfg) & (V.kbps == kbps) & (V.p == 0)]
                for m in MET:
                    for subset, cl in (("ALL4", CLIPS), ("A1B1", INFO)):
                        res = pooled(g, m, npos, cl)
                        res0 = pooled(g0, m, npos, cl)
                        for wt in ("EW", "PW"):
                            if wt not in res:
                                continue
                            mu, lo, hi, n = res[wt]
                            out.append({"condition": cname, "kbps": kbps, "stream": cfg, "metric": m, "clips": subset, "weight": wt,
                                        "mean": mu, "lo": lo, "hi": hi, "n_rep": n,
                                        "lossless": res0[wt][0] if wt in res0 else np.nan})
            if twin is not None and kbps == 500:
                for tm, sname in (("live_pos_pct", "twin_contract"), ("inst_none_live_pct", "twin_hold")):
                    g = twin[(twin.p == p) & (twin.tb == tb)]
                    g0 = twin[twin.p == 0]
                    for subset, cl in (("ALL4", CLIPS), ("A1B1", INFO)):
                        res = pooled(g, tm, npos, cl); res0 = pooled(g0, tm, npos, cl)
                        for wt in ("EW", "PW"):
                            mu, lo, hi, n = res[wt]
                            out.append({"condition": cname, "kbps": 500, "stream": sname, "metric": tm, "clips": subset, "weight": wt,
                                        "mean": mu, "lo": lo, "hi": hi, "n_rep": n, "lossless": res0[wt][0]})
    return pd.DataFrame(out)


def load_twin():
    tw = [json.loads(l) for l in open(VDIR / "twin_rollouts_G.jsonl", encoding="utf-8") if l.strip()]
    W = pd.DataFrame(tw)
    W = W[W.feed == "dense_G"] if "feed" in W else W
    W["p"] = W["p"].round(4); W["tb"] = W["tb"].round(4)
    return W.drop_duplicates(subset=["clip", "p", "tb", "mc"])


def cross_check(S):
    """EW means must equal the ALL rows of s24 (t_video2_all.csv) to rounding."""
    A = pd.read_csv(T / "t_video2_all.csv")
    A = A[A["clip"].str.startswith("ALL(")]
    bad = []
    for _, r in S[(S["clips"] == "ALL4") & (S["weight"] == "EW") & S["stream"].isin(CFGS)].iterrows():
        p, tb = COND[r.condition]
        q = A[(A.config == r.stream) & (A.kbps == r.kbps) & (A.p.round(4) == p) & (A.T_B_s.round(4) == tb)]
        if len(q) and r.metric in q and abs(q[r.metric].iloc[0] - r["mean"]) > 1e-6:
            bad.append((r.condition, r.kbps, r.stream, r.metric, q[r.metric].iloc[0], r["mean"]))
    return bad


def fmt(mu, lo, hi, d=1):
    if np.isnan(mu):
        return "--"
    if np.isnan(lo):
        return f"{mu:.{d}f}"
    return f"{mu:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def cell(S, cond, kbps, stream, metric, clips, wt, what="ci"):
    q = S[(S.condition == cond) & (S.kbps == kbps) & (S.stream == stream) & (S.metric == metric) & (S.clips == clips) & (S.weight == wt)]
    if not len(q):
        return "--"
    r = q.iloc[0]
    return f"{r.lossless:.1f}" if what == "lossless" else fmt(r["mean"], r.lo, r.hi)


def tex_means(S, path):
    L = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Video task and freshness pooled over clips, 500~kbps. Task = fresh detection (IoU $\ge 0.25$, picture age $\le 1$~s) "
         r"over reference-positive instants. EW: equal weight per clip; PW: weighted by reference-positive instants "
         r"($n_\mathrm{pos}=112/30/7/190$ for A1/A2/A3/B1), i.e.\ the pooled hit rate. A1+B1: the two informative clips (PW). "
         r"Freshness shares are per instant; every clip has the same number of instants, so EW is the per-instant pooled share. "
         r"Mean [95\,\% CI] over 50 Monte Carlo replicates (one rollout per clip per replicate); the interval covers channel variability "
         r"only. Twin rows (dense\_G feed, s26) are given for reference.}",
         r"\label{tab:video-weighted-means}",
         r"\begin{tabular}{llcccccc}", r"\toprule",
         r" & & \multicolumn{4}{c}{Task (\%)} & Frozen (\%) & Stale w/o cue (\%) \\ \cmidrule(lr){3-6}",
         r"Channel & Stream & Lossless PW & EW (4 clips) & PW (4 clips) & PW (A1+B1) & EW (4 clips) & EW (4 clips) \\", r"\midrule"]
    for cond in ("Ccal", "C1"):
        for s in CFGS + ("twin_contract", "twin_hold"):
            if s == "twin_hold":
                tm = "inst_none_live_pct"
                L.append(f"{cond} & {CFG_LAB[s]} & -- & -- & -- & -- & -- & {cell(S, cond, 500, s, tm, 'ALL4', 'EW')} \\\\")
                continue
            tm = "live_pos_pct" if s == "twin_contract" else "recall_fresh_pct"
            fr = "--" if s.startswith("twin") else cell(S, cond, 500, s, "frozen_pct", "ALL4", "EW")
            stl = r"0 (design)" if s.startswith("twin") else cell(S, cond, 500, s, "stale_new_pct", "ALL4", "EW")
            L.append(f"{cond} & {CFG_LAB[s]} & {cell(S, cond, 500, s, tm, 'ALL4', 'PW', 'lossless')} & {cell(S, cond, 500, s, tm, 'ALL4', 'EW')} & "
                     f"{cell(S, cond, 500, s, tm, 'ALL4', 'PW')} & {cell(S, cond, 500, s, tm, 'A1B1', 'PW')} & {fr} & {stl} \\\\")
        if cond == "Ccal":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(L).replace("_G (ref.)", r"\_G (ref.)") + "\n", encoding="utf-8")


def main():
    V = load_video(kbps_list=(500,))
    S = summarise(V, COND, (500,), twin=load_twin())
    bad = cross_check(S)
    print("cross-check vs t_video2_all ALL rows (EW):", "OK" if not bad else bad[:10])
    S.round(4).to_csv(T / "t_videoW_means.csv", index=False)
    tex_means(S, T / "t_videoW_means.tex")
    show = S[(S.kbps == 500) & S.metric.isin(["recall_fresh_pct", "live_pos_pct", "frozen_pct", "stale_new_pct", "inst_none_live_pct"])]
    for (cond, st, m), g in show.groupby(["condition", "stream", "metric"], sort=False):
        print(cond, st, m, " | ".join(f"{r.clips}-{r.weight}: {fmt(r['mean'], r.lo, r.hi)} (L {r.lossless:.1f})" for _, r in g.iterrows()))


if __name__ == "__main__":
    main()
