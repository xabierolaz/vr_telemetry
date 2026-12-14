# -*- coding: utf-8 -*-
"""S88 (agent T4) - The twin in the four video windows with BLIND TRACK IDENTITY (variant of s26; REVB-02, REVD-02).

Same clips, query instants (t_frame[0::3], 200 per clip), clock alignment (s26.to_video_clock, unmodified: every
dense_G time relabelled to the video/channel clock), channel realisations (s20.channel / s20.seed_of: the SAME
realisation per (clip, p, T_B, mc) as the video rollouts of s22 and the twin of s23/s26) and policies (contract R=1 and
hold-last) as s26. The only change is the feed/identity: the blind tracks of s83 (every gated primary detection, blind
on-board 35 m consolidation, ground frustum on the held track position with the held pose; ground truth only to
score). A support is represented by the freshest of its tracks (s83.support_view); the reference ('in FoV') is the
true frustum of the surveyed support on the synced pose.
Decomposition (new): every rollout is paired with the lossless run of the same clip (p = 0, deterministic).
  * a stale (instant, support) pair - in the true FoV, discovered, no detection delivered within tau_s = 1 s - is
    LINK-caused if the lossless run has that support fresh at that instant, DETECTOR-caused otherwise;
  * an instant with no in-FoV discovered support confirmed live ('stale display' of the twin, s26 inst_none_live: shown
    with a cue by the contract, shown as live by hold-last) is LINK-caused if the lossless run confirms some in-FoV
    support live at that instant, DETECTOR-caused otherwise.
  Shares are given over s26's denominator (instants with >= 1 discovered support in the true FoV) and over all 200
  query instants, the denominator of the video's stale-display share (REVD-02).
Usage: PY s88_twinB_window.py [--p ...] [--tb ...] [--mc 50] [--workers 4]   (defaults: s26 grid + Ccal + traces + M_20_1)
Output: local_data/evidence_20261028/V/twin_rollouts_B.jsonl (resumable); tables/t_twinB_video_window.csv/.tex,
        t_twinB_meta_window.json (from --tables, run after the rollouts)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s20_select_clips import P_GRID, TB_GRID, VDIR, channel, load_clips, seed_of  # noqa: E402

TAU_S = 1.0
OUT = VDIR / "twin_rollouts_B.jsonl"
EXTRA = [(0.0579, 2.3919), (-1.0, 0.0), (-2.0, 0.0), (0.2463, 3.9614)]     # Ccal, trace aligned/shifted, M_20_1 (as s26 runs)


def ground(tl, c1, PS, visv):
    """Per tick: support-level last delivered time, discovered flag and ground-frustum flag (contract)."""
    t = tl["t"]; n = len(t); T = tl["n_tr"]; F = tl["Ftr"]; VER = tl["VER"]
    ls = np.full(T, -np.inf); ev = np.zeros(T, bool); hv = np.full(T, -1, int); lpt = 0
    LS = np.zeros((n, T)); EV = np.zeros((n, T), bool); HV = np.zeros((n, T), int); LPT = np.zeros(n, int)
    for s in range(n):
        if not PS[s].all():
            lpt = s
        hit = F[s] & (not c1[s])
        ls = np.where(hit, t[s], ls); ev |= hit; hv = np.where(hit, VER[s], hv)
        LS[s] = ls; EV[s] = ev; HV[s] = hv; LPT[s] = lpt
    P = len(tl["sup_set"])
    LSs = np.full((n, P), -np.inf); EVs = np.zeros((n, P), bool); VGs = np.zeros((n, P), bool)
    for k, js in enumerate(tl["sup_set"]):
        if not js:
            continue
        L = LS[:, js]; ix = np.argmax(L, 1)
        LSs[:, k] = L[np.arange(n), ix]; EVs[:, k] = EV[:, js].any(1)
        h = HV[np.arange(n), np.array(js)[ix]]
        VGs[:, k] = (h >= 0) & visv[LPT, np.maximum(h, 0)]
    return LSs, EVs, VGs


def query(tl, LSs, EVs, VGs, t_q):
    t = tl["t"]; n = len(t)
    sq = np.clip(np.searchsorted(t, t_q, side="right") - 1, 0, n - 1)
    age = t_q[:, None] - LSs[sq]
    vin = tl["V"][sq]; disc = EVs[sq]; vgs = VGs[sq]
    return dict(sq=sq, age=age, vin=vin, disc=disc, vgs=vgs, live=age <= TAU_S, m=vin & disc)


def run(tl, clip, flight, t_q, pos, p, tb, mc, Q0, visv):
    t = tl["t"]
    ch = channel(clip, flight, p, tb, mc)
    c1 = ch.lost(t); PS = ch.lost(tl["pose_t"])
    LSs, EVs, VGs = ground(tl, c1, PS, visv)
    Q = query(tl, LSs, EVs, VGs, t_q)
    live, vin, m, vgs = Q["live"], Q["vin"], Q["m"], Q["vgs"]
    stale = m & ~live
    live0 = Q0["live"] & Q0["m"]                                   # lossless: in FoV, discovered and fresh
    st_link = stale & live0; st_det = stale & ~live0
    anym = m.any(1); none_live = anym & ~(m & live).any(1)
    nl_link = none_live & live0.any(1); nl_det = none_live & ~live0.any(1)
    nQ = len(t_q); nm = max(1, int(anym.sum())); ms = max(1, int(m.sum()))
    rec = {"clip": clip, "p": p, "tb": tb, "mc": mc, "seed": seed_of(clip, p, tb, mc), "feed": "blind_tracks",
           "clock_shift_s": round(float(tl["clock_shift_s"]), 6),
           "obs_loss_window": round(float(c1[(t >= t_q[0]) & (t <= t_q[-1])].mean()), 4),
           "n_pos": int(len(pos)),
           "live_pos_pct": round(100 * float((live & vin)[pos].any(1).mean()), 2) if len(pos) else None,
           "n_infov_pairs": int(m.sum()), "n_inst_with_infov_disc": int(anym.sum()),
           "live_ent_pct": round(100 * float((m & live).sum() / ms), 2),
           "stale_ent_pct": round(100 * float(stale.sum() / ms), 2),
           "stale_ent_link_pct": round(100 * float(st_link.sum() / ms), 2), "stale_ent_det_pct": round(100 * float(st_det.sum() / ms), 2),
           "inst_none_live_pct": round(100 * float(none_live.sum() / nm), 2) if anym.any() else None,
           "inst_none_live_link_pct": round(100 * float(nl_link.sum() / nm), 2) if anym.any() else None,
           "inst_none_live_det_pct": round(100 * float(nl_det.sum() / nm), 2) if anym.any() else None,
           "inst_none_live_all_pct": round(100 * float(none_live.sum() / nQ), 2),
           "inst_none_live_link_all_pct": round(100 * float(nl_link.sum() / nQ), 2),
           "inst_none_live_det_all_pct": round(100 * float(nl_det.sum() / nQ), 2),
           "contract_unwarned_stale_pct_of_stale": round(100 * float((stale & ~vgs).sum() / stale.sum()), 2) if stale.sum() else None,
           "contract_unwarned_stale_ent_pct": round(100 * float((stale & ~vgs).sum() / ms), 2),
           "contract_unwarned_stale_link_ent_pct": round(100 * float((st_link & ~vgs).sum() / ms), 2),
           "holdlast_unwarned_stale_ent_pct": round(100 * float(stale.sum() / ms), 2)}
    # stale episodes on the 5 Hz clock inside the window (s26 logic), warned = in the ground frustum (contract)
    win = (t >= t_q[0]) & (t <= t_q[-1])
    sf = tl["V"] & EVs & ((t[:, None] - LSs) > TAU_S)
    warn = sf & VGs
    ttw = []; n_ep = 0
    n, P = sf.shape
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
    return rec


def job(args):
    import s26_twin_window_G as S26
    import s83_twinB_core as B
    c, conds, mc_n, done = args
    TL, _ = B.load_blind("dt0", log=lambda *a: None)
    TLd = {x["fid"]: x for x in TL}
    tl, delta, n_chk = S26.to_video_clock(TLd[c["flight"]], c)
    visv = B.vis_versions(tl, 4.0)
    d = VDIR / c["clip"]
    t_q = np.load(d / "t_frame.npy")[::3]
    ref_box = json.loads((d / "ref_boxes.json").read_text())
    pos = np.array([si for si, b in enumerate(ref_box) if b is not None], int)
    n = len(tl["t"])
    LS0, EV0, VG0 = ground(tl, np.zeros(n, bool), np.zeros(tl["pose_t"].shape, bool), visv)
    Q0 = query(tl, LS0, EV0, VG0, t_q)
    out = []
    for p, tb in conds:
        for mc in range(1 if p == 0 else mc_n):
            if (c["clip"], round(p, 4), round(tb, 4), mc) in done:
                continue
            out.append(run(tl, c["clip"], c["flight"], t_q, pos, p, tb, mc, Q0, visv))
    return c["clip"], delta, n_chk, out


def rollouts(a):
    done = set()
    if OUT.exists():
        for l in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(l); done.add((r["clip"], round(r["p"], 4), round(r["tb"], 4), r["mc"]))
    conds = [(0.0, 0.0)]
    for p in a.p:
        for tb in a.tb:
            conds.append((p, tb))
    conds += EXTRA
    clips = load_clips()
    with ProcessPoolExecutor(max_workers=min(a.workers, 6, len(clips))) as ex, OUT.open("a", encoding="utf-8") as fo:
        for clip, delta, n_chk, recs in ex.map(job, [(c, conds, a.mc, done) for c in clips]):
            for r in recs:
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{clip}: clock shift {delta:+.4f} s; {n_chk} tick/frame coincidences; {len(recs)} rollouts", flush=True)


def tables():
    import pandas as pd
    from scipy import stats as st
    import s83_twinB_core as B
    t0 = time.time()
    df = pd.DataFrame([json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines()])
    df["p"] = df.p.round(4); df["tb"] = df.tb.round(4)
    vid = pd.read_csv(B.TABLES / "t_video2_all_G.csv")
    vid["p"] = vid.p.round(4); vid["T_B_s"] = vid.T_B_s.round(4)
    clips = ["A1", "A2", "A3", "B1"]
    COND = {"Ccal": (0.0579, 2.3919), "C1": (0.15, 1.0286), "Lossless": (0.0, 0.0), "Trace_shift": (-2.0, 0.0), "M_20_1": (0.2463, 3.9614)}
    KEYS = ["live_pos_pct", "inst_none_live_pct", "inst_none_live_link_pct", "inst_none_live_det_pct", "inst_none_live_all_pct",
            "inst_none_live_link_all_pct", "inst_none_live_det_all_pct", "stale_ent_pct", "stale_ent_link_pct", "stale_ent_det_pct",
            "contract_unwarned_stale_ent_pct", "contract_unwarned_stale_link_ent_pct", "warned_ep_pct", "ttw_mean_s", "obs_loss_window"]
    rows = []

    def mci(x):
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        if len(x) == 0:
            return np.nan, np.nan
        if len(x) == 1:
            return float(x[0]), 0.0
        return float(x.mean()), float(st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    for cn, (p, tb) in COND.items():
        per = {}
        for c in clips:
            s = df[(df["clip"] == c) & (df.p == round(p, 4)) & (df.tb == round(tb, 4))]
            row = {"condition": cn, "p": p, "T_B_s": tb, "clip": c, "n_mc": len(s)}
            for k in KEYS:
                m, hw = mci(s[k])
                row[k] = round(m, 3) if np.isfinite(m) else ""; row[k + "_hw"] = round(hw, 3) if np.isfinite(hw) else ""
            for cfg_, nm in (("h264", "video_h264"), ("h265", "video_h265")):
                v = vid[(vid["clip"] == c) & (vid.config == cfg_) & (vid.kbps == 500) & ((vid.p - p).abs() < 6e-4) & ((vid.T_B_s - tb).abs() < 6e-4)]
                if len(v):
                    row[nm + "_stale_pct"] = round(float(v.stale_new_pct.iloc[0]), 3)
                    row[nm + "_task_pct"] = round(float(v.recall_fresh_pct.iloc[0]), 3)
                    row["denseG_inst_none_live_pct"] = round(float(v.twin_inst_none_live_pct.iloc[0]), 3)
                    row["denseG_live_pos_pct"] = round(float(v.twin_live_pos_pct.iloc[0]), 3)
            rows.append(row); per[c] = row
        allr = {"condition": cn, "p": p, "T_B_s": tb, "clip": "ALL (equal weight)", "n_mc": ""}
        for k in KEYS + ["video_h264_stale_pct", "video_h265_stale_pct", "video_h264_task_pct", "video_h265_task_pct",
                         "denseG_inst_none_live_pct", "denseG_live_pos_pct"]:
            vals = [per[c].get(k, "") for c in clips]
            hws = [per[c].get(k + "_hw", 0) or 0 for c in clips]
            ok = [i for i, v in enumerate(vals) if v != "" and np.isfinite(float(v))]
            if not ok:
                continue
            allr[k] = round(float(np.mean([float(vals[i]) for i in ok])), 3)
            if k in KEYS:
                allr[k + "_hw"] = round(float(math.sqrt(sum(float(hws[i]) ** 2 for i in ok)) / len(ok)), 3)
        rows.append(allr)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (B.TABLES / "t_twinB_video_window.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    def cell(r, k, nd=1):
        v = r.get(k, "")
        if v == "" or not np.isfinite(float(v)):
            return "--"
        hw = r.get(k + "_hw", "")
        return f"{float(v):.{nd}f}" + (f" [{float(v) - float(hw):.{nd}f}, {float(v) + float(hw):.{nd}f}]" if hw not in ("", 0, 0.0) and float(hw) > 0.05 else "")
    L = [r"% generated by evidence_20261028/scripts/s88_twinB_window.py (blind track identity; same channel realisation as the video)",
         r"\begin{tabular}{@{}llrrrrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Video, 500 kbps} & \multicolumn{3}{c}{Twin: no in-FoV support live, \% of 200 instants} & "
         r"\multicolumn{3}{c}{Twin: idem, \% of instants with a discovered in-FoV support} & Contract & Task \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Link & Clip & H.264 stale & H.265 stale & Total & Link & Detector & Total & Link & Detector & unwarned stale & live in FoV \\",
         r" & & (\%) & (\%) & & & & & & & (\% pairs) & (\%) \\", r"\midrule"]
    for cn in ("Ccal", "C1"):
        first = True
        for r in [x for x in rows if x["condition"] == cn]:
            L.append(f"{cn if first else ''} & {r['clip'].split(' ')[0]} & {cell(r, 'video_h264_stale_pct')} & {cell(r, 'video_h265_stale_pct')} & "
                     f"{cell(r, 'inst_none_live_all_pct')} & {cell(r, 'inst_none_live_link_all_pct')} & {cell(r, 'inst_none_live_det_all_pct')} & "
                     f"{cell(r, 'inst_none_live_pct')} & {cell(r, 'inst_none_live_link_pct')} & {cell(r, 'inst_none_live_det_pct')} & "
                     f"{cell(r, 'contract_unwarned_stale_ent_pct')} & {cell(r, 'live_pos_pct')} \\\\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (B.TABLES / "t_twinB_video_window.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = {"script": "s88_twinB_window.py", "agent": "T4", "output": str(OUT), "n_rollouts": int(len(df)),
            "conditions": {k: v for k, v in COND.items()}, "seed_rule": "s20.seed_of(clip, p, T_B, mc) (as s22/s23/s26)",
            "inputs_sha256": {"T4/tracks_dt0.pkl": B.sha(B.T4 / "tracks_dt0.pkl"), "V/twin_rollouts_B.jsonl": B.sha(OUT),
                              "tables/t_video2_all_G.csv": B.sha(B.TABLES / "t_video2_all_G.csv")},
            "runtime_tables_s": round(time.time() - t0, 1)}
    (B.TABLES / "t_twinB_meta_window.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print("tables written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, nargs="+", default=list(P_GRID))
    ap.add_argument("--tb", type=float, nargs="+", default=list(TB_GRID))
    ap.add_argument("--mc", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tables", action="store_true", help="only build the tables from the rollouts file")
    a = ap.parse_args()
    if not a.tables:
        rollouts(a)
    tables()


if __name__ == "__main__":
    main()
