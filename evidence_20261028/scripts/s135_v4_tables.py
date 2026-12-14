# -*- coding: utf-8 -*-
"""S135 (agent V4) - Tables, intervals, paired differences, gap decomposition and checks of the matched common task.

Usage (from evidence_20261028/scripts):  PY s135_v4_tables.py [--B 2000]
Input: V4/score/score_<clip>.pkl (s134). Outputs: tables/t_v4_*.csv, t_v4_*.tex, t_v4_matched_checks.json (+ t_v4_*_checks.json).
Weighting (declared in every table): POOLED over pairs (instants for instant metrics) of the clip set ('pair-weighted');
'clip-EW' = mean over clips of the per-clip ratio, given for recall.
Intervals:
  chan  : 95 % t interval over the 50 channel replicates of the pooled statistic (channel variability only; lossless rows
          have one deterministic replicate and no channel interval);
  clip  : two-stage percentile bootstrap (B draws, seed 135135): clips resampled with replacement AND the 50 replicates
          resampled with replacement (the same replicates for every clip of a draw, CRN kept); statistic recomputed from
          the pooled sums of the draw; differences twin - video use the SAME draw for both arms;
  flight: same, with flights as clusters (3 flights in the neutral set: indicative only).
Metrics: recall = tp/pairs; precision = (tp + ov)/shown; F1 = 2PR/(P+R); net = (tp - fa)/pairs; fa_inst = instants
with >= 1 false item / instants; fa_per_inst = false items per instant; staleness as in s134.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s131_v4_lib as L  # noqa: E402

T = L.TABLES
SEED = 135135
KEYS = ["stream", "det", "rate", "variant", "cond", "ident", "mem"]
COLS = ["pairs", "tp", "ov", "fa", "dup", "n", "inst_fa", "n_inst", "disp_stale", "m_pairs", "stale_pairs", "stale_pairs_link",
        "n_anym", "n_none_live", "n_none_live_link", "qt_n", "qt_twin_nl", "qt_twin_nl_link", "qt_vid_stale_disp", "qt_vid_nl",
        "qt_vid_nl_link", "qa_n", "qa_vid_stale_disp"]


def _r(a, b, s=100.0):
    return s * a / b if b > 0 else np.nan


METRICS = {
    "recall": lambda c: _r(c["tp"], c["pairs"]),
    "precision": lambda c: _r(c["tp"] + c["ov"], c["n"]),
    "F1": lambda c: (lambda R, P: 2 * R * P / (R + P) if (R + P) > 0 else 0.0)(_r(c["tp"], c["pairs"]), _r(c["tp"] + c["ov"], c["n"]) if c["n"] > 0 else 0.0),
    "net": lambda c: _r(c["tp"] - c["fa"], c["pairs"]),
    "fa_inst": lambda c: _r(c["inst_fa"], c["n_inst"]),
    "fa_per_inst": lambda c: _r(c["fa"], c["n_inst"], 1.0),
    "dup_per_inst": lambda c: _r(c["dup"], c["n_inst"], 1.0),
    "stale_ent": lambda c: _r(c["stale_pairs"], c["m_pairs"]),
    "stale_ent_link": lambda c: _r(c["stale_pairs_link"], c["m_pairs"]),
    "none_live": lambda c: _r(c["n_none_live"], c["n_anym"]),
    "none_live_link": lambda c: _r(c["n_none_live_link"], c["n_anym"]),
    "none_live_all": lambda c: _r(c["n_none_live"], c["n_inst"]),
    "disp_stale_all": lambda c: _r(c["disp_stale"], c["n_inst"]),
    "qt_twin_nl": lambda c: _r(c["qt_twin_nl"], c["qt_n"]),
    "qt_twin_nl_link": lambda c: _r(c["qt_twin_nl_link"], c["qt_n"]),
    "qt_vid_disp": lambda c: _r(c["qt_vid_stale_disp"], c["qt_n"]),
    "qt_vid_nl": lambda c: _r(c["qt_vid_nl"], c["qt_n"]),
    "qt_vid_nl_link": lambda c: _r(c["qt_vid_nl_link"], c["qt_n"]),
    "qa_vid_disp": lambda c: _r(c["qa_vid_stale_disp"], c["qa_n"]),
    "d_twinnl_viddisp": lambda c: _r(c["qt_twin_nl"] - c["qt_vid_stale_disp"], c["qt_n"]),
    "d_twinnllink_viddisp": lambda c: _r(c["qt_twin_nl_link"] - c["qt_vid_stale_disp"], c["qt_n"]),
    "d_twinnl_vidnl": lambda c: _r(c["qt_twin_nl"] - c["qt_vid_nl"], c["qt_n"]),
    "d_twinnllink_vidnllink": lambda c: _r(c["qt_twin_nl_link"] - c["qt_vid_nl_link"], c["qt_n"]),
}


def tci(v):
    from scipy import stats
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    m = float(v.mean())
    if len(v) < 2 or np.allclose(v, v[0]):
        return m, np.nan, np.nan
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return m, m - h, m + h


class Cube:
    """Summed columns of one selection as arrays (R replicates, K clusters)."""

    def __init__(self, D, clusters="clip"):
        cols = [c for c in COLS if c in D.columns]
        g = D.groupby(["mc", clusters])[cols].sum(min_count=1).fillna(0.0)
        self.reps = sorted(D.mc.unique()); self.cl = sorted(D[clusters].unique())
        idx = pd.MultiIndex.from_product([self.reps, self.cl], names=["mc", clusters])
        g = g.reindex(idx, fill_value=0.0)
        self.A = {c: g[c].values.reshape(len(self.reps), len(self.cl)) for c in cols}
        for c in COLS:
            self.A.setdefault(c, np.zeros((len(self.reps), len(self.cl))))

    def per_rep(self, metric):
        f = METRICS[metric]
        return np.array([f({c: a[r].sum() for c, a in self.A.items()}) for r in range(len(self.reps))])

    def point(self, metric):
        return METRICS[metric]({c: a.sum() for c, a in self.A.items()})

    def per_cluster(self, metric):
        f = METRICS[metric]
        return {k: f({c: a[:, j].sum() for c, a in self.A.items()}) for j, k in enumerate(self.cl)}

    def boot_sums(self, WR, WC):
        return {c: np.einsum("br,rk,bk->b", WR, a, WC) for c, a in self.A.items()}


def weights(R, K, B, seed):
    rng = np.random.default_rng(seed)
    WC = rng.multinomial(K, np.full(K, 1.0 / K), size=B).astype(float)
    WR = rng.multinomial(R, np.full(R, 1.0 / R), size=B).astype(float) if R > 1 else np.ones((B, 1))
    return WR, WC


def boot_metric(S, metric):
    f = METRICS[metric]
    n = len(next(iter(S.values())))
    return np.array([f({c: v[b] for c, v in S.items()}) for b in range(n)])


def pct(x):
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return np.nan, np.nan
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def fmt(m, lo=np.nan, hi=np.nan, nd=1):
    if not np.isfinite(m):
        return "--"
    s = f"{m:.{nd}f}"
    if np.isfinite(lo):
        s += f" [{lo:.{nd}f}; {hi:.{nd}f}]"
    return s


class Agg:
    def __init__(self, D, B):
        self.D = D; self.B = B
        self.g = {k: v for k, v in D.groupby(KEYS)}
        self._w = {}

    def sel(self, **kw):
        key = tuple(kw.get(k) for k in KEYS)
        return self.g.get(key)

    def W(self, R, K, tag):
        k = (R, K, tag)
        if k not in self._w:
            self._w[k] = weights(R, K, self.B, SEED + {"clip": 1, "flight": 2}.get(tag, 3))
        return self._w[k]

    def stat(self, sel, metric, clusters="clip"):
        if sel is None or not len(sel):
            return None
        C = Cube(sel, "clip")
        pr = C.per_rep(metric)
        m, lo, hi = tci(pr)
        out = {"mean": float(np.nanmean(pr)), "chan_lo": lo, "chan_hi": hi, "n_rep": len(C.reps), "n_clips": len(C.cl),
               "pairs": int(C.A["pairs"].sum() / len(C.reps))}
        for cl in ("clip", "flight"):
            Cc = C if cl == "clip" else Cube(sel, cl)
            if len(Cc.cl) < 2:
                out[f"{cl}_lo"] = out[f"{cl}_hi"] = np.nan; continue
            WR, WC = self.W(len(Cc.reps), len(Cc.cl), cl)
            out[f"{cl}_lo"], out[f"{cl}_hi"] = pct(boot_metric(Cc.boot_sums(WR, WC), metric))
        pc = C.per_cluster(metric)
        out["clipEW"] = float(np.nanmean(list(pc.values())))
        return out

    def diff(self, selA, selB, metric):
        """A - B, paired by (clip, mc); B may be a lossless single replicate (broadcast)."""
        if selA is None or selB is None:
            return None
        out = {}
        CA, CB = Cube(selA, "clip"), Cube(selB, "clip")
        assert CA.cl == CB.cl, (CA.cl, CB.cl)
        a, b = CA.per_rep(metric), CB.per_rep(metric)
        if len(b) == 1 and len(a) > 1:
            b = np.repeat(b, len(a))
        if len(a) == 1 and len(b) > 1:
            a = np.repeat(a, len(b))
        m, lo, hi = tci(a - b)
        out.update(mean=float(np.nanmean(a - b)), chan_lo=lo, chan_hi=hi, A=float(np.nanmean(a)), B=float(np.nanmean(b)))
        for cl in ("clip", "flight"):
            CA_, CB_ = (CA, CB) if cl == "clip" else (Cube(selA, cl), Cube(selB, cl))
            if len(CA_.cl) < 2:
                out[f"{cl}_lo"] = out[f"{cl}_hi"] = np.nan; continue
            R = max(len(CA_.reps), len(CB_.reps))
            WR, WC = self.W(R, len(CA_.cl), cl)
            wa = WR if len(CA_.reps) == R else np.ones((self.B, 1))
            wb = WR if len(CB_.reps) == R else np.ones((self.B, 1))
            da = boot_metric(CA_.boot_sums(wa, WC), metric); db = boot_metric(CB_.boot_sums(wb, WC), metric)
            out[f"{cl}_lo"], out[f"{cl}_hi"] = pct(da - db)
        pa, pb = CA.per_cluster(metric), CB.per_cluster(metric)
        out["clip_pos"] = int(sum(1 for k in pa if np.isfinite(pa[k] - pb[k]) and pa[k] - pb[k] > 0))
        out["clip_neg"] = int(sum(1 for k in pa if np.isfinite(pa[k] - pb[k]) and pa[k] - pb[k] < 0))
        return out


def cell(s, ci=("chan", "clip")):
    if s is None:
        return "--"
    t = f"{s['mean']:.1f}"
    if "chan" in ci and np.isfinite(s.get("chan_lo", np.nan)):
        t += f" [{s['chan_lo']:.1f}; {s['chan_hi']:.1f}]"
    if "clip" in ci and np.isfinite(s.get("clip_lo", np.nan)):
        t += f" \\{{{s['clip_lo']:.1f}; {s['clip_hi']:.1f}\\}}"
    return t


def tex_table(path, caption, label, header, rows, colspec):
    Lx = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\caption{" + caption + "}",
          r"\label{" + label + "}", r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        Lx.append(r"\midrule" if r == "MID" else " & ".join(r) + r" \\")
    Lx += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    txt = "% generated by evidence_20261028/scripts/s135_v4_tables.py\n" + "\n".join(Lx).replace("_", r"\_").replace(r"\_{", "_{") + "\n"
    txt = txt.replace(r"\\_", r"\_")
    path.write_text(txt.replace("%", r"\%").replace(r"\% generated", "% generated"), encoding="utf-8")


LAB = {"twin": "Twin (on board, 4K)", "h264_500": "H.264 500 kbps", "h265_500": "H.265 500 kbps", "src4k": "4K at video instants",
       "raw720": "720p uncompressed", "ref720": "720p crf-12 reference", "h264_250": "H.264 250 kbps", "h265_250": "H.265 250 kbps",
       "h264_1000": "H.264 1000 kbps", "h265_1000": "H.265 1000 kbps", "twin_T4": "Twin, published tracks (T4)"}
IDM = [("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0"), ("R8", "W1"), ("R8", "W0")]
CONDS_MAIN = ["lossless", "Ccal", "Ccell", "Ctrace_shift", "C1"]
TM = ["recall", "precision", "F1", "net", "fa_inst", "fa_per_inst"]


def main_tables(A, kind, sfx):
    rows = []
    for cond in CONDS_MAIN:
        for st in (["twin", "h264_500", "h265_500"] + (["src4k", "raw720", "ref720"] if cond == "lossless" else [])):
            for ident, mem in IDM:
                s = A.sel(stream=st, det="M", rate="5Hz", variant="main", cond=cond, ident=ident, mem=mem)
                for met in TM:
                    r = A.stat(s, met)
                    if r:
                        rows.append(dict(clipset=kind, cond=cond, stream=st, ident=ident, mem=mem, metric=met, **r))
    M = pd.DataFrame(rows); M.round(4).to_csv(T / f"t_v4_task{sfx}.csv", index=False)
    # paired differences twin - video
    drows = []
    for cond in CONDS_MAIN:
        for st in ("h264_500", "h265_500", "src4k", "raw720", "ref720"):
            if st in ("src4k", "raw720", "ref720") and cond != "lossless":
                continue
            for ident, mem in IDM:
                for met in ("recall", "precision", "F1", "net", "fa_inst"):
                    a = A.sel(stream="twin", det="M", rate="5Hz", variant="main", cond=cond, ident=ident, mem=mem)
                    b = A.sel(stream=st, det="M", rate="5Hz", variant="main", cond=cond, ident=ident, mem=mem)
                    d = A.diff(a, b, met)
                    if d:
                        drows.append(dict(clipset=kind, cond=cond, video=st, ident=ident, mem=mem, metric=met, **d))
    Dd = pd.DataFrame(drows); Dd.round(4).to_csv(T / f"t_v4_diff{sfx}.csv", index=False)
    return M, Dd


def get(M, **kw):
    q = M
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0].to_dict() if len(q) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    files = sorted((L.V4 / "score").glob("score_*.pkl"))
    D = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    for c in COLS:
        if c not in D.columns:
            D[c] = np.nan
    Dn = D[D.kind == "neutral"]; Ds = D[D.kind == "secondary"]
    An, As = Agg(Dn, a.B), Agg(Ds, a.B)
    print("neutral clips:", sorted(Dn["clip"].unique()), "secondary:", sorted(Ds["clip"].unique()), flush=True)
    Mn, Dfn = main_tables(An, "neutral", "_main")
    Ms, Dfs = main_tables(As, "secondary", "_secondary")
    print("main tables done", flush=True)

    # ---------------- per clip
    pc = []
    for cid, g in Dn.groupby("clip"):
        Ac = Agg(g, 200)
        for cond in ("lossless", "Ccal", "Ccell"):
            for st in ("twin", "h264_500", "h265_500", "src4k", "raw720", "ref720"):
                for ident, mem in IDM[:4]:
                    s = Ac.sel(stream=st, det="M", rate="5Hz", variant="main", cond=cond, ident=ident, mem=mem)
                    if s is None:
                        continue
                    C = Cube(s)
                    pc.append(dict(clip=cid, flight=g.flight.iloc[0], cond=cond, stream=st, ident=ident, mem=mem, pairs=int(C.A["pairs"].sum() / len(C.reps)),
                                   **{m: float(np.nanmean(C.per_rep(m))) for m in ("recall", "precision", "F1", "net", "fa_inst")}))
    PC = pd.DataFrame(pc); PC.round(3).to_csv(T / "t_v4_per_clip.csv", index=False)

    # ---------------- decomposition (neutral, lossless chain + link), per ident/mem
    dec = []
    for ident, mem in IDM[:4]:
        for vs in ("h264_500", "h265_500"):
            for cond in ("Ccal", "Ccell", "C1"):
                s = lambda st, cd: An.sel(stream=st, det="M", rate="5Hz", variant="main", cond=cd, ident=ident, mem=mem)  # noqa: E731
                chain = [("twin link", s("twin", cond), s("twin", "lossless")),
                         ("instants (twin ticks vs video frames, 4K)", s("twin", "lossless"), s("src4k", "lossless")),
                         ("source resolution (4K vs 720p downscale)", s("src4k", "lossless"), s("raw720", "lossless")),
                         ("reference compression (crf 12)", s("raw720", "lossless"), s("ref720", "lossless")),
                         (f"stream compression ({vs})", s("ref720", "lossless"), s(vs, "lossless")),
                         ("video link", s(vs, "lossless"), s(vs, cond)),
                         ("TOTAL twin - video", s("twin", cond), s(vs, cond))]
                for met in ("recall", "F1", "net"):
                    for nm, x, y in chain:
                        d = An.diff(x, y, met)
                        if d:
                            dec.append(dict(ident=ident, mem=mem, video=vs, cond=cond, metric=met, step=nm, **d))
    DEC = pd.DataFrame(dec); DEC.round(4).to_csv(T / "t_v4_decomp.csv", index=False)
    print("decomposition done", flush=True)

    # ---------------- bridge: published asymmetric comparison -> matched (neutral and secondary)
    br = []
    for kind, A in (("neutral", An), ("secondary", As)):
        for vs in ("h264_500", "h265_500"):
            for cond in ("Ccal", "Ccell"):
                twin_steps = [("published twin (T4 tracks, whole flight, delta 4)", A.sel(stream="twin_T4", det="M", rate="5Hz", variant="delta4", cond=cond, ident="B", mem="W1")),
                              ("frustum delta 0", A.sel(stream="twin_T4", det="M", rate="5Hz", variant="main", cond=cond, ident="B", mem="W1")),
                              ("window-only tracks (matched twin, B/W1)", A.sel(stream="twin", det="M", rate="5Hz", variant="main", cond=cond, ident="B", mem="W1"))]
                vid_steps = [("published video (V3 detector, R3, current, 10 Hz, delta 4)", A.sel(stream=vs, det="V3", rate="10Hz", variant="delta4", cond=cond, ident="R3", mem="W0")),
                             ("frustum delta 0", A.sel(stream=vs, det="V3", rate="10Hz", variant="main", cond=cond, ident="R3", mem="W0")),
                             ("matched detector (LOFO+YOLOE, imgsz 1280)", A.sel(stream=vs, det="M", rate="10Hz", variant="main", cond=cond, ident="R3", mem="W0")),
                             ("5 Hz detection", A.sel(stream=vs, det="M", rate="5Hz", variant="main", cond=cond, ident="R3", mem="W0")),
                             ("blind tracks (B)", A.sel(stream=vs, det="M", rate="5Hz", variant="main", cond=cond, ident="B", mem="W0")),
                             ("1 s memory (matched video, B/W1)", A.sel(stream=vs, det="M", rate="5Hz", variant="main", cond=cond, ident="B", mem="W1"))]
                for arm, steps in (("twin", twin_steps), ("video", vid_steps)):
                    prev = None
                    for nm, s in steps:
                        r = A.stat(s, "recall")
                        if r is None:
                            continue
                        dd = A.diff(s, prev, "recall") if prev is not None else None
                        br.append(dict(clipset=kind, video=vs, cond=cond, arm=arm, step=nm, recall=r["mean"], chan_lo=r["chan_lo"], chan_hi=r["chan_hi"],
                                       clip_lo=r["clip_lo"], clip_hi=r["clip_hi"], step_delta=dd["mean"] if dd else np.nan,
                                       step_clip_lo=dd["clip_lo"] if dd else np.nan, step_clip_hi=dd["clip_hi"] if dd else np.nan))
                        prev = s
    BR = pd.DataFrame(br); BR.round(4).to_csv(T / "t_v4_bridge.csv", index=False)

    # ---------------- staleness (paired on Q_T)
    stl = []
    for kind, A in (("neutral", An), ("secondary", As)):
        for vs in ("h264_500", "h265_500"):
            for cond in ("Ccal", "Ccell", "Ctrace_shift", "C1"):
                for ident in ("B", "R3"):
                    sv = A.sel(stream=vs, det="M", rate="5Hz", variant="main", cond=cond, ident=ident, mem="W1")
                    st_ = A.sel(stream="twin", det="M", rate="5Hz", variant="main", cond=cond, ident=ident, mem="W1")
                    for met in ("qt_twin_nl", "qt_twin_nl_link", "qt_vid_disp", "qt_vid_nl", "qt_vid_nl_link", "qa_vid_disp",
                                "d_twinnl_viddisp", "d_twinnllink_viddisp", "d_twinnl_vidnl", "d_twinnllink_vidnllink",
                                "stale_ent", "stale_ent_link", "none_live", "none_live_link", "none_live_all", "disp_stale_all"):
                        r = A.stat(sv, met)
                        if r:
                            stl.append(dict(clipset=kind, video=vs, cond=cond, ident=ident, arm="video-row", metric=met, **r))
                    for met in ("stale_ent", "stale_ent_link", "none_live", "none_live_link", "none_live_all"):
                        r = A.stat(st_, met)
                        if r:
                            stl.append(dict(clipset=kind, video=vs, cond=cond, ident=ident, arm="twin", metric=met, **r))
                    for met in ("stale_ent", "stale_ent_link"):
                        d = A.diff(st_, sv, met)
                        if d:
                            stl.append(dict(clipset=kind, video=vs, cond=cond, ident=ident, arm="twin-video", metric="d_" + met,
                                            **{k: v for k, v in d.items() if k not in ("A", "B")}))
    STL = pd.DataFrame(stl); STL.round(4).to_csv(T / "t_v4_stale.csv", index=False)
    print("staleness done", flush=True)

    # ---------------- rates
    rr = []
    for st in ("h264_250", "h265_250", "h264_500", "h265_500", "h264_1000", "h265_1000", "twin"):
        for cond in ("lossless", "Ccal"):
            for ident, mem in IDM[:4]:
                s = An.sel(stream=st, det="M", rate="5Hz", variant="main", cond=cond, ident=ident, mem=mem)
                for met in ("recall", "F1", "fa_inst"):
                    r = An.stat(s, met)
                    if r:
                        rr.append(dict(stream=st, cond=cond, ident=ident, mem=mem, metric=met, **r))
                if st != "twin":
                    d = An.diff(An.sel(stream="twin", det="M", rate="5Hz", variant="main", cond=cond, ident=ident, mem=mem), s, "recall")
                    if d:
                        rr.append(dict(stream=st, cond=cond, ident=ident, mem=mem, metric="d_recall_twin_minus", **{k: v for k, v in d.items() if k not in ("A", "B")}))
    RR = pd.DataFrame(rr); RR.round(4).to_csv(T / "t_v4_rates.csv", index=False)

    # ---------------- sensitivities (neutral clips of the corridor / flight concerned, and all neutral clips)
    sens = []
    for vname in ("main", "delta4", "hB35", "hB45", "dtB+0.5", "dtB-0.5", "dtB-1.0"):
        sub = Dn if vname in ("main", "delta4") else Dn[Dn["clip"].isin(Dn[Dn.variant == vname]["clip"].unique())]
        for scope, DD in (("all neutral", Dn), ("corridor B / M_1 clips", Dn[Dn.flight == "M_1_LiDAR+RGB"])):
            if vname not in ("main", "delta4") and scope == "all neutral":
                # variants exist only on the clips concerned: combine variant rows there with main rows elsewhere
                other = Dn[~Dn["clip"].isin(sub["clip"].unique())]
                DD = pd.concat([sub, other.assign(variant=np.where(other.variant == "main", vname, other.variant + "_x"))])
            A = Agg(DD, 1000)
            for cond in ("lossless", "Ccal"):
                for ident, mem in (("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0")):
                    for st in ("twin", "h264_500", "h265_500"):
                        s = A.sel(stream=st, det="M", rate="5Hz", variant=vname, cond=cond, ident=ident, mem=mem)
                        for met in ("recall", "F1"):
                            r = A.stat(s, met)
                            if r:
                                sens.append(dict(variant=vname, scope=scope, cond=cond, ident=ident, mem=mem, stream=st, metric=met, **r))
                        if st != "twin":
                            d = A.diff(A.sel(stream="twin", det="M", rate="5Hz", variant=vname, cond=cond, ident=ident, mem=mem), s, "recall")
                            if d:
                                sens.append(dict(variant=vname, scope=scope, cond=cond, ident=ident, mem=mem, stream=st, metric="d_recall_twin_minus",
                                                 **{k: v for k, v in d.items() if k not in ("A", "B")}))
    SENS = pd.DataFrame(sens); SENS.round(4).to_csv(T / "t_v4_sens.csv", index=False)
    # 10 Hz video detector sensitivity
    hz = []
    for st in ("h264_500", "h265_500", "raw720", "ref720"):
        for cond in ("lossless", "Ccal", "Ccell"):
            for ident, mem in IDM[:4]:
                for rate in ("5Hz", "10Hz"):
                    r = An.stat(An.sel(stream=st, det="M", rate=rate, variant="main", cond=cond, ident=ident, mem=mem), "recall")
                    if r:
                        hz.append(dict(stream=st, cond=cond, ident=ident, mem=mem, rate=rate, metric="recall", **r))
    pd.DataFrame(hz).round(4).to_csv(T / "t_v4_rate10hz.csv", index=False)
    print("sensitivities done", flush=True)
    write_tex(Mn, Dfn, DEC, STL, BR, SENS, RR)


def write_tex(Mn, Dfn, DEC, STL, BR, SENS, RR):
    # Table A: main matched task, neutral clips
    rows = []
    for cond in ("lossless", "Ccal", "Ccell"):
        for ident, mem in (("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0")):
            for st in (["twin", "h264_500", "h265_500"] + (["src4k", "raw720", "ref720"] if cond == "lossless" else [])):
                r = [cond, f"{ident}/{mem}", LAB[st]]
                for met in ("recall", "precision", "F1", "fa_inst"):
                    g = get(Mn, cond=cond, stream=st, ident=ident, mem=mem, metric=met)
                    r.append(cell(g) if g else "--")
                rows.append(r)
            rows.append("MID")
    tex_table(T / "t_v4_task_main.tex",
              "Matched common ground-truth task on the 12 geometry-selected clips (1902 instant--support pairs in the true frustum, "
              "delta = 0). Same detector in both arms (YOLOv11n-LOFO + YOLOE-26s-seg, imgsz 1280, top-1, primary rule of G), same 5 Hz "
              "detection rate, same identity (B: blind 35 m tracks + Hungarian scoring; R3: reprojection gate 3 deg) and memory "
              "(W1: any received observation <= 1 s old; W0: latest received observation only). Pooled over pairs (recall) or "
              "instants (false-alarm share); precision = shown items that are a surveyed support. Mean [95 % channel t interval] "
              "{95 % two-stage clip bootstrap}.", "tab:v4-main",
              ["Channel", "Id./mem.", "Stream", "Recall (%)", "Precision (%)", "F1 (%)", "Instants with false item (%)"], rows[:-1], "lllcccc")
    # Table B: differences
    rows = []
    for cond in ("lossless", "Ccal", "Ccell", "Ctrace_shift", "C1"):
        for ident, mem in (("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0")):
            for vs in ("h264_500", "h265_500"):
                r = [cond, f"{ident}/{mem}", LAB[vs]]
                for met in ("recall", "F1", "net"):
                    g = get(Dfn, cond=cond, video=vs, ident=ident, mem=mem, metric=met)
                    if g is None:
                        r.append("--"); continue
                    t = f"{g['mean']:+.1f}"
                    if np.isfinite(g["chan_lo"]):
                        t += f" [{g['chan_lo']:+.1f}; {g['chan_hi']:+.1f}]"
                    if np.isfinite(g["clip_lo"]):
                        t += f" \\{{{g['clip_lo']:+.1f}; {g['clip_hi']:+.1f}\\}}"
                    t += f" ({g['clip_pos']}+/{g['clip_neg']}-)"
                    r.append(t)
                rows.append(r)
        rows.append("MID")
    tex_table(T / "t_v4_diff_main.tex", "Twin minus video on the matched task (12 neutral clips), paired by clip and channel replicate (CRN). "
              "Mean [channel t interval] {two-stage clip bootstrap}; (clips with twin better / video better).", "tab:v4-diff",
              ["Channel", "Id./mem.", "Video", "Delta recall (pp)", "Delta F1 (pp)", "Delta net (pp)"], rows[:-1], "lllccc")
    # Table C: decomposition (recall, B/W1 and R3/W0, Ccal)
    rows = []
    for ident, mem in (("B", "W1"), ("R3", "W1"), ("R3", "W0")):
        for vs in ("h264_500", "h265_500"):
            q = DEC[(DEC.ident == ident) & (DEC.mem == mem) & (DEC.video == vs) & (DEC.cond == "Ccal") & (DEC.metric == "recall")]
            for _, g in q.iterrows():
                t = f"{g['mean']:+.1f}"
                if np.isfinite(g["clip_lo"]):
                    t += f" \\{{{g['clip_lo']:+.1f}; {g['clip_hi']:+.1f}\\}}"
                rows.append([f"{ident}/{mem}", LAB[vs], g["step"], t])
            rows.append("MID")
    tex_table(T / "t_v4_decomp.tex", "Decomposition of the twin--video recall gap on the matched task (12 neutral clips, Ccal), along "
              "the chain twin (Ccal) -> twin lossless -> 4K at the video instants -> 720p uncompressed -> 720p crf 12 -> stream lossless -> "
              "stream (Ccal). Step = recall before minus after (pp) {clip bootstrap}.", "tab:v4-decomp",
              ["Id./mem.", "Video", "Step", "Recall change (pp)"], rows[:-1], "lllc")
    # Table D: staleness paired
    rows = []
    for cond in ("Ccal", "Ccell", "Ctrace_shift", "C1"):
        for ident in ("B", "R3"):
            for vs in ("h264_500", "h265_500"):
                q = STL[(STL.clipset == "neutral") & (STL.cond == cond) & (STL.ident == ident) & (STL.video == vs) & (STL.arm == "video-row")]
                gg = lambda m: q[q.metric == m].iloc[0].to_dict() if len(q[q.metric == m]) else None  # noqa: E731
                rows.append([cond, ident, LAB[vs], cell(gg("qt_twin_nl")), cell(gg("qt_twin_nl_link")), cell(gg("qt_vid_disp")),
                             cell(gg("d_twinnllink_viddisp")), cell(gg("qt_vid_nl_link"))])
        rows.append("MID")
    tex_table(T / "t_v4_stale.tex", "Paired staleness on the SAME instants: instants with at least one in-view support already discovered "
              "by the twin in the window (Q_T, per replicate). Twin: no such support shown LIVE (total; link-caused = the lossless twin "
              "had one live). Video: displayed picture older than 1 s (all link-caused). Video semantic: no such support shown by the "
              "video (link-caused part). Difference twin(link) - video(picture). Pooled over instants; [channel] {clip bootstrap}.",
              "tab:v4-stale", ["Channel", "Id.", "Video", "Twin none live (%)", "Twin, link (%)", "Video picture > 1 s (%)",
                               "Twin link - video (pp)", "Video semantic, link (%)"], rows[:-1], "lllccccc")


if __name__ == "__main__":
    main()
