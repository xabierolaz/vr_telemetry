# -*- coding: utf-8 -*-
"""S153 (agent V5a) - Inference, symmetric staleness, identity radius, Shapley decomposition, detector-independent bounds,
rates with pose, tile-13 sensitivity. Reads V4 rows (V4/score/score_*.pkl, s134), V5a rows (V5a/score/r150_*.pkl, s150),
V5a/ub/*.pkl (s151) and V5a/score/score_N13_m1_220.pkl (s152). Writes tables/t_v5a_*.csv/.tex/.json only.
Usage (from evidence_20261028/scripts): PY s153_v5a_tables.py [--B 2000]

ONE inferential criterion for every comparison (declared here; the equivalence margins were NOT pre-registered):
  statistic  : pooled over pairs (instants for instant measures) of the clip set, averaged over the 50 channel replicates;
               differences paired by (clip, replicate) (CRN); lossless rows broadcast;
  interval   : PRIMARY = hierarchical percentile bootstrap flight -> clip -> replicate (flights with replacement; the clips
               of each drawn flight with replacement; the 50 replicates with replacement, the same for every clip of a draw).
               With 3 flights (M_20_1 has no support in view) the flight level has 3^3 = 27 resamples: the interval is
               coarse and can under-cover; the two-stage clip bootstrap (V4) and the flight-cluster bootstrap are given
               beside it, with leave-one-flight-out (LOFO), leave-one-clip-out (LOCO) and flight-equal-weight means
               (with a t interval on the 3 flight values, df = 2);
  decision   : 'diferencia detectada' if the 95 % primary interval excludes 0; otherwise 'equivalente dentro de +-5' (or
               +-10) if the 90 % primary interval lies inside (-5, +5) (or (-10, +10)) percentage points (TOST at
               alpha = 0.05 per side); otherwise 'sin diferencia detectada'. delta* = max(|L90|, |U90|) is the smallest
               margin for which TOST would pass. TOST is also reported when a difference is detected.
Seeds: bootstrap weights default_rng(153001) (clip), 153002 (hier), 153003 (flight); B = 2000.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s131_v4_lib as L  # noqa: E402
from common import HEAVY  # noqa: E402

T = L.TABLES
V4 = HEAVY / "V4"
V5A = HEAVY / "V5a"
UB = V5A / "ub"
KEY4 = ["stream", "det", "rate", "variant", "cond", "ident", "mem"]
KEY5 = ["analysis", "stream", "det", "rate", "variant", "delta", "cond", "ident", "mem"]
CNT = ["pairs", "tp", "ov", "fa", "dup", "n", "inst_fa", "n_inst", "tpg", "ovg"]
NEUTRAL = ["N01_m20_1rr_000", "N02_m20_1rr_020", "N03_m20_1r_020", "N04_m20_1r_040", "N05_m1_000", "N06_m1_040", "N07_m1_080",
           "N08_m1_120", "N09_m1_140", "N10_m1_180", "N11_m1_200", "N12_m1_260"]
OLD = ["A1", "A2", "A3", "B1"]
TILE13 = "N13_m1_220"


def _d(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, 100.0 * a / np.where(b > 0, b, 1.0), np.nan)


def _f1(R, P):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((R + P) > 0, 2 * R * P / np.where((R + P) > 0, R + P, 1.0), 0.0)


MET = {
    "recall": lambda c: _d(c["tp"], c["pairs"]),
    "precision": lambda c: _d(c["tp"] + c["ov"], c["n"]),
    "F1": lambda c: _f1(_d(c["tp"], c["pairs"]), np.nan_to_num(_d(c["tp"] + c["ov"], c["n"]))),
    "net": lambda c: _d(c["tp"] - c["fa"], c["pairs"]),
    "fa_inst": lambda c: _d(c["inst_fa"], c["n_inst"]),
    "recall_g": lambda c: _d(c["tpg"], c["pairs"]),
    "precision_g": lambda c: _d(c["tpg"] + c["ovg"], c["n"]),
}


def col_metric(num, den, sub=None):
    """metric on one cube: 100 (num - sub) / den."""
    if sub is None:
        return lambda c: _d(c[num], c[den])
    return lambda c: _d(np.asarray(c[num], float) - np.asarray(c[sub], float), c[den])


# ------------------------------------------------------------------------------------------------ cubes and engine
class Cube:
    def __init__(self, D, cols, clips):
        cols = [c for c in cols if c in D.columns]
        reps = sorted(D.mc.unique())
        g = D.groupby(["mc", "clip"])[cols].sum().reindex(pd.MultiIndex.from_product([reps, clips], names=["mc", "clip"]), fill_value=0.0)
        self.R = len(reps); self.K = len(clips)
        self.A = {c: g[c].values.astype(float).reshape(self.R, self.K) for c in cols}
        present = D.groupby("clip").size().reindex(clips, fill_value=0).values > 0
        assert present.all(), ("missing clips", [c for c, p in zip(clips, present) if not p])


class Engine:
    def __init__(self, clips, flight_of, B=2000):
        self.clips = list(clips); self.K = len(clips); self.B = B
        self.fl = sorted({flight_of[c] for c in clips}, key=lambda f: self.clips.index(next(c for c in clips if flight_of[c] == f)))
        self.F = len(self.fl)
        self.M = np.zeros((self.K, self.F))
        for k, c in enumerate(self.clips):
            self.M[k, self.fl.index(flight_of[c])] = 1.0
        rng = np.random.default_rng(153001)
        self.WC = {"clip": rng.multinomial(self.K, np.full(self.K, 1.0 / self.K), size=B).astype(float)}
        self.WR = {50: rng.multinomial(50, np.full(50, 0.02), size=B).astype(float), 1: np.ones((B, 1))}
        rng = np.random.default_rng(153002)
        WH = np.zeros((B, self.K)); FW = np.zeros((B, self.F))
        idx = [np.where(self.M[:, f] > 0)[0] for f in range(self.F)]
        for b in range(B):
            for f in rng.integers(0, self.F, self.F):
                FW[b, f] += 1
                for k in rng.choice(idx[f], size=len(idx[f]), replace=True):
                    WH[b, k] += 1
        self.WC["hier"] = WH; self.FWh = FW
        rng = np.random.default_rng(153003)
        FWf = rng.multinomial(self.F, np.full(self.F, 1.0 / self.F), size=B).astype(float)
        self.WC["flight"] = FWf @ self.M.T; self.FWf = FWf
        self.WR50_rng = None

    def sums(self, C, scheme):
        WR = self.WR[C.R] if C.R in self.WR else np.ones((self.B, C.R))
        return {c: np.einsum("br,rk,bk->b", WR, a, self.WC[scheme]) for c, a in C.A.items()}

    def sums_flight(self, C, scheme):
        """per-flight sums (B, F) under the draw (for flight-equal-weight means)."""
        WR = self.WR[C.R] if C.R in self.WR else np.ones((self.B, C.R))
        W = self.WC[scheme]
        return {c: np.einsum("br,rk,bk,kf->bf", WR, a, W, self.M) for c, a in C.A.items()}

    @staticmethod
    def per_rep(C, metric, mask=None):
        m = np.ones(C.K, bool) if mask is None else mask
        return metric({c: a[:, m].sum(1) for c, a in C.A.items()})

    def point(self, CA, metric, CB=None, mask=None):
        a = self.per_rep(CA, metric, mask)
        if CB is None:
            return float(np.nanmean(a))
        b = self.per_rep(CB, metric, mask)
        if len(b) == 1 and len(a) > 1:
            b = np.repeat(b, len(a))
        if len(a) == 1 and len(b) > 1:
            a = np.repeat(a, len(b))
        return float(np.nanmean(a - b))

    def per_flight_point(self, CA, metric, CB=None):
        out = []
        for f in range(self.F):
            out.append(self.point(CA, metric, CB, self.M[:, f] > 0))
        return np.array(out)

    def boot(self, CA, metric, CB=None, scheme="hier"):
        a = metric(self.sums(CA, scheme))
        if CB is not None:
            a = a - metric(self.sums(CB, scheme))
        return a

    def boot_flightEW(self, CA, metric, CB=None, scheme="hier"):
        SA = self.sums_flight(CA, scheme)
        v = metric(SA)
        if CB is not None:
            v = v - metric(self.sums_flight(CB, scheme))
        FW = self.FWh if scheme == "hier" else self.FWf
        with np.errstate(invalid="ignore"):
            v = np.where(FW > 0, v, np.nan)
            return np.nansum(v * FW, 1) / np.where(np.nansum(np.where(np.isfinite(v), FW, 0), 1) > 0, np.nansum(np.where(np.isfinite(v), FW, 0), 1), np.nan)


def pct(x, q):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 20:
        return np.nan, np.nan
    lo, hi = np.percentile(x, [q, 100 - q])
    return float(lo), float(hi)


def decide(lo95, hi95, lo90, hi90):
    if not np.isfinite(lo95):
        return "--"
    if lo95 > 0 or hi95 < 0:
        return "diferencia detectada"
    if lo90 > -5 and hi90 < 5:
        return "equivalente dentro de ±5"
    if lo90 > -10 and hi90 < 10:
        return "equivalente dentro de ±10"
    return "sin diferencia detectada"


def summarize(E, CA, fn, CB=None, name="", **meta):
    out = dict(meta, comparison=name)
    out["point"] = E.point(CA, fn, CB)
    if CB is not None:
        out["A"] = E.point(CA, fn); out["B"] = E.point(CB, fn)
    for sc in ("hier", "clip", "flight"):
        bt = E.boot(CA, fn, CB, sc)
        out[f"{sc}_lo95"], out[f"{sc}_hi95"] = pct(bt, 2.5)
        out[f"{sc}_lo90"], out[f"{sc}_hi90"] = pct(bt, 5.0)
    pf = E.per_flight_point(CA, fn, CB)
    out["flightEW"] = float(np.nanmean(pf))
    ok = pf[np.isfinite(pf)]
    if len(ok) >= 2:
        from scipy import stats
        h = float(stats.t.ppf(0.975, len(ok) - 1) * ok.std(ddof=1) / math.sqrt(len(ok)))
        out["flightEW_t_lo95"], out["flightEW_t_hi95"] = out["flightEW"] - h, out["flightEW"] + h
    be = E.boot_flightEW(CA, fn, CB, "hier")
    out["flightEW_hier_lo95"], out["flightEW_hier_hi95"] = pct(be, 2.5)
    for f, v in zip(E.fl, pf):
        out[f"flight_{f}"] = float(v)
    lofo = []
    for f in range(E.F):
        lofo.append(E.point(CA, fn, CB, E.M[:, f] == 0))
    out["lofo_min"], out["lofo_max"] = float(np.nanmin(lofo)), float(np.nanmax(lofo))
    for f, v in zip(E.fl, lofo):
        out[f"lofo_{f}"] = float(v)
    loco = []
    for k in range(E.K):
        m = np.ones(E.K, bool); m[k] = False
        loco.append(E.point(CA, fn, CB, m))
    out["loco_min"], out["loco_max"] = float(np.nanmin(loco)), float(np.nanmax(loco))
    out["loco_argmin"] = E.clips[int(np.nanargmin(loco))]; out["loco_argmax"] = E.clips[int(np.nanargmax(loco))]
    pc = [E.point(CA, fn, CB, np.eye(E.K, dtype=bool)[k]) for k in range(E.K)]
    out["clips_pos"] = int(sum(1 for v in pc if np.isfinite(v) and v > 1e-9)); out["clips_neg"] = int(sum(1 for v in pc if np.isfinite(v) and v < -1e-9))
    out["decision"] = decide(out["hier_lo95"], out["hier_hi95"], out["hier_lo90"], out["hier_hi90"])
    out["decision_clipboot"] = decide(out["clip_lo95"], out["clip_hi95"], out["clip_lo90"], out["clip_hi90"])
    out["tost5"] = bool(out["hier_lo90"] > -5 and out["hier_hi90"] < 5)
    out["tost10"] = bool(out["hier_lo90"] > -10 and out["hier_hi90"] < 10)
    out["delta_star"] = float(max(abs(out["hier_lo90"]), abs(out["hier_hi90"]))) if np.isfinite(out["hier_lo90"]) else np.nan
    out["per_clip"] = json.dumps({c: (None if not np.isfinite(v) else round(v, 3)) for c, v in zip(E.clips, pc)})
    return out


# ------------------------------------------------------------------------------------------------ loading
def load_v4(clips, extra=None):
    fs = [V4 / "score" / f"score_{c}.pkl" for c in clips if c != TILE13]
    if TILE13 in clips:
        fs.append(V5A / "score" / f"score_{TILE13}.pkl")
    D = pd.concat([pd.read_pickle(f) for f in fs], ignore_index=True)
    for c in CNT:
        if c not in D.columns:
            D[c] = 0.0
    return D


def load_v5(clips):
    rows, st, tr = [], [], []
    for c in clips:
        z = pd.read_pickle(V5A / "score" / f"r150_{c}.pkl")
        rows.append(z["rows"]); st.append(z["stale"]); tr.append(z["tracks"])
    return pd.concat(rows, ignore_index=True), pd.concat(st, ignore_index=True), pd.concat(tr, ignore_index=True)


class Sel:
    def __init__(self, D, keys):
        self.g = {k: v for k, v in D.groupby(keys)}; self.keys = keys

    def __call__(self, **kw):
        k = tuple(kw.get(x) for x in self.keys)
        if k not in self.g:
            raise KeyError(k)
        return self.g[k]


def s4(S, st, cond="Ccal", ident="B", mem="W1", variant="main", det="M", rate="5Hz"):
    return S(stream=st, det=det, rate=rate, variant=variant, cond=cond, ident=ident, mem=mem)


# ------------------------------------------------------------------------------------------------ main analyses
def inference(E, S4, S5, ST, clips, B):
    R = []
    C = lambda D, cols=CNT: Cube(D, cols, clips)  # noqa: E731
    VIDS = ("h264_500", "h265_500")
    lab = {"h264_500": "H.264 500", "h265_500": "H.265 500", "h264_250": "H.264 250", "h265_250": "H.265 250",
           "h264_1000": "H.264 1000", "h265_1000": "H.265 1000"}
    # 1. central result and the other metrics (B/W1, Ccal)
    for met in ("recall", "precision", "F1", "net", "fa_inst"):
        for vs in VIDS:
            R.append(summarize(E, C(s4(S4, "twin")), MET[met], C(s4(S4, vs)), f"gemelo − {lab[vs]}", family="central", metric=met,
                               cond="Ccal", ident="B", mem="W1"))
    # other identity / memory settings (recall)
    for ident, mem in (("B", "W0"), ("R3", "W1"), ("R3", "W0"), ("R8", "W1")):
        for vs in VIDS:
            R.append(summarize(E, C(s4(S4, "twin", ident=ident, mem=mem)), MET["recall"], C(s4(S4, vs, ident=ident, mem=mem)),
                               f"gemelo − {lab[vs]}", family="settings", metric="recall", cond="Ccal", ident=ident, mem=mem))
    for ident, mem in (("B", "W1"), ("R3", "W0")):
        for vs in VIDS:
            for met in ("recall", "F1"):
                R.append(summarize(E, C(s4(S4, "twin", cond="Ccell", ident=ident, mem=mem)), MET[met], C(s4(S4, vs, cond="Ccell", ident=ident, mem=mem)),
                                   f"gemelo − {lab[vs]}", family="LTE", metric=met, cond="Ccell", ident=ident, mem=mem))
    # 2. rates per codec
    for ident, mem in (("B", "W1"), ("R3", "W0")):
        for vs in ("h264_250", "h265_250", "h264_1000", "h265_1000"):
            for met in ("recall", "precision", "F1"):
                R.append(summarize(E, C(s4(S4, "twin", ident=ident, mem=mem)), MET[met], C(s4(S4, vs, ident=ident, mem=mem)),
                                   f"gemelo − {lab[vs]}", family="rate", metric=met, cond="Ccal", ident=ident, mem=mem))
    # 3. lossless chain step 'source resolution' (4K at the video instants - 720p uncompressed)
    for ident, mem in (("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0")):
        R.append(summarize(E, C(s4(S4, "src4k", cond="lossless", ident=ident, mem=mem)), MET["recall"],
                           C(s4(S4, "raw720", cond="lossless", ident=ident, mem=mem)), "4K − 720p sin comprimir", family="resolution",
                           metric="recall", cond="lossless", ident=ident, mem=mem))
    # 4. graded identity metrics (co-primary candidates)
    for vn, met in (("c35a75", "recall_g"), ("rad35", "recall_g"), ("r95c", "recall")):
        for vs in VIDS:
            a = S5(analysis="rad", stream="twin", det="M", rate="5Hz", variant=vn, delta=0, cond="Ccal", ident="B", mem="W1")
            b = S5(analysis="rad", stream=vs, det="M", rate="5Hz", variant=vn, delta=0, cond="Ccal", ident="B", mem="W1")
            R.append(summarize(E, C(a), MET[met], C(b), f"gemelo − {lab[vs]}", family="graded", metric=f"{met}:{vn}", cond="Ccal", ident="B", mem="W1"))
    # 5. staleness on symmetric instant sets (one row = paired twin/video)
    for cond in ("Ccal", "Ccell", "C1", "Ctrace_shift"):
        for vs in VIDS:
            for ident in ("B", "R3"):
                q = ST[(ST.stream == vs) & (ST.cond == cond) & (ST.ident == ident)]
                if not len(q):
                    continue
                cols = [c for c in q.columns if c not in ("clip", "kind", "flight", "corridor", "stream", "cond", "mc", "ident")]
                cq = Cube(q, cols, clips)
                for nm, num, den, sub in (("Q_ref, por el enlace", "tw_ref_nl_link", "qref_n", "vid_ref_nl_link"),
                                          ("Q_any, por el enlace", "tw_any_nl_link", "qany_n", "vid_any_nl_link"),
                                          ("pares, por el enlace", "tw_pairs_link", "pairs", "vid_pairs_link"),
                                          ("Q_ref, total semántico", "tw_ref_nl", "qref_n", "vid_ref_nl"),
                                          ("Q_any, total semántico", "tw_any_nl", "qany_n", "vid_any_nl"),
                                          ("Q_T (V4), gemelo enlace − vídeo imagen > 1 s", "tw_qt_nl", "qt_n", None),
                                          ("Q_ref, gemelo enlace − vídeo imagen > 1 s", "tw_ref_nl_link", "qref_n", "vid_disp_ref")):
                    if sub is None:
                        continue
                    r = summarize(E, cq, col_metric(num, den, sub), None, f"gemelo − {lab[vs]}", family="stale", metric=nm, cond=cond, ident=ident, mem="W1")
                    r["A"] = E.point(cq, col_metric(num, den)); r["B"] = E.point(cq, col_metric(sub, den))
                    R.append(r)
    return pd.DataFrame(R)


def stale_levels(E, ST, clips):
    rows = []
    for cond in ("Ccal", "Ccell", "C1", "Ctrace_shift"):
        for vs in ("h264_500", "h265_500"):
            for ident in ("B", "R3"):
                q = ST[(ST.stream == vs) & (ST.cond == cond) & (ST.ident == ident)]
                cols = [c for c in q.columns if c not in ("clip", "kind", "flight", "corridor", "stream", "cond", "mc", "ident")]
                cq = Cube(q, cols, clips)
                for nm, num, den in (("tw_ref_nl", "tw_ref_nl", "qref_n"), ("vid_ref_nl", "vid_ref_nl", "qref_n"),
                                     ("tw_ref_nl_link", "tw_ref_nl_link", "qref_n"), ("vid_ref_nl_link", "vid_ref_nl_link", "qref_n"),
                                     ("tw_ref_nl_link_cond", "tw_ref_nl_link", "tw_ref_live0"), ("vid_ref_nl_link_cond", "vid_ref_nl_link", "vid_ref_live0"),
                                     ("tw_any_nl", "tw_any_nl", "qany_n"), ("vid_any_nl", "vid_any_nl", "qany_n"),
                                     ("tw_any_nl_link", "tw_any_nl_link", "qany_n"), ("vid_any_nl_link", "vid_any_nl_link", "qany_n"),
                                     ("tw_pairs_link", "tw_pairs_link", "pairs"), ("vid_pairs_link", "vid_pairs_link", "pairs"),
                                     ("tw_pairs_gain", "tw_pairs_gain", "pairs"), ("vid_pairs_gain", "vid_pairs_gain", "pairs"),
                                     ("vid_disp_ref", "vid_disp_ref", "qref_n"), ("vid_disp_any", "vid_disp_any", "qany_n"),
                                     ("vid_disp_all", "vid_disp_all", "n_inst"),
                                     ("qt_tw_nl_V4", "tw_qt_nl_own", "qt_n"), ("qt_vid_nl_V4", "vid_qt_nl_own", "qt_n"), ("qt_vid_disp_V4", "vid_disp_qt", "qt_n"),
                                     ("qref_share", "qref_n", "n_inst"), ("qany_share", "qany_n", "n_inst"), ("qt_share", "qt_n", "n_inst"),
                                     ("tw_pred_link_cond", "tw_ref_pred_link", "tw_ref_live0"), ("vid_pred_link_cond", "vid_ref_pred_link", "vid_ref_live0")):
                    if num not in cq.A or den not in cq.A:
                        continue
                    m = col_metric(num, den)
                    bt = E.boot(cq, m, None, "hier"); lo, hi = pct(bt, 2.5)
                    bc = E.boot(cq, m, None, "clip"); clo, chi = pct(bc, 2.5)
                    rows.append(dict(cond=cond, video=vs, ident=ident, measure=nm, value=E.point(cq, m), hier_lo95=lo, hier_hi95=hi,
                                     clip_lo95=clo, clip_hi95=chi))
    return pd.DataFrame(rows)


def analytic(STL):
    """Two-state CTMC: P(Bad at every one of n send times spaced by dt) = p [p + (1-p) exp(-dt/tau_c)]^(n-1)."""
    out = []
    for cond, (p, tb) in (("Ccal", L.CONDS["Ccal"]), ("C1", L.CONDS["C1"])):
        tc = tb * (1 - p)
        step = lambda dt: p + (1 - p) * math.exp(-dt / tc)  # noqa: E731
        out.append(dict(cond=cond, p=p, T_B=tb, tau_c=tc, quantity="vídeo: 30 cuadros en (t−1, t] en Bad (imagen > 1 s)",
                        value=100 * p * step(1 / 30) ** 29))
        out.append(dict(cond=cond, p=p, T_B=tb, tau_c=tc, quantity="Bad durante todo (t−1, t] (límite continuo, p·e^(−τ/T_B))",
                        value=100 * p * math.exp(-1.0 / tb)))
        for m in (1, 2, 3, 4, 5):
            out.append(dict(cond=cond, p=p, T_B=tb, tau_c=tc, quantity=f"gemelo: {m} tick(s) con detección en (t−1, t], separados 0,206 s, todos en Bad",
                            value=100 * p * step(0.206) ** (m - 1)))
        # same quantities for an i.i.d. channel with the same p (T_B -> 0), for contrast
        out.append(dict(cond=cond + " i.i.d.", p=p, T_B=0.0, tau_c=0.0, quantity="vídeo: 30 cuadros perdidos", value=100 * p ** 30))
        out.append(dict(cond=cond + " i.i.d.", p=p, T_B=0.0, tau_c=0.0, quantity="gemelo: 1 tick perdido", value=100 * p))
        out.append(dict(cond=cond + " i.i.d.", p=p, T_B=0.0, tau_c=0.0, quantity="gemelo: 5 ticks perdidos", value=100 * p ** 5))
    A = pd.DataFrame(out)
    return A


# ------------------------------------------------------------------------------------------------ radius
def radius_table(E, S5, TR, clips):
    rows = []
    VAR = ["rad25", "rad35", "rad50", "rad75", "c35a25", "c35a50", "c35a75", "c25a35", "c50a35", "c75a35", "r95c"]
    for cond in ("Ccal", "Ccell", "lossless"):
        for mem in ("W1", "W0"):
            for vn in VAR:
                cs = {st: Cube(S5(analysis="rad", stream=st, det="M", rate="5Hz", variant=vn, delta=0, cond=cond, ident="B", mem=mem), CNT, clips)
                      for st in ("twin", "h264_500", "h265_500")}
                for st, cq in cs.items():
                    for met in ("recall", "recall_g", "precision", "F1"):
                        bt = E.boot(cq, MET[met], None, "hier"); lo, hi = pct(bt, 2.5)
                        rows.append(dict(kind="level", cond=cond, mem=mem, variant=vn, stream=st, metric=met, value=E.point(cq, MET[met]),
                                         hier_lo95=lo, hier_hi95=hi))
                if cond == "lossless":
                    continue
                for vs in ("h264_500", "h265_500"):
                    for met in ("recall", "recall_g", "precision", "F1"):
                        r = summarize(E, cs["twin"], MET[met], cs[vs], f"gemelo − {vs}")
                        rows.append(dict(kind="diff", cond=cond, mem=mem, variant=vn, stream=vs, metric=met, value=r["point"],
                                         hier_lo95=r["hier_lo95"], hier_hi95=r["hier_hi95"], hier_lo90=r["hier_lo90"], hier_hi90=r["hier_hi90"],
                                         clip_lo95=r["clip_lo95"], clip_hi95=r["clip_hi95"], decision=r["decision"], delta_star=r["delta_star"],
                                         clips_pos=r["clips_pos"], clips_neg=r["clips_neg"], per_clip=r["per_clip"]))
    trk = TR[TR["clip"].isin(clips)].groupby("variant")[["n_tracks", "assigned", "duplicate", "phantom"]].sum().reset_index()
    return pd.DataFrame(rows), trk


# ------------------------------------------------------------------------------------------------ Shapley
FACT = ["identidad", "detector", "memoria", "tasa", "margen", "historia"]


def shap_cubes(S4, S5, clips):
    """g(S) for every subset S of FACT (switched to the matched level), per video stream: cubes of twin and video."""
    out = {}
    for vs in ("h264_500", "h265_500"):
        for bits in range(64):
            on = {f: bool(bits >> i & 1) for i, f in enumerate(FACT)}
            delta = 0 if on["margen"] else 4
            tw = S4(stream="twin" if on["historia"] else "twin_T4", det="M", rate="5Hz", variant="main" if delta == 0 else "delta4",
                    cond="Ccal", ident="B", mem="W1")
            vd = S5(analysis="shap", stream=vs, det="M" if on["detector"] else "V3", rate="5Hz" if on["tasa"] else "10Hz", variant="shap",
                    delta=delta, cond="Ccal", ident="B" if on["identidad"] else "R3", mem="W1" if on["memoria"] else "W0")
            out[(vs, bits)] = (Cube(tw, CNT, clips), Cube(vd, CNT, clips))
    return out


def shapley_from_g(g, k):
    """g: dict bits -> value (array over draws or float). Returns phi per factor (exact Shapley)."""
    phi = []
    for i in range(k):
        s = 0.0
        for bits in range(2 ** k):
            if bits >> i & 1:
                continue
            m = bin(bits).count("1")
            w = math.factorial(m) * math.factorial(k - m - 1) / math.factorial(k)
            s = s + w * (g[bits | (1 << i)] - g[bits])
        phi.append(s)
    return phi


def shapley_tables(E, cubes, clipset):
    rows, orders = [], []
    k = len(FACT)
    for vs in ("h264_500", "h265_500"):
        gp = {}; gb = {}; gc = {}
        for bits in range(64):
            tw, vd = cubes[(vs, bits)]
            gp[bits] = E.point(tw, MET["recall"], vd)
            gb[bits] = E.boot(tw, MET["recall"], vd, "hier")
            gc[bits] = E.boot(tw, MET["recall"], vd, "clip")
        phi = shapley_from_g(gp, k); phib = shapley_from_g(gb, k); phic = shapley_from_g(gc, k)
        tw0, vd0 = cubes[(vs, 0)]; twa, vda = cubes[(vs, 63)]
        ratio_pub = E.point(tw0, MET["recall"]) / E.point(vd0, MET["recall"])
        rb = E.boot(tw0, MET["recall"], None, "hier") / E.boot(vd0, MET["recall"], None, "hier")
        rc = E.boot(tw0, MET["recall"], None, "clip") / E.boot(vd0, MET["recall"], None, "clip")
        for i, f in enumerate(FACT):
            # 'removed' = part of the published gap removed by matching this factor (= -phi); intervals of 'removed'
            rows.append(dict(clipset=clipset, video=vs, factor=f, shapley=phi[i], removed=-phi[i], hier_lo95=pct(-phib[i], 2.5)[0],
                             hier_hi95=pct(-phib[i], 2.5)[1], clip_lo95=pct(-phic[i], 2.5)[0], clip_hi95=pct(-phic[i], 2.5)[1]))
        rows.append(dict(clipset=clipset, video=vs, factor="SUMA", shapley=float(sum(phi)), removed=-float(sum(phi)), check_g_none=gp[0],
                         check_g_all=gp[63], check_closure=float(sum(phi) - (gp[63] - gp[0]))))
        rows.append(dict(clipset=clipset, video=vs, factor="razón publicada (gemelo/vídeo)", shapley=ratio_pub,
                         hier_lo95=pct(rb, 2.5)[0], hier_hi95=pct(rb, 2.5)[1], clip_lo95=pct(rc, 2.5)[0], clip_hi95=pct(rc, 2.5)[1],
                         twin_pub=E.point(tw0, MET["recall"]), video_pub=E.point(vd0, MET["recall"]),
                         twin_matched=E.point(twa, MET["recall"]), video_matched=E.point(vda, MET["recall"])))
        # sequential attributions (gap removed by each step) for three orders
        ords = {"orden V4 (margen, detector, tasa, identidad, memoria; gemelo: margen, historia)": ["margen", "detector", "tasa", "identidad", "memoria", "historia"],
                "orden inverso": ["historia", "memoria", "identidad", "tasa", "detector", "margen"],
                "memoria e identidad primero": ["memoria", "identidad", "historia", "margen", "detector", "tasa"]}
        for on_, seq in ords.items():
            bits = 0
            for f in seq:
                nb = bits | (1 << FACT.index(f))
                orders.append(dict(clipset=clipset, video=vs, order=on_, factor=f, removed=gp[bits] - gp[nb]))
                bits = nb
    return pd.DataFrame(rows), pd.DataFrame(orders)


def shapley7(E_old, E_new, cub_old, cub_new):
    """7 factors: the six above + clip selection (old clips -> neutral clips); point estimates and a bootstrap that draws
    the two clip sets independently (hier on the neutral set, clip on the old set)."""
    rows = []
    k = 7
    for vs in ("h264_500", "h265_500"):
        gp, gb = {}, {}
        for bits in range(128):
            b6 = bits & 63; neutral = bool(bits >> 6 & 1)
            E, cub, sc = (E_new, cub_new, "hier") if neutral else (E_old, cub_old, "clip")
            tw, vd = cub[(vs, b6)]
            gp[bits] = E.point(tw, MET["recall"], vd); gb[bits] = E.boot(tw, MET["recall"], vd, sc)
        phi = shapley_from_g(gp, k); phib = shapley_from_g(gb, k)
        for i, f in enumerate(FACT + ["selección de clips"]):
            rows.append(dict(video=vs, factor=f, shapley=phi[i], removed=-phi[i], boot_lo95=pct(-phib[i], 2.5)[0], boot_hi95=pct(-phib[i], 2.5)[1]))
        rows.append(dict(video=vs, factor="SUMA", shapley=float(sum(phi)), removed=-float(sum(phi)), check_closure=float(sum(phi) - (gp[127] - gp[0])),
                         g_start=gp[0], g_end=gp[127]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ upper bounds
NPX = (0, 8, 16, 32)
PSNR = (None, 25.0, 30.0, 35.0)


def ub_counts(clips, kbps=500, twin=True):
    """Per (clip, stream, cond, mc): pairs, video bound hits (current picture / W1 detection instants) for every threshold,
    and the twin's opportunity bound (with / without size)."""
    rows = []
    for cid in clips:
        tw = pickle.load((UB / f"ub_{cid}_twin.pkl").open("rb"))
        c = L.clip(cid) if cid != TILE13 else None
        V0 = None
        for cfg in ("h264", "h265"):
            p = UB / f"ub_{cid}_{cfg}_{kbps}.pkl"
            if not p.exists():
                continue
            z = pickle.load(p.open("rb"))
            vis, hpx = z["vis"], z["hpx"]
            if V0 is None:
                import s130_v4_select_clips as S130
                cc = L.clip(cid)
                V0, _ = L.frustum(cc, 0.0)
                tq, tqd = tw["tq"], tw["tq_disp"]
                # twin: for every instant, the delivered ticks with tq - 1 < tv <= tq
            for (cond, mc), r in z["rows"].items():
                k = r["k_at"]; age = np.where(k >= 0, (np.array(L.SAMP) - k) / 30.0, np.inf)
                fresh = age <= 1.0 + 1e-9
                kk = np.maximum(k, 0)
                vk = vis[kk] & (k >= 0)[:, None]; hk = hpx[kk]; pl = r["psnr_l"]
                base = dict(clip=cid, stream=f"{cfg}_{kbps}", cond=cond, mc=mc, pairs=int(V0.sum()))
                for N in NPX:
                    for thr in PSNR:
                        ok = V0 & fresh[:, None] & vk & (np.nan_to_num(hk, nan=-1) >= N)
                        if thr is not None:
                            ok &= np.nan_to_num(pl, nan=-1) >= thr
                        base[f"cur_N{N}_P{thr or 0:.0f}"] = int(ok.sum())
                # W1 over the 5 Hz detection instants (bound of the matched pipeline): any picture shown at a detection
                # instant d with tq_disp - 1 < src <= ... (src age <= 1 at the evaluation instant)
                det_si = list(range(0, 200, 2))
                for N in (0, 16):
                    for thr in (None, 30.0):
                        okd = np.zeros_like(V0)
                        for si in det_si:
                            if k[si] < 0:
                                continue
                            good = vis[k[si]] & (np.nan_to_num(hpx[k[si]], nan=-1) >= N)
                            if thr is not None:
                                good &= np.nan_to_num(pl[si], nan=-1) >= thr
                            # shown at q >= si (available at SAMP[si]) while its age is <= 1 s: 3 q - k <= 30
                            qmax = min(199, (int(k[si]) + 30) // 3)
                            if qmax >= si:
                                okd[si:qmax + 1] |= good[None, :]
                        base[f"w1_N{N}_P{thr or 0:.0f}"] = int((okd & V0).sum())
                base["psnr_g_mean"] = float(np.nanmean(r["psnr_g"])); base["decoded"] = bool(r["decoded"]); base["k_match"] = bool(r["k_match"])
                rows.append(base)
        # twin
        if not twin:
            continue
        tw_sel = [(tw["tv"] <= tw["tq"][q] + 1e-9) & (tw["tq"][q] - tw["tv"] <= 1.0 + 1e-9) for q in range(200)]
        for (cond, mc), dl in tw["deliv"].items():
            if cond not in ("lossless", "Ccal", "Ccell"):
                continue
            base = dict(clip=cid, stream="twin", cond=cond, mc=mc, pairs=int(V0.sum()))
            for N in (0, 16):
                ok = np.zeros_like(V0)
                good = tw["vis"] & (np.nan_to_num(tw["hpx"], nan=-1) >= N) & dl[:, None]
                for q, sel in enumerate(tw_sel):
                    if sel.any():
                        ok[q] = good[sel].any(0)
                base[f"tw_N{N}"] = int((ok & V0).sum())
            rows.append(base)
    return pd.DataFrame(rows)


def ub_tables(E, U, S4, clips):
    rows = []
    cols = [c for c in U.columns if c.startswith(("cur_", "w1_", "tw_")) or c == "pairs"]
    for cond in ("Ccal", "Ccell", "lossless"):
        tw = U[(U.stream == "twin") & (U.cond == cond)]
        if not len(tw):
            continue
        ct = Cube(tw, cols, clips)
        for N in (0, 16):
            m = col_metric(f"tw_N{N}", "pairs")
            rows.append(dict(cond=cond, arm="gemelo (oportunidad)", stream="twin", measure=f"tick entregado ≤ 1 s, apoyo en el cuadro, ≥ {N} px",
                             value=E.point(ct, m), hier_lo95=pct(E.boot(ct, m, None, "hier"), 2.5)[0], hier_hi95=pct(E.boot(ct, m, None, "hier"), 2.5)[1]))
        for vs in ("h264_500", "h265_500", "h264_250", "h265_250", "h264_1000", "h265_1000"):
            v = U[(U.stream == vs) & (U.cond == cond)]
            if not len(v):
                continue
            cv = Cube(v, cols, clips)
            for c in [x for x in cols if x.startswith(("cur_", "w1_"))]:
                m = col_metric(c, "pairs")
                bt = E.boot(cv, m, None, "hier")
                rows.append(dict(cond=cond, arm="vídeo (cota)", stream=vs, measure=c, value=E.point(cv, m), hier_lo95=pct(bt, 2.5)[0], hier_hi95=pct(bt, 2.5)[1]))
            for c, ctw in (("cur_N16_P30", "tw_N16"), ("cur_N0_P0", "tw_N0"), ("w1_N16_P30", "tw_N16"), ("w1_N0_P0", "tw_N0")):
                # difference twin bound - video bound, paired by (clip, mc)
                both = tw[["clip", "mc", ctw, "pairs"]].merge(v[["clip", "mc", c]], on=["clip", "mc"])
                cb = Cube(both, [ctw, c, "pairs"], clips)
                r = summarize(E, cb, col_metric(ctw, "pairs", c), None, f"cota gemelo ({ctw}) − cota {vs} ({c})")
                rows.append(dict(cond=cond, arm="diferencia", stream=vs, measure=f"{ctw} − {c}", value=r["point"], hier_lo95=r["hier_lo95"],
                                 hier_hi95=r["hier_hi95"], hier_lo90=r["hier_lo90"], hier_hi90=r["hier_hi90"], decision=r["decision"], delta_star=r["delta_star"]))
        # detector-mediated recall for comparison
        for st in ("twin", "h264_500", "h265_500"):
            for ident in ("B", "R8", "R3"):
                cq = Cube(s4(S4, st, cond=cond, ident=ident, mem="W1"), CNT, clips)
                rows.append(dict(cond=cond, arm="mediado por el detector", stream=st, measure=f"recall {ident}/W1", value=E.point(cq, MET["recall"]),
                                 hier_lo95=pct(E.boot(cq, MET["recall"], None, "hier"), 2.5)[0], hier_hi95=pct(E.boot(cq, MET["recall"], None, "hier"), 2.5)[1]))
    return pd.DataFrame(rows)


def psnr_dist(clips):
    rows = []
    for cid in clips:
        for cfg in ("h264", "h265"):
            p = UB / f"ub_{cid}_{cfg}_500.pkl"
            if not p.exists():
                continue
            z = pickle.load(p.open("rb"))
            V0, _ = L.frustum(L.clip(cid), 0.0)
            for (cond, mc), r in z["rows"].items():
                if cond not in ("lossless", "Ccal"):
                    continue
                k = r["k_at"]; kk = np.maximum(k, 0)
                pl = np.where(V0 & z["vis"][kk], r["psnr_l"], np.nan)
                hp = np.where(V0, z["hpx"][kk], np.nan)
                rows.append(dict(clip=cid, stream=f"{cfg}_500", cond=cond, mc=mc, psnr_l=pl[np.isfinite(pl)].tolist(), hpx=hp[np.isfinite(hp)].tolist(),
                                 psnr_g=float(np.nanmean(r["psnr_g"]))))
    out = []
    for (st, cond), g in pd.DataFrame(rows).groupby(["stream", "cond"]):
        pl = np.concatenate([np.asarray(x) for x in g.psnr_l]); hp = np.concatenate([np.asarray(x) for x in g.hpx])
        out.append(dict(stream=st, cond=cond, psnr_l_p05=np.percentile(pl, 5), psnr_l_p25=np.percentile(pl, 25), psnr_l_med=np.median(pl),
                        psnr_l_share_ge25=100 * np.mean(pl >= 25), psnr_l_share_ge30=100 * np.mean(pl >= 30), psnr_l_share_ge35=100 * np.mean(pl >= 35),
                        hpx_p05=np.percentile(hp, 5), hpx_med=np.median(hp), hpx_share_ge8=100 * np.mean(hp >= 8), hpx_share_ge16=100 * np.mean(hp >= 16),
                        hpx_share_ge32=100 * np.mean(hp >= 32), psnr_g_mean=float(g.psnr_g.mean())))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------ pose / rates
def pose_table(E, S4, S5, clips):
    rows = []
    for cond in ("Ccal", "Ccell", "C1"):
        for vs in ("h264_500", "h265_500"):
            for ident in ("B", "R3"):
                for mem in ("W1", "W0"):
                    base = Cube(S5(analysis="rad" if ident == "B" else "main", stream=vs, det="M", rate="5Hz", variant="rad35" if ident == "B" else "main",
                                   delta=0, cond=cond, ident=ident, mem=mem), CNT, clips)
                    tw = Cube(s4(S4, "twin", cond=cond, ident=ident, mem=mem), CNT, clips)
                    for strat in ("drop", "hold"):
                        q = S5(analysis="pose", stream=vs, det="M", rate="5Hz", variant=f"pose_{strat}", delta=0, cond=cond, ident=ident, mem=mem)
                        cp = Cube(q, CNT + ["n_obs", "n_obs_pose_lost"], clips)
                        d = summarize(E, cp, MET["recall"], base, "pose en banda − pose sin pérdidas")
                        dt = summarize(E, tw, MET["recall"], cp, f"gemelo − {vs} con pose en banda")
                        rows.append(dict(cond=cond, video=vs, ident=ident, mem=mem, strategy=strat,
                                         share_obs_pose_lost=100 * cp.A["n_obs_pose_lost"].sum() / max(1, cp.A["n_obs"].sum()),
                                         recall_lossless_pose=E.point(base, MET["recall"]), recall_inband=E.point(cp, MET["recall"]),
                                         d_inband=d["point"], d_inband_lo95=d["hier_lo95"], d_inband_hi95=d["hier_hi95"],
                                         twin_minus_video_inband=dt["point"], tmv_lo95=dt["hier_lo95"], tmv_hi95=dt["hier_hi95"],
                                         tmv_lo90=dt["hier_lo90"], tmv_hi90=dt["hier_hi90"], decision=dt["decision"]))
    return pd.DataFrame(rows)


def rate_table(clips):
    """Bit rates on the same basis. Video: encoder bytes over 20 s + one 40 B IPv4/UDP/RTP header per RTP packet
    (s21.packetize, MTU 1200 B, 4 slices); twin: s72 (pose 19.407 Hz x 221.13 B JSON, obstacle 575.27 B per datagram,
    612 datagrams over 619.06 s; 5 Hz during an active pass). Pose for the video: the same 19.4 Hz pose stream as separate
    datagrams (JSON or binary), or in band at 30 fps (SEI, no extra header). Binary pose layouts (bytes computed, not
    simulated): minimal 24 B = seq u16 + t u32 (ms) + lat/lon i32 (1e-7 deg) + alt_msl i32 (mm) + roll/pitch/yaw i16
    (0.01 deg) + 2 B spare; full 44 B = minimal + rel_alt i32 + groundspeed u16 + world N/E/U 3 x f32 + status u8 + pad."""
    from s21_encode import load_stream, packetize
    W = json.loads((T / "t_wire_bitrate_G.json").read_text(encoding="utf-8"))
    rows = []
    vid = []
    for cid in clips:
        c = L.clip(cid)
        tf = L.t_frame(c)
        for cfg, k, _ in L.streams(c):
            st = load_stream(L.stream_path(c, cfg, k)); pk = packetize(st, tf, False)
            vid.append(dict(clip=cid, stream=f"{cfg}_{k}", kbps_target=k, payload_kbps=8 * st["raw_len"] / 20 / 1000,
                            pkts_per_s=len(pk["t"]) / 20.0))
    V = pd.DataFrame(vid).groupby(["stream", "kbps_target"]).mean(numeric_only=True).reset_index()
    pr, pB, oB = W["pose_rate_hz"], W["pose_size_B_mean"], W["obstacle_size_B_mean"]
    n_obs, mis = W["n_datagrams"]["dense_G_feed"], W["mission_s"]
    def tw(pose_B, hdr):
        return dict(pose=pr * (pose_B + hdr) * 8 / 1000, obs_mission=n_obs * (oB + hdr) * 8 / mis / 1000, obs_active=5.0 * (oB + hdr) * 8 / 1000)
    for lab, pose_B in (("JSON (registrado)", pB), ("binario mínimo (24 B)", 24.0), ("binario completo (44 B)", 44.0)):
        for hdr, hl in ((0, "sin cabeceras"), (28, "IPv4/UDP 28 B"), (40, "IPv4/UDP/RTP 40 B")):
            t = tw(pose_B, hdr)
            rows.append(dict(arm="gemelo", pose=lab, headers=hl, pose_kbps=t["pose"], other_kbps_mission=t["obs_mission"], other_kbps_active=t["obs_active"],
                             total_mission=t["pose"] + t["obs_mission"], total_active=t["pose"] + t["obs_active"]))
    for _, v in V.iterrows():
        for lab, pose_B in (("sin pose", 0.0), ("JSON (registrado)", pB), ("binario mínimo (24 B)", 24.0)):
            for hdr, hl in ((0, "sin cabeceras"), (40, "RTP 40 B/paquete; pose IPv4/UDP 28 B")):
                hv = v.pkts_per_s * hdr * 8 / 1000
                ps = pr * (pose_B + (28 if hdr else 0)) * 8 / 1000 if pose_B else 0.0
                rows.append(dict(arm=f"vídeo {v.stream}", pose=lab + " (datagramas 19,4 Hz)", headers=hl, pose_kbps=ps, other_kbps_mission=v.payload_kbps + hv,
                                 other_kbps_active=v.payload_kbps + hv, total_mission=v.payload_kbps + hv + ps, total_active=v.payload_kbps + hv + ps,
                                 payload_kbps=v.payload_kbps, pkts_per_s=v.pkts_per_s))
            if pose_B:
                ps = 30.0 * pose_B * 8 / 1000
                hv = v.pkts_per_s * 40 * 8 / 1000
                rows.append(dict(arm=f"vídeo {v.stream}", pose=lab + " (SEI en banda, 30 Hz)", headers="RTP 40 B/paquete", pose_kbps=ps,
                                 other_kbps_mission=v.payload_kbps + hv, other_kbps_active=v.payload_kbps + hv, total_mission=v.payload_kbps + hv + ps,
                                 total_active=v.payload_kbps + hv + ps, payload_kbps=v.payload_kbps, pkts_per_s=v.pkts_per_s))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ checks
def checks(D4, R5, ST, clips):
    chk = {}
    C = ["pairs", "tp", "ov", "fa", "dup", "n", "inst_fa"]
    worst, n = 0, 0
    for (st, cond, ident, mem), q4 in D4[(D4.det == "M") & (D4.rate == "5Hz") & (D4.variant == "main") & D4.stream.isin(["twin", "h264_500", "h265_500"])
                                         & D4.ident.isin(["B", "R3"])].groupby(["stream", "cond", "ident", "mem"]):
        vn = "rad35" if ident == "B" else "main"
        q5 = R5[(R5.analysis.isin(["rad", "main"])) & (R5.stream == st) & (R5.cond == cond) & (R5.ident == ident) & (R5.mem == mem) & (R5.variant == vn)]
        a = q4.sort_values(["clip", "mc"])[C].values; b = q5.sort_values(["clip", "mc"])[C].values
        assert a.shape == b.shape, (st, cond, ident, mem, a.shape, b.shape)
        worst = max(worst, int(np.abs(a - b).max())); n += len(a)
    chk["s150_rad35_and_R3_vs_V4_rows"] = {"rows": n, "max_abs_diff": worst}
    worst, n = 0, 0
    for (st, det, rate, var, ident, mem), q4 in D4[(D4.cond == "Ccal") & D4.stream.isin(["h264_500", "h265_500"]) & D4.ident.isin(["B", "R3"])
                                                   & D4.variant.isin(["main", "delta4"])].groupby(["stream", "det", "rate", "variant", "ident", "mem"]):
        dl = 0 if var == "main" else 4
        q5 = R5[(R5.analysis == "shap") & (R5.stream == st) & (R5.det == det) & (R5.rate == rate) & (R5.delta == dl) & (R5.ident == ident) & (R5.mem == mem)]
        if not len(q5):
            continue
        a = q4.sort_values(["clip", "mc"])[C].values; b = q5.sort_values(["clip", "mc"])[C].values
        assert a.shape == b.shape
        worst = max(worst, int(np.abs(a - b).max())); n += len(a)
    chk["s150_shap_cells_present_in_V4"] = {"rows": n, "max_abs_diff": worst}
    m = D4[(D4.stream.isin(["h264_500", "h265_500"])) & (D4.det == "M") & (D4.rate == "5Hz") & (D4.variant == "main") & (D4.ident == "B") & (D4.mem == "W1")
           & D4.cond.isin(["Ccal", "Ccell", "C1", "Ctrace_shift"])]
    x = ST[ST.ident == "B"].merge(m[["clip", "stream", "cond", "mc", "qt_n", "qt_twin_nl", "qt_vid_nl", "qt_vid_stale_disp"]], on=["clip", "stream", "cond", "mc"],
                                  suffixes=("", "_v4"))
    chk["stale_QT_vs_V4"] = {"rows": int(len(x)), "qt_n": int(np.abs(x.qt_n - x.qt_n_v4).max()), "twin_nl": int(np.abs(x.tw_qt_nl_own - x.qt_twin_nl).max()),
                             "video_nl": int(np.abs(x.vid_qt_nl_own - x.qt_vid_nl).max()), "video_disp": int(np.abs(x.vid_disp_qt - x.qt_vid_stale_disp).max())}
    p = R5[(R5.analysis == "pose") & (R5.cond == "lossless")]
    b = R5[(R5.analysis.isin(["rad", "main"])) & (R5.cond == "lossless") & (R5.variant.isin(["rad35", "main"])) & R5.stream.isin(["h264_500", "h265_500"])]
    mm = p.merge(b[["clip", "stream", "ident", "mem", "tp", "fa", "n"]], on=["clip", "stream", "ident", "mem"], suffixes=("", "_b"))
    chk["pose_lossless_equals_main"] = {"rows": int(len(mm)), "max_abs_diff": int(np.abs(mm[["tp", "fa", "n"]].values - mm[["tp_b", "fa_b", "n_b"]].values).max())}
    return chk


def fmt_ci(v, lo, hi, nd=1, sign=True):
    if v is None or not np.isfinite(v):
        return "--"
    f = f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}"
    s = f.format(v)
    if lo is not None and np.isfinite(lo):
        s += " [" + f.format(lo) + "; " + f.format(hi) + "]"
    return s


def write_summary_tex(I, path):
    keep = I[I.family.isin(["central", "settings", "rate", "resolution", "LTE", "graded", "stale"])]
    lines = ["% generated by evidence_20261028/scripts/s153_v5a_tables.py", r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{One criterion for every comparison of the matched task (12 neutral clips, 3 flights). Point: pooled difference, "
             r"averaged over 50 replications. Intervals: hierarchical bootstrap flight $\to$ clip $\to$ replication (95\,\% and 90\,\%), "
             r"coarse with 3 flights; clip: two-stage clip bootstrap (95\,\%). Decision: difference detected if the 95\,\% hierarchical interval "
             r"excludes 0; otherwise equivalent within $\pm 5$ or $\pm 10$ points if the 90\,\% interval lies inside the margin (TOST); otherwise "
             r"no difference detected. The margins were not pre-registered.}", r"\label{tab:v5a-summary}",
             r"\begin{tabular}{llllcccl}", r"\toprule",
             r"Family & Metric & Setting & Comparison & Point (pp) & Hier.\ 95\,\% / 90\,\% & Clip 95\,\% & Decision \\", r"\midrule"]
    tr = {"diferencia detectada": "difference detected", "sin diferencia detectada": "no difference detected",
          "equivalente dentro de ±5": r"equivalent within $\pm 5$", "equivalente dentro de ±10": r"equivalent within $\pm 10$"}
    for _, r in keep.iterrows():
        cmp_ = str(r.comparison).replace("gemelo", "twin").replace("−", "$-$").replace("sin comprimir", "uncompr.")
        met = str(r.metric).replace("_", r"\_").replace("Q_ref", r"$Q_{\mathrm{ref}}$").replace("Q_any", r"$Q_{\mathrm{any}}$").replace("Q_T", "$Q_T$")
        met = met.replace("por el enlace", "link").replace("total semántico", "semantic").replace("pares", "pairs").replace("gemelo enlace", "twin link").replace("vídeo imagen", "video picture").replace("−", "$-$")
        lines.append(" & ".join([str(r.family), met, f"{r.cond} {r.ident}/{r.mem}", cmp_, f"{r.point:+.1f}",
                                 f"[{r.hier_lo95:+.1f}; {r.hier_hi95:+.1f}] / [{r.hier_lo90:+.1f}; {r.hier_hi90:+.1f}]",
                                 f"[{r.clip_lo95:+.1f}; {r.clip_hi95:+.1f}]", tr.get(r.decision, r.decision)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); ap.add_argument("--skip_ub", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    import s152_v5a_tile13 as T13
    T13.register()
    fl_of = {c["clip"]: c["flight"] for c in L.clips()}
    D4 = load_v4(NEUTRAL + OLD)
    R5, ST, TR = load_v5(NEUTRAL + OLD)
    S4 = Sel(D4, KEY4); S5 = Sel(R5, KEY5)
    E = Engine(NEUTRAL, fl_of, a.B)
    meta = {"B": a.B, "flights": E.fl, "clips_per_flight": {f: int(E.M[:, i].sum()) for i, f in enumerate(E.fl)},
            "hier_distinct_flight_multisets": int(len({tuple(r) for r in E.FWh.astype(int)}))}
    pairs = D4[(D4.stream == "twin") & (D4.cond == "lossless") & (D4.variant == "main") & (D4.ident == "B") & (D4.mem == "W1") & D4["clip"].isin(NEUTRAL)].set_index("clip").pairs
    w = pairs.reindex(NEUTRAL).values.astype(float)
    meta["pairs_per_clip"] = {c: int(v) for c, v in zip(NEUTRAL, w)}
    meta["kish_effective_clips"] = float(w.sum() ** 2 / (w ** 2).sum())
    fw = np.array([w[E.M[:, i] > 0].sum() for i in range(E.F)])
    meta["pairs_per_flight"] = {f: int(v) for f, v in zip(E.fl, fw)}; meta["kish_effective_flights"] = float(fw.sum() ** 2 / (fw ** 2).sum())
    meta["checks"] = checks(D4[D4["clip"].isin(NEUTRAL + OLD)], R5, ST, NEUTRAL + OLD)
    print(json.dumps(meta, indent=1), flush=True)
    todo = set(a.only or ["inf", "stale", "rad", "shap", "pose", "rate", "ub", "t13", "old"])
    if "inf" in todo:
        I = inference(E, S4, S5, ST[ST["clip"].isin(NEUTRAL)], NEUTRAL, a.B)
        I.round(4).to_csv(T / "t_v5a_inference.csv", index=False)
        S = I[["family", "metric", "cond", "ident", "mem", "comparison", "A", "B", "point", "hier_lo95", "hier_hi95", "hier_lo90", "hier_hi90", "clip_lo95", "clip_hi95",
               "flight_lo95", "flight_hi95", "flightEW", "flightEW_t_lo95", "flightEW_t_hi95", "lofo_min", "lofo_max", "loco_min", "loco_max", "loco_argmin",
               "loco_argmax", "clips_pos", "clips_neg", "tost5", "tost10", "delta_star", "decision", "decision_clipboot"]]
        S.round(3).to_csv(T / "t_v5a_summary.csv", index=False)
        write_summary_tex(I, T / "t_v5a_summary.tex")
        print("inference done", flush=True)
    if "stale" in todo:
        SL = stale_levels(E, ST[ST["clip"].isin(NEUTRAL)], NEUTRAL)
        SL.round(4).to_csv(T / "t_v5a_stale_sym.csv", index=False)
        analytic(SL).round(4).to_csv(T / "t_v5a_stale_analytic.csv", index=False)
        print("staleness done", flush=True)
    if "rad" in todo:
        RT, TRK = radius_table(E, S5, TR, NEUTRAL)
        RT.round(4).to_csv(T / "t_v5a_radius.csv", index=False); TRK.to_csv(T / "t_v5a_radius_tracks.csv", index=False)
        print("radius done", flush=True)
    if "shap" in todo:
        Eo = Engine(OLD, fl_of, a.B)
        cn, co = shap_cubes(S4, S5, NEUTRAL), shap_cubes(S4, S5, OLD)
        sn, on = shapley_tables(E, cn, "neutral"); so, oo = shapley_tables(Eo, co, "old")
        pd.concat([sn, so]).round(4).to_csv(T / "t_v5a_shapley.csv", index=False)
        pd.concat([on, oo]).round(4).to_csv(T / "t_v5a_shapley_orders.csv", index=False)
        shapley7(Eo, E, co, cn).round(4).to_csv(T / "t_v5a_shapley7.csv", index=False)
        print("shapley done", flush=True)
    if "pose" in todo:
        pose_table(E, S4, S5, NEUTRAL).round(4).to_csv(T / "t_v5a_pose_inband.csv", index=False)
        print("pose done", flush=True)
    if "rate" in todo:
        rate_table(NEUTRAL).round(3).to_csv(T / "t_v5a_rates_same_basis.csv", index=False)
        print("rates done", flush=True)
    if "ub" in todo and not a.skip_ub:
        U = pd.concat([ub_counts(NEUTRAL)] + [ub_counts(NEUTRAL, k, twin=False) for k in (250, 1000)
                                                 if all((UB / f"ub_{c}_h264_{k}.pkl").exists() for c in NEUTRAL)], ignore_index=True)
        U.to_pickle(V5A / "ub" / "ub_counts.pkl")
        ub_tables(E, U, S4, NEUTRAL).round(4).to_csv(T / "t_v5a_upper_bound.csv", index=False)
        psnr_dist(NEUTRAL).round(3).to_csv(T / "t_v5a_upper_bound_psnr.csv", index=False)
        meta["ub_k_match"] = {"rows": int(len(U[U.stream != "twin"])), "k_match_all": bool(U[U.stream != "twin"].k_match.all()),
                              "decoded": int(U[U.stream != "twin"].decoded.sum())}
        print("upper bound done", flush=True)
    if "t13" in todo and (V5A / "score" / f"score_{TILE13}.pkl").exists():
        D13 = load_v4(NEUTRAL + [TILE13]); S13 = Sel(D13, KEY4)
        E13 = Engine(NEUTRAL + [TILE13], fl_of, a.B)
        rows = []
        for ident, mem in (("B", "W1"), ("B", "W0"), ("R3", "W1"), ("R3", "W0")):
            for vs in ("h264_500", "h265_500"):
                for met in ("recall", "precision", "F1"):
                    for lab_, EE, SS, cl in (("12 clips", E, S4, NEUTRAL), ("13 clips (+ tesela 13)", E13, S13, NEUTRAL + [TILE13])):
                        r = summarize(EE, Cube(s4(SS, "twin", ident=ident, mem=mem), CNT, cl), MET[met], Cube(s4(SS, vs, ident=ident, mem=mem), CNT, cl),
                                      f"gemelo − {vs}", clipset=lab_, metric=met, ident=ident, mem=mem, cond="Ccal")
                        rows.append(r)
                    r13 = Cube(s4(S13, "twin", ident=ident, mem=mem), CNT, [TILE13]); v13 = Cube(s4(S13, vs, ident=ident, mem=mem), CNT, [TILE13])
                    rows.append(dict(clipset="solo tesela 13", metric=met, ident=ident, mem=mem, cond="Ccal", comparison=f"gemelo − {vs}",
                                     A=float(np.nanmean(Engine.per_rep(r13, MET[met]))), B=float(np.nanmean(Engine.per_rep(v13, MET[met]))),
                                     point=float(np.nanmean(Engine.per_rep(r13, MET[met]) - Engine.per_rep(v13, MET[met])))))
        pd.DataFrame(rows).drop(columns=["per_clip"], errors="ignore").round(4).to_csv(T / "t_v5a_tile13.csv", index=False)
        print("tile 13 done", flush=True)
    if "old" in todo:
        Eo = Engine(OLD, fl_of, a.B)
        rows = []
        for ident, mem in (("B", "W1"), ("R3", "W0")):
            for vs in ("h264_500", "h265_500"):
                for met in ("recall", "precision", "F1"):
                    rows.append(summarize(Eo, Cube(s4(S4, "twin", ident=ident, mem=mem), CNT, OLD), MET[met], Cube(s4(S4, vs, ident=ident, mem=mem), CNT, OLD),
                                          f"gemelo − {vs}", clipset="antiguos", metric=met, ident=ident, mem=mem, cond="Ccal"))
        pd.DataFrame(rows).round(4).to_csv(T / "t_v5a_old_clips.csv", index=False)
    (T / "t_v5a_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
