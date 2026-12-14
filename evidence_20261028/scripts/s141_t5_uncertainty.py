# -*- coding: utf-8 -*-
"""S141 (agent T5) - Between-pass uncertainty of the policy comparisons (REVC-04, REVD-06, REVB-09).

Input: T5/s140_sim.pkl (blind-track twin, s83/s84 unchanged; checked equal to s84 with max diff 0).
For every bootstrap draw of s140 (schemes 'pass' = stratified two-stage over flight-support passes / phantom tracks and
channel rollouts; 'hier' = flights, then passes within flights, then rollouts; plus leave-one-flight-out and the
channel-only interval of s84) and for the SAME draw for every policy:
  * paired differences q - p of every objective (UNW, UNW_loss, NUIS, OOFA, DEL, FF, AoII/IDS, live confirmation and the
    U_F^post versions), percentile 95 % intervals;
  * Pareto efficiency on the means (4 static objectives of the paper) and the paper's significance rule (dominated only
    if another policy is no worse on every objective and significantly better on at least one), with bootstrap
    intervals instead of channel intervals; share of draws in which each policy is efficient;
  * weighted cost  cost = n_UNW + a (n_NUIS + n_OOFA) + d n_DEL  (s120.cost_analysis, counts per run), the cheapest
    policy on an a-grid for d in {0.01, 0.1, 1, 10}, the exact break-even values of the paper (rule vs hold-last,
    Epistemic-PD vs rule, Epistemic-PD vs hold-last, AoI-30 vs rule) and the probability that each policy is the
    cheapest at given (a, d).
Claims whose SIGN holds by construction (one policy's error set contains the other's: hold-last shows every stale
tick unwarned; the rule never deletes; Epistemic-PD only turns warnings into 'pending'; a shorter AoI timeout deletes a
superset and a longer one warns a superset) are flagged 'structural': only their magnitude is uncertain.
A curated list of the ordering claims of Sections 5.2/6 is evaluated: a claim 'survives' when the pass-level interval
of the paired difference excludes 0 with the claimed sign AND every leave-one-flight-out estimate keeps the sign; it is
'robust' when the hierarchical interval also excludes 0.
Usage: PY s141_t5_uncertainty.py
Outputs: tables/t_t5_pairs.csv, t_t5_claims.csv/.tex, t_t5_pareto_boot.csv, t_t5_breakeven.csv/.tex,
         t_t5_cheapest_prob.csv, t_t5_meta_uncertainty.json; T5/s141.log
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats as sst

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s140_t5_core as K  # noqa: E402

POLS = K.POLS
OBJ4 = ["UNW_all", "NUIS_F", "OOFA", "DEL"]
METRICS = ["UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "FF", "AOII", "live_F_post", "live_F_all",
           "UNW_post", "NUIS_post", "FF_post", "UNDISC", "UNDISC_F"]
DGRID = (0.01, 0.1, 1.0, 10.0)
AGRID = np.round(10 ** (np.arange(-40, 41) / 20), 4)                         # s120 grid (81 points)
AFINE = 10 ** np.linspace(-2, 2, 1601)
A_PROBE = (0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.3, 0.5, 0.9, 0.95, 0.99, 1.0, 1.05, 1.1, 1.14, 1.2, 1.5, 2.0, 5.0)
LAB = {"HoldLast": "Hold-last", "AoI2": "AoI 2 s", "AoI5": "AoI 5 s", "AoI10": "AoI 10 s", "AoI30": "AoI 30 s",
       "EpiR1": "Rule R=1", "EpiR2": "Rule R=2", "EpiPD": "Epistemic-PD", "Bernoulli": "Bernoulli", "Persistence": "Persistence"}

# (q, p, metric, claimed sign of q - p, claim text as in the manuscript)
CLAIMS = [
    ("HoldLast", "EpiR1", "UNW_all", +1, "Hold-last leaves more unwarned staleness than the rule (12.3 vs 4.0)"),
    ("HoldLast", "EpiR1", "UNW_loss", +1, "Hold-last has more link-caused unwarned staleness than the rule (1.87 vs 0.04)"),
    ("Bernoulli", "EpiR1", "UNW_all", +1, "Filters leave more unwarned staleness than the rule (5.5 vs 4.0)"),
    ("Bernoulli", "EpiR1", "NUIS_F", -1, "Filters raise fewer nuisance warnings than the rule (1.6 vs 6.4)"),
    ("Bernoulli", "EpiR1", "OOFA", +1, "Filters raise more out-of-view alarms than the rule (4.1 vs 0.26)"),
    ("Bernoulli", "EpiR1", "DEL", +1, "Filters delete existing supports, the rule does not (8.0 vs 0)"),
    ("Bernoulli", "HoldLast", "UNW_all", -1, "Filters leave less unwarned staleness than hold-last (5.5 vs 12.3)"),
    ("EpiPD", "EpiR1", "NUIS_F", -1, "Epistemic-PD removes nuisance warnings w.r.t. the rule (-0.24 pp)"),
    ("EpiPD", "EpiR1", "UNW_all", +1, "Epistemic-PD adds unwarned staleness w.r.t. the rule (+0.24 pp)"),
    ("AoI2", "AoI30", "DEL", +1, "Shorter AoI timeout deletes more (27.8 vs 3.9)"),
    ("AoI30", "AoI2", "OOFA", +1, "Longer AoI timeout raises more out-of-view alarms (29.8 vs 0.4)"),
    ("AoI30", "Bernoulli", "DEL", -1, "AoI 30 s deletes fewer existing supports than the filters (3.9 vs 8.0)"),
    ("AoI30", "Bernoulli", "OOFA", +1, "AoI 30 s raises more out-of-view alarms than the filters (29.8 vs 4.1)"),
    ("AoI30", "EpiR1", "NUIS_F", +1, "AoI 30 s raises more nuisance warnings than the rule (7.6 vs 6.4)"),
    ("AoI5", "EpiR1", "NUIS_F", -1, "AoI 5 s raises fewer nuisance warnings than the rule (5.9 vs 6.4)"),
    ("EpiR2", "EpiR1", "UNW_all", 0, "Second copy indistinguishable from R=1 (claimed: no difference)"),
    ("Persistence", "Bernoulli", "UNW_all", 0, "Persistence filter equals the Bernoulli filter (claimed: no difference)"),
    ("Persistence", "Bernoulli", "NUIS_F", 0, "Persistence vs Bernoulli, NUIS (claimed: no difference)"),
    ("Persistence", "Bernoulli", "DEL", 0, "Persistence vs Bernoulli, DEL (claimed: no difference)"),
]


def all_metrics(S, R):
    return {p: {m: K.metric(S[p], m, R) for m in METRICS} for p in POLS}


def counts(S, R, ph=None):
    """Counts per run used by the cost. ph = None (paper definition) or (f, g): unsupported proxy-ticks shown without a
    warning (weight f, as an unwarned stale tick) and with a warning (weight a, as any warning) - see s142."""
    out = {}
    for p in POLS:
        A0 = S[p]["UNW_all"] / R; W = (S[p]["NUIS_F"] + S[p]["OOFA"]) / R; D = S[p]["DEL"] / R
        if ph is not None:
            f, g = ph
            A0 = A0 + f * S[p]["ns_t_unw"] / R
            W = W + g * S[p]["ns_t_warn"] / R
        out[p] = (A0, W, D)
    return out


def winners(cnt, d, agrid, pols=None):
    """(B, len(agrid)) index of the cheapest policy in `pols`."""
    pols = pols or K.COST_POLS
    A = np.stack([cnt[p][0] + d * cnt[p][2] for p in pols], 0)            # (P, B)
    W = np.stack([cnt[p][1] for p in pols], 0)
    cost = A[:, :, None] + W[:, :, None] * agrid[None, None, :]          # (P, B, nA)
    return np.argmin(cost, 0), pols


def seq_of(win_row, pols, agrid):
    seq = []
    for a, w in zip(agrid, win_row):
        if not seq or seq[-1][1] != pols[w]:
            seq.append([float(a), pols[w]])
    return seq


def breakeven(cnt, x, y, d):
    """a at which cost_x = cost_y (x cheaper below if W_x < W_y ...): (A_y - A_x) / (W_x - W_y)."""
    Ax = cnt[x][0] + d * cnt[x][2]; Ay = cnt[y][0] + d * cnt[y][2]
    dw = cnt[x][1] - cnt[y][1]
    return np.where(np.abs(dw) > 1e-12, (Ay - Ax) / np.where(np.abs(dw) > 1e-12, dw, 1.0), np.nan)


def pareto_mean(M, pols, objs):
    """(B, P) bool: efficient on the means of each draw."""
    V = np.stack([np.stack([M[p][o] for o in objs], -1) for p in pols], 1)   # (B, P, O)
    Bn, P, O = V.shape
    eff = np.ones((Bn, P), bool)
    for i in range(P):
        for j in range(P):
            if i == j:
                continue
            le = (V[:, j] <= V[:, i] + 1e-9).all(-1); lt = (V[:, j] < V[:, i] - 1e-9).any(-1)
            eff[:, i] &= ~(le & lt)
    return eff


def sig_dominance(Mb, Mp, pols, objs):
    """Paper rule with bootstrap intervals: q dominates p if no objective has q - p > 0 (point) and at least one has
    the 95 % interval of q - p entirely below 0. Returns {p: [dominators]}."""
    out = {}
    for p in pols:
        dom = []
        for q in pols:
            if q == p:
                continue
            ok, strict = True, False
            for o in objs:
                d0 = float(Mp[q][o][0] - Mp[p][o][0])
                lo, hi = K.pct(Mb[q][o] - Mb[p][o])
                if d0 > 1e-9:
                    ok = False; break
                if d0 < -1e-9 and np.isfinite(hi) and hi < 0:
                    strict = True
            if ok and strict:
                dom.append(q)
        out[p] = dom
    return out


def analyse(sim, cond, ph=None, log=print, tag="paper"):
    """Everything for one condition: returns dict of arrays and tables."""
    d = sim[cond]; R = d["R"]
    X = K.big_matrix(d["acc"], d["un"], R)
    sup, phc = sim["clusters_sup"], sim["clusters_ph"]
    st_lab = K.strata(d["acc"], sup, phc)
    fl_lab = np.array([a for a, _ in sup] + [a for a, _ in phc])
    res = {"R": R, "st_lab": st_lab, "fl_lab": fl_lab}
    WCp, WRp = K.weights("point", st_lab, fl_lab, R)
    res["S_point"] = K.weighted_sums(X, WCp, WRp)
    schemes = ["pass", "hier"]
    for sc in schemes:
        WC, WR = K.weights(sc, st_lab, fl_lab, R)
        res["S_" + sc] = K.weighted_sums(X, WC, WR)
    WC, WR, fl = K.lofo_weights(st_lab, fl_lab, R)
    res["S_lofo"] = K.weighted_sums(X, WC, WR); res["lofo_flights"] = fl
    if R > 1:                                                             # channel-only: one rollout per 'draw'
        res["S_chan"] = K.weighted_sums(X, np.repeat(WCp, R, 0), np.eye(R))
    for key in [k for k in list(res) if k.startswith("S_")]:
        res["M" + key[1:]] = all_metrics(res[key], R)
        # PH extra metrics (proxy-seconds per run of unsupported entities within 215 m)
        for p in POLS:
            Sp = res[key][p]
            for u in ("s_unw", "s_warn", "s_sh", "t_unw", "t_warn", "t_sh"):
                for cls in ("ns", "ph", "dup"):
                    res["M" + key[1:]][p][f"{cls}_{u}"] = Sp[f"{cls}_{u}"] / R
        res["C" + key[1:]] = counts(res[key], R, ph)
    return res


def fmt(v, nd=2):
    return "" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def pair_rows(res, cond, metrics, tag):
    rows = []
    Mp, Mpa, Mh, Ml = res["M_point"], res["M_pass"], res["M_hier"], res["M_lofo"]
    Mc = res.get("M_chan")
    for q in POLS:
        for p in POLS:
            if q == p:
                continue
            for m in metrics:
                d0 = float(Mp[q][m][0] - Mp[p][m][0])
                lo, hi = K.pct(Mpa[q][m] - Mpa[p][m]); lh, hh = K.pct(Mh[q][m] - Mh[p][m])
                lf = Ml[q][m] - Ml[p][m]
                if Mc is not None:
                    dc = Mc[q][m] - Mc[p][m]; dc = dc[np.isfinite(dc)]
                    hw = float(sst.t.ppf(0.975, len(dc) - 1) * dc.std(ddof=1) / math.sqrt(len(dc))) if len(dc) > 1 else 0.0
                    cl, chh = float(dc.mean()) - hw, float(dc.mean()) + hw
                else:
                    cl = chh = np.nan
                rows.append({"variant": tag, "condition": cond, "policy_q": q, "policy_p": p, "metric": m, "diff_q_minus_p": round(d0, 4),
                             "channel_ci_lo": round(cl, 4) if np.isfinite(cl) else "", "channel_ci_hi": round(chh, 4) if np.isfinite(chh) else "",
                             "pass_ci_lo": round(lo, 4) if np.isfinite(lo) else "", "pass_ci_hi": round(hi, 4) if np.isfinite(hi) else "",
                             "hier_ci_lo": round(lh, 4) if np.isfinite(lh) else "", "hier_ci_hi": round(hh, 4) if np.isfinite(hh) else "",
                             **{f"lofo_wo_{f}": (round(float(v), 4) if np.isfinite(v) else "") for f, v in zip(res["lofo_flights"], lf)}})
    return rows


STRUCTURAL = {("HoldLast", "EpiR1", "UNW_all"), ("HoldLast", "EpiR1", "UNW_loss"), ("Bernoulli", "EpiR1", "DEL"),
              ("Bernoulli", "HoldLast", "UNW_all"), ("EpiPD", "EpiR1", "NUIS_F"), ("EpiPD", "EpiR1", "UNW_all"),
              ("AoI2", "AoI30", "DEL"), ("AoI30", "AoI2", "OOFA")}


def claim_eval(res, q, p, m, sgn):
    Mp, Mpa, Mh, Ml = res["M_point"], res["M_pass"], res["M_hier"], res["M_lofo"]
    d0 = float(Mp[q][m][0] - Mp[p][m][0])
    lo, hi = K.pct(Mpa[q][m] - Mpa[p][m]); lh, hh = K.pct(Mh[q][m] - Mh[p][m])
    lf = Ml[q][m] - Ml[p][m]; lf = lf[np.isfinite(lf)]
    Mc = res.get("M_chan")
    if Mc is not None:
        dc = Mc[q][m] - Mc[p][m]; dc = dc[np.isfinite(dc)]
        hw = float(sst.t.ppf(0.975, len(dc) - 1) * dc.std(ddof=1) / math.sqrt(len(dc))) if len(dc) > 1 else 0.0
        cl, ch = float(dc.mean()) - hw, float(dc.mean()) + hw
    else:
        cl = ch = np.nan
    if sgn == 0:                                                          # claim of no difference
        chan_ok = (not np.isfinite(cl)) or (cl <= 0 <= ch)
        surv = (lo <= 0 <= hi); rob = (lh <= 0 <= hh)
        lofo_ok = True
    else:
        exc = lambda a, b: (a > 0) if sgn > 0 else (b < 0)  # noqa: E731
        chan_ok = (not np.isfinite(cl)) or exc(cl, ch)
        lofo_ok = bool(len(lf) and np.all(np.sign(lf) == sgn))
        surv = exc(lo, hi) and lofo_ok; rob = surv and exc(lh, hh)
    return dict(diff=d0, chan=(cl, ch), pas=(lo, hi), hier=(lh, hh), lofo=(float(lf.min()) if len(lf) else np.nan, float(lf.max()) if len(lf) else np.nan),
                lofo_sign_ok=lofo_ok, chan_ok=chan_ok, survives=bool(surv), robust=bool(rob))


def cost_tables(res, cond, tag, log):
    """Break-evens with intervals, winner sequences and cheapest-probabilities."""
    rows, prow = [], []
    Cp = res["C_point"]
    for d in DGRID:
        w, pols = winners(Cp, d, AGRID)
        seq81 = seq_of(w[0], pols, AGRID)
        wf, _ = winners(Cp, d, AFINE)
        seqf = seq_of(wf[0], pols, AFINE)
        # exact breaks between consecutive point winners
        exact = []
        for (a1, x), (a2, y) in zip(seqf[:-1], seqf[1:]):
            exact.append((x, y, float(breakeven(Cp, x, y, d)[0])))
        rows.append({"variant": tag, "condition": cond, "d": d, "kind": "point_sequence_s120_grid",
                     "value": json.dumps(seq81), "pass_ci": "", "hier_ci": "", "lofo": ""})
        for x, y, a0 in exact:
            r = {"variant": tag, "condition": cond, "d": d, "kind": f"breakeven {x}->{y}", "value": round(a0, 4)}
            for sc in ("pass", "hier"):
                v = breakeven(res["C_" + sc], x, y, d)
                lo, hi = K.pct(v)
                r[sc + "_ci"] = f"[{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else ""
                # probability that the point sequence segment (x cheapest just below the break, y just above) holds
                wb, pb = winners(res["C_" + sc], d, np.array([a0 / 1.15, a0 * 1.15]))
                r[sc + "_P_x_below_y_above"] = round(float(np.mean((np.array(pb)[wb[:, 0]] == x) & (np.array(pb)[wb[:, 1]] == y))), 3)
            lv = breakeven(res["C_lofo"], x, y, d)
            r["lofo"] = "; ".join(f"w/o {f}: {v:.3f}" for f, v in zip(res["lofo_flights"], lv))
            rows.append(r)
        # cheapest probabilities at probe values
        for sc in ("pass", "hier"):
            wb, pb = winners(res["C_" + sc], d, np.array(A_PROBE))
            for ia, a in enumerate(A_PROBE):
                pr = {"variant": tag, "condition": cond, "scheme": sc, "d": d, "a": a,
                      "point_cheapest": pols[int(winners(Cp, d, np.array([a]))[0][0, 0])]}
                for i, p in enumerate(pb):
                    pr["P_" + p] = round(float(np.mean(wb[:, ia] == i)), 3)
                prow.append(pr)
        # LOFO sequences
        wl, _ = winners(res["C_lofo"], d, AGRID)
        for f, wr in zip(res["lofo_flights"], wl):
            rows.append({"variant": tag, "condition": cond, "d": d, "kind": f"lofo_sequence_wo_{f}", "value": json.dumps(seq_of(wr, pols, AGRID)),
                         "pass_ci": "", "hier_ci": "", "lofo": ""})
    # the four named break-evens of the paper (independent of d for the first three; AoI30-rule at d = 0.1)
    named = [("EpiR1", "HoldLast", 1.0), ("EpiPD", "HoldLast", 1.0), ("EpiPD", "EpiR1", 1.0), ("AoI30", "EpiR1", 0.1)]
    for x, y, d in named:
        a0 = float(breakeven(Cp, x, y, d)[0])
        r = {"variant": tag, "condition": cond, "d": d, "kind": f"named {x} vs {y}", "value": round(a0, 4)}
        for sc in ("pass", "hier"):
            lo, hi = K.pct(breakeven(res["C_" + sc], x, y, d)); r[sc + "_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        r["lofo"] = "; ".join(f"w/o {f}: {v:.3f}" for f, v in zip(res["lofo_flights"], breakeven(res["C_lofo"], x, y, d)))
        rows.append(r)
    return rows, prow


def pareto_rows(res, cond, tag, objs=OBJ4, olab="4obj"):
    out = []
    effp = pareto_mean(res["M_point"], POLS, objs)[0]
    sd = {sc: sig_dominance(res["M_" + sc], res["M_point"], POLS, objs) for sc in ("pass", "hier")}
    sdc = None
    if "M_chan" in res:
        # paper rule with the channel t-interval (s84.pareto_flags_sig), for reference
        sdc = {}
        for p in POLS:
            dom = []
            for q in POLS:
                if q == p:
                    continue
                ok, strict = True, False
                for o in objs:
                    dd = res["M_chan"][q][o] - res["M_chan"][p][o]; dd = dd[np.isfinite(dd)]
                    m = float(dd.mean()); hw = float(sst.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / math.sqrt(len(dd)))
                    if m > 1e-9:
                        ok = False; break
                    if m < -1e-9 and m + hw < 0:
                        strict = True
                if ok and strict:
                    dom.append(q)
            sdc[p] = dom
    for sc in ("pass", "hier"):
        eff = pareto_mean(res["M_" + sc], POLS, objs)
        V = {p: np.stack([res["M_" + sc][p][o] for o in objs], -1) for p in POLS}
        for i, p in enumerate(POLS):
            dsh = {q: float(np.mean((V[q] <= V[p] + 1e-9).all(-1) & (V[q] < V[p] - 1e-9).any(-1))) for q in POLS if q != p}
            qmax = max(dsh, key=dsh.get)
            out.append({"top_dominator": qmax if dsh[qmax] > 0 else "", "share_dominated_by_top": round(dsh[qmax], 3), "variant": tag, "condition": cond, "objectives": olab, "scheme": sc, "policy": p, "efficient_point": bool(effp[i]),
                        "share_draws_efficient": round(float(eff[:, i].mean()), 3),
                        "sig_dominated_by": "|".join(sd[sc][p]), "sig_dominated_by_channel_ci": "|".join(sdc[p]) if sdc else ""})
    return out


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    log, fh = K.logger("s141.log")
    t0 = time.time()
    sim = K.load_sim()
    R_ = {c: analyse(sim, c, None, log) for c in ("Ccal", "Ccell", "C0")}
    # ---- point check against the paper's cost analysis and tables
    Cp = R_["Ccal"]["C_point"]
    chk = {"Ccal_breakeven_EpiR1_vs_HoldLast": round(float(breakeven(Cp, "EpiR1", "HoldLast", 1.0)[0]), 3),
           "Ccal_breakeven_EpiPD_vs_HoldLast": round(float(breakeven(Cp, "EpiPD", "HoldLast", 1.0)[0]), 3),
           "Ccal_breakeven_EpiPD_vs_EpiR1": round(float(breakeven(Cp, "EpiPD", "EpiR1", 1.0)[0]), 3),
           "Ccell_breakeven_EpiR1_vs_HoldLast": round(float(breakeven(R_["Ccell"]["C_point"], "EpiR1", "HoldLast", 1.0)[0]), 3)}
    ref = json.loads((K.EVID.parent / "tables" / "paper_cost_analysis.json").read_text(encoding="utf-8"))
    chk["paper_cost_analysis_json"] = {k: v for k, v in ref.items() if "breakeven" in k}
    for d in DGRID:
        w, pols = winners(Cp, d, AGRID)
        chk[f"Ccal_seq_d={d}_equals_s120"] = seq_of(w[0], pols, AGRID) == ref["winners"][f"Ccal|d={d}"]
        w, pols = winners(R_["Ccell"]["C_point"], d, AGRID)
        chk[f"Ccell_seq_d={d}_equals_s120"] = seq_of(w[0], pols, AGRID) == ref["winners"][f"Ccell|d={d}"]
    chk["Ccal_UNW_EpiR1_point"] = round(float(R_["Ccal"]["M_point"]["EpiR1"]["UNW_all"][0]), 4)
    # between-pass marginal CI of the rule's NUIS with this engine vs s84 (different stratification: indicative)
    chk["Ccal_NUIS_EpiR1_pass_ci_this_engine"] = [round(v, 3) for v in K.pct(R_["Ccal"]["M_pass"]["EpiR1"]["NUIS_F"])]
    for k, v in chk.items():
        log(f"check {k}: {v}")
    # ---- pairs
    prs = []
    for c in ("Ccal", "Ccell", "C0"):
        prs += pair_rows(R_[c], c, METRICS, "paper")
    write_csv(K.TABLES / "t_t5_pairs.csv", prs)
    # ---- claims
    crow = []
    for c in ("Ccal", "Ccell"):
        for q, p, m, sg, txt in CLAIMS:
            e = claim_eval(R_[c], q, p, m, sg)
            crow.append({"condition": c, "claim": txt, "policy_q": q, "policy_p": p, "metric": m, "claimed_sign": sg,
                         "sign_by_construction": (q, p, m) in STRUCTURAL,
                         "diff_q_minus_p": round(e["diff"], 3),
                         "channel_ci": f"[{e['chan'][0]:.3f}, {e['chan'][1]:.3f}]" if np.isfinite(e["chan"][0]) else "",
                         "pass_ci": f"[{e['pas'][0]:.3f}, {e['pas'][1]:.3f}]", "hier_ci": f"[{e['hier'][0]:.3f}, {e['hier'][1]:.3f}]",
                         "lofo_range": f"[{e['lofo'][0]:.3f}, {e['lofo'][1]:.3f}]", "lofo_sign_kept": e["lofo_sign_ok"],
                         "channel_supports_claim": e["chan_ok"], "survives_pass_and_lofo": e["survives"], "robust_hier": e["robust"]})
    write_csv(K.TABLES / "t_t5_claims.csv", crow)
    L = ["% generated by evidence_20261028/scripts/s141_t5_uncertainty.py (agent T5): paired differences q - p on the calibrated link",
         r"\begin{tabular}{@{}llrlllcc@{}}", r"\toprule",
         r"Comparison & Measure & $\Delta$ & Channel CI & Between passes & Hierarchical & LOFO range & Survives \\", r"\midrule"]
    ML = {"UNW_all": "UNW", "UNW_loss": r"UNW$_\mathrm{loss}$", "NUIS_F": "NUIS", "OOFA": "OOFA", "DEL": "DEL"}
    for r in crow:
        if r["condition"] != "Ccal":
            continue
        sv = ("yes" if r["survives_pass_and_lofo"] else "no") + (r"$^\ast$" if r["robust_hier"] else "")
        if r["claimed_sign"] == 0:
            sv = "equal" if r["survives_pass_and_lofo"] else "differ"
        sv += r"$^\dagger$" if r["sign_by_construction"] else ""
        L.append(f"{LAB[r['policy_q']]} $-$ {LAB[r['policy_p']]} & {ML[r['metric']]} & {r['diff_q_minus_p']:.2f} & {r['channel_ci']} & {r['pass_ci']} & "
                 f"{r['hier_ci']} & {r['lofo_range']} & {sv} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (K.TABLES / "t_t5_claims.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    # ---- Pareto
    par = []
    for c in ("Ccal", "Ccell"):
        par += pareto_rows(R_[c], c, "paper")
    write_csv(K.TABLES / "t_t5_pareto_boot.csv", par)
    # ---- per-pass contributions (Ccal, counts per run): where the differences come from
    d = sim["Ccal"]; ppr = []
    for i, (fid, pid) in enumerate(sim["clusters_sup"]):
        a = d["acc"]
        if a["EpiR1"]["n_U"][0, i] == 0:
            continue
        r = {"flight_id": fid, "support": pid, "n_U": int(a["EpiR1"]["n_U"][0, i]), "n_F": int(a["EpiR1"]["n_F"][0, i]),
             "n_Fpost_mean": round(float(a["EpiR1"]["n_Fpost"][:, i].mean()), 2), "n_O": int(a["EpiR1"]["n_O"][0, i])}
        for p in ("HoldLast", "EpiR1", "EpiPD", "Bernoulli", "AoI30"):
            for k in ("UNW_all", "NUIS_F", "OOFA", "DEL"):
                r[f"{p}_{k}"] = round(float(a[p][k][:, i].mean()), 2)
        ppr.append(r)
    write_csv(K.TABLES / "t_t5_per_pass.csv", ppr)
    # ---- costs
    brow, prow = [], []
    for c in ("Ccal", "Ccell"):
        a, b = cost_tables(R_[c], c, "paper", log); brow += a; prow += b
    write_csv(K.TABLES / "t_t5_breakeven.csv", brow)
    write_csv(K.TABLES / "t_t5_cheapest_prob.csv", prow)
    L = ["% generated by evidence_20261028/scripts/s141_t5_uncertainty.py (agent T5): break-even warning weights a",
         r"\begin{tabular}{@{}llrll@{}}", r"\toprule", r"Link & Break-even & $a^\ast$ & Between passes & Hierarchical \\", r"\midrule"]
    for r in brow:
        if r["kind"].startswith("named"):
            x, _, y = r["kind"][6:].partition(" vs ")
            L.append(f"{r['condition']} & {LAB[x]} / {LAB[y]}" + (f" ($d={r['d']:g}$)" if r["d"] != 1.0 else "") +
                     f" & {r['value']:.3f} & {r['pass_ci']} & {r['hier_ci']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (K.TABLES / "t_t5_breakeven.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = {"script": "s141_t5_uncertainty.py", "agent": "T5", "B": K.NB, "seeds": K.SEEDS, "checks": chk,
            "strata_sizes": {s: int((R_["Ccal"]["st_lab"] == s).sum()) for s in ("supF", "supO", "ph", "none")},
            "flights": R_["Ccal"]["lofo_flights"],
            "inputs_sha256": {"T5/s140_sim.pkl": K.sha256(K.T5 / "s140_sim.pkl")}, "runtime_s": round(time.time() - t0, 1)}
    (K.TABLES / "t_t5_meta_uncertainty.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", meta["runtime_s"], "s")
    fh.close()


if __name__ == "__main__":
    main()
