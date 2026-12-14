# -*- coding: utf-8 -*-
"""S140 (agent T5) - Core of the policy-uncertainty re-analysis (round 3: REVC-04/05, REVD-06, REVB-09/12).

What it does
  1. Re-simulates the blind-track twin of s83/s84 WITHOUT changing anything (same TL cache T4/tracks_dt0.pkl, same
     P_D fits, same seeds and channel realisations): C0 (lossless), Ccal (GE calibrated, 50 CRN rollouts) and Ccell
     (DUCC LTE pooled, s110.twin_masks, 50 rollouts). Support accumulators are s83.score, verbatim.
  2. Adds what s84 does not keep per cluster: the display time of the entities WITHOUT a surveyed support, per
     cluster and rollout, split by displayed state, within 215 m of the aircraft (held track position, as
     s83.display_tracks):
       * duplicate proxies (surplus member tracks of a support: every displayed member that is not the support's
         representative at that tick) -> attributed to the support's (flight, support) cluster;
       * phantom tracks (farther than 35 m from every support) -> one cluster per (flight, track).
     Keys (ticks and seconds): sh (shown: not ABSENT/DROP), unw (LIVE, OUT_OF_FOV_RETAINED or PENDING, i.e. shown as
     present without a warning), warn (IN_VIEW_UNCONFIRMED), live.
  3. Bootstrap engine shared by s141-s145: one weight matrix over clusters (support passes and phantom tracks) and one
     over rollouts per draw, applied to every policy and accumulator at once, so that every difference, Pareto
     comparison and break-even is computed on the SAME draw (paired). Schemes:
       * 'pass'  : stratified two-stage bootstrap - support clusters with U_F > 0 (16), support clusters with U_F = 0
                   (only out-of-view ticks, 6) and phantom tracks (20) resampled with replacement within their stratum,
                   and the 50 channel rollouts resampled with replacement (the same rollouts for every cluster);
       * 'hier'  : hierarchical - flights (4) with replacement, then the support clusters and phantom tracks of each
                   drawn flight copy with replacement, then the rollouts (conservative; few top-level units);
       * 'lofo'  : leave one flight out (point estimates, 4 cases).
     B = 2000, seed 140140 (pass) / 140141 (hier).
Usage: PY s140_t5_core.py   (runs the simulations, checks them against s84 and writes T5/s140_sim.pkl)
Outputs: local_data/evidence_20261028/T5/s140_sim.pkl, T5/s140_checks.json, T5/s140.log
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402
from common import EVID, HEAVY, sha256  # noqa: E402

T5 = HEAVY / "T5"
TABLES = EVID / "tables"
POLS = C.POLICIES
COST_POLS = [p for p in POLS if p != "EpiR2"]          # as s120.cost_analysis (EpiR2 indistinguishable from EpiR1)
UKEYS = ("t_sh", "t_unw", "t_warn", "t_live", "s_sh", "s_unw", "s_warn", "s_live")
LIVE, RET, WARN, DROP, PEND, ABSENT = B.LIVE, B.RET, B.WARN, B.DROP, B.PEND, B.ABSENT
SEEDS = {"pass": 140140, "hier": 140141}
NB = 2000


def logger(name):
    T5.mkdir(parents=True, exist_ok=True)
    return B.logger(T5 / name)


def setup(log=print):
    TL, rows = B.load_blind("dt0", log=log)
    TLs = B.support_feed_TL(TL)
    pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
    cal = B.calibration(log)
    return TL, rows, pdp, PDg, cal


def masks_for(TL, cal, cond):
    if cond == "C0":
        return B.lossless(TL)
    if cond == "C0R":
        return C.channel_T(TL, 0.0, 1.0, C.N_MC)
    if cond == "Ccal":
        return C.channel_T(TL, cal["p"], cal["TB"], C.N_MC)
    if cond in ("Ccell", "Ccell_C"):
        import s110_cell_channels as CC
        return CC.twin_masks(TL, cond)[0]
    raise ValueError(cond)


# ----------------------------------------------------------------------------------------------
# Clusters
# ----------------------------------------------------------------------------------------------
def cluster_layout(TL):
    """Support clusters in s83.score order (flight order, corridor support order), then phantom tracks."""
    sup = [(tl["fid"], pid) for tl in TL for pid in tl["pids"]]
    ph = [(tl["fid"], f"TRK_{tl['fid']}_{j + 1:02d}") for tl in TL for j in range(tl["n_tr"]) if tl["role"][j] == "phantom"]
    return sup, ph


def unsupported(TL, sim, pols):
    """{pol: {key: (dup (R, K_sup), ph (R, K_ph))}} display of entities without a support, within 215 m."""
    out = {}
    for p in pols:
        dup_l = {k: [] for k in UKEYS}; ph_l = {k: [] for k in UKEYS}
        for tl, f in zip(TL, sim):
            S = f["S"][p]
            R, n, T = S.shape
            P = len(tl["pids"])
            dupc = {k: np.zeros((R, P)) for k in UKEYS}
            phj = [j for j in range(T) if tl["role"][j] == "phantom"]
            phc = {k: np.zeros((R, len(phj))) for k in UKEYS}
            if T:
                dt = np.diff(tl["t"], append=tl["t"][-1] + B.DT)[None, :]
                HV = f["HV1"]
                Dh = np.where(HV >= 0, tl["DV"][np.arange(n)[None, :, None], np.maximum(HV, 0)], np.inf)
                near = Dh <= C.D_NEAR
                st = {"sh": (S != ABSENT) & (S != DROP), "unw": (S == LIVE) | (S == RET) | (S == PEND),
                      "warn": S == WARN, "live": S == LIVE}
                _, _, REP = B.support_view(f, tl, p)
                for k, js in enumerate(tl["sup_set"]):
                    for m_, j in enumerate(js):
                        sur = REP[:, :, k] != m_
                        for nm, m in st.items():
                            mm = m[:, :, j] & near[:, :, j] & sur
                            dupc["t_" + nm][:, k] += mm.sum(1); dupc["s_" + nm][:, k] += (mm * dt).sum(1)
                for c, j in enumerate(phj):
                    for nm, m in st.items():
                        mm = m[:, :, j] & near[:, :, j]
                        phc["t_" + nm][:, c] += mm.sum(1); phc["s_" + nm][:, c] += (mm * dt).sum(1)
            for k in UKEYS:
                dup_l[k].append(dupc[k]); ph_l[k].append(phc[k])
        out[p] = {k: (np.concatenate(dup_l[k], 1), np.concatenate(ph_l[k], 1)) for k in UKEYS}
    return out


def run_condition(TL, masks, sim0, cfg, pdp, PDg, Fr=None):
    sim = sim0 if masks is None else B.sim_blind(TL, masks, cfg, pdp, PDg, alphas=(0.05,), Fr=Fr)
    acc = B.score(TL, sim, sim0, pols=POLS)
    un = unsupported(TL, sim, POLS)
    return sim, acc, un


def big_matrix(acc, un, R):
    """Stack support accumulators and unsupported-display counts into X[pol][key] (R, K_all), K_all = K_sup + K_ph.
    Lossless (R=1) arrays are broadcast to R."""
    X = {}
    for p in POLS:
        Ksup = acc[p]["n_F"].shape[1]; Kph = un[p]["t_sh"][1].shape[1]
        d = {}
        for k, v in acc[p].items():
            v = np.broadcast_to(v, (R, Ksup))
            d[k] = np.concatenate([v, np.zeros((R, Kph))], 1)
        for k in UKEYS:
            a, b = un[p][k]
            a = np.broadcast_to(a, (R, Ksup)); b = np.broadcast_to(b, (R, Kph))
            d["dup_" + k] = np.concatenate([a, np.zeros((R, Kph))], 1)
            d["ph_" + k] = np.concatenate([np.zeros((R, Ksup)), b], 1)
            d["ns_" + k] = d["dup_" + k] + d["ph_" + k]                  # not supported = duplicates + phantoms
        X[p] = d
    return X


# ----------------------------------------------------------------------------------------------
# Bootstrap engine
# ----------------------------------------------------------------------------------------------
def strata(acc, sup, ph):
    nF = acc["EpiR1"]["n_F"][0]; nU = acc["EpiR1"]["n_U"][0]
    s = []
    for i, _ in enumerate(sup):
        s.append("supF" if nF[i] > 0 else ("supO" if nU[i] > 0 else "none"))
    s += ["ph"] * len(ph)
    return np.array(s)


def weights(scheme, st_lab, fl_lab, R, B_=NB, seed=None):
    """Cluster weights WC (B, K) and rollout weights WR (B, R)."""
    K = len(st_lab)
    rng = np.random.default_rng(SEEDS.get(scheme, 0) if seed is None else seed)
    WC = np.zeros((B_, K))
    if scheme == "point":
        return np.ones((1, K)) * (st_lab != "none"), np.ones((1, R))
    if scheme == "pass":
        for s in ("supF", "supO", "ph"):
            ix = np.where(st_lab == s)[0]
            if len(ix):
                WC[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1.0 / len(ix)), size=B_)
    elif scheme == "hier":
        fl = sorted(set(fl_lab), key=list(fl_lab).index)
        for b in range(B_):
            cnt = rng.multinomial(len(fl), np.full(len(fl), 1.0 / len(fl)))
            for f, c in zip(fl, cnt):
                for _ in range(c):
                    for s in ("supF", "supO", "ph"):
                        ix = np.where((fl_lab == f) & (st_lab == s))[0]
                        if len(ix):
                            WC[b, ix] += rng.multinomial(len(ix), np.full(len(ix), 1.0 / len(ix)))
    else:
        raise ValueError(scheme)
    WC[:, st_lab == "none"] = 0.0
    WR = rng.multinomial(R, np.full(R, 1.0 / R), size=B_).astype(float) if R > 1 else np.ones((B_, 1))
    return WC, WR


def lofo_weights(st_lab, fl_lab, R):
    fl = sorted(set(fl_lab), key=list(fl_lab).index)
    WC = np.stack([((fl_lab != f) & (st_lab != "none")).astype(float) for f in fl])
    return WC, np.ones((len(fl), R)), fl


def weighted_sums(X, WC, WR, keys=None):
    """{pol: {key: (B,) sum_r sum_k WR[b,r] X[r,k] WC[b,k]}} / sum(WR) * R  (i.e. totals per run x R)."""
    out = {}
    R = WR.shape[1]
    norm = WR.sum(1) / R                                           # = 1 for multinomial draws
    for p, d in X.items():
        out[p] = {}
        for k, v in d.items():
            if keys is not None and k not in keys:
                continue
            Y = WR @ v                                             # (B, K)
            out[p][k] = (Y * WC).sum(1) / norm
    return out


RATIO = dict(B.RATIO)
RATIO.update({"UNW_post": ("UNW_all", "n_Fpost"), "NUIS_post": ("NUIS_F", "n_Fpost"), "FF_post": ("FF", "n_Fpost"),
              "UNDISC_F": ("_undiscF", "n_F")})


def metric(Sp, m, R):
    """Derived metric from the weighted sums of one policy (B,)."""
    if m == "_undiscF":
        return Sp["n_F"] - Sp["n_Fpost"]
    if m in RATIO:
        a, b = RATIO[m]
        num = metric(Sp, a, R) if a.startswith("_") else Sp[a]
        den = Sp[b]
        return np.where(den > 0, 100.0 * num / np.maximum(den, 1e-12), np.nan)
    if m.startswith("cnt_"):                                       # count per run (mean over rollouts)
        return Sp[m[4:]] / R
    raise KeyError(m)


def pct(x, q=(2.5, 97.5)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 10:
        return (np.nan, np.nan)
    return tuple(float(v) for v in np.percentile(x, q))


def load_sim():
    with (T5 / "s140_sim.pkl").open("rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------------------------
# main: run and check
# ----------------------------------------------------------------------------------------------
def main():
    log, fh = logger("s140.log")
    t0 = time.time()
    TL, rows, pdp, PDg, cal = setup(log)
    cfg = dict(C.BASE_CFG)
    sup, ph = cluster_layout(TL)
    m0 = masks_for(TL, cal, "C0")
    sim0 = B.sim_blind(TL, m0, cfg, pdp, PDg, alphas=(0.05,))
    out = {"clusters_sup": sup, "clusters_ph": ph, "cal": cal, "P_D_global": PDg}
    _, acc0, un0 = run_condition(TL, None, sim0, cfg, pdp, PDg)
    out["C0"] = dict(acc=acc0, un=un0, R=1)
    for cond in ("Ccal", "Ccell"):
        masks = masks_for(TL, cal, cond)
        _, acc, un = run_condition(TL, masks, sim0, cfg, pdp, PDg)
        out[cond] = dict(acc=acc, un=un, R=len(masks))
        log(f"{cond}: done ({time.time() - t0:.0f} s)")
    # ------------- checks against s84 (support accumulators) and the display-class table (unsupported display)
    chk = {}
    with (B.T4 / "s84_acc.pkl").open("rb") as f:
        ref = pickle.load(f)
    for cond in ("C0", "Ccal"):
        worst = 0.0
        for p in POLS:
            for k in B.ACC_KEYS:
                worst = max(worst, float(np.max(np.abs(np.asarray(ref[cond]["acc"][p][k], float) - np.asarray(out[cond]["acc"][p][k], float)))))
        chk[f"max_abs_diff_acc_vs_s84_{cond}"] = worst
    import csv
    dc = list(csv.DictReader((TABLES / "t_twinB_display_classes.csv").open(encoding="utf-8")))
    worst = 0.0; nchk = 0
    for r in dc:
        if r["condition"] not in ("C0", "Ccal") or r["class"] not in ("duplicate", "phantom"):
            continue
        u = out[r["condition"]]["un"][r["policy"]]["s_sh"]
        v = u[0] if r["class"] == "duplicate" else u[1]
        mine = float(np.mean(v.sum(1)))
        worst = max(worst, abs(mine - float(r["proxy_s_215"]))); nchk += 1
    chk["max_abs_diff_unsupported_proxy_s_215_vs_t_twinB_display_classes"] = round(worst, 6)
    chk["n_display_rows_checked"] = nchk
    cc = list(csv.DictReader((TABLES / "t_cell_twin_main.csv").open(encoding="utf-8")))
    worst = 0.0; nchk = 0
    for r in cc:
        if r.get("condition") != "Ccell" or r.get("metric") not in ("UNW_all", "NUIS_F", "OOFA", "DEL"):
            continue
        x = B.per_rollout(out["Ccell"]["acc"][r["policy"]])[r["metric"]]
        worst = max(worst, abs(float(np.nanmean(x)) - float(r["mean_rollouts"]))); nchk += 1
    chk["max_abs_diff_Ccell_means_vs_t_cell_twin_main"] = round(worst, 6); chk["n_Ccell_rows_checked"] = nchk
    chk["n_support_clusters"] = len(sup); chk["n_phantom_clusters"] = len(ph)
    chk["runtime_s"] = round(time.time() - t0, 1)
    chk["inputs_sha256"] = {"T4/tracks_dt0.pkl": sha256(B.T4 / "tracks_dt0.pkl"), "T4/s84_acc.pkl": sha256(B.T4 / "s84_acc.pkl"),
                            "scripts/s83_twinB_core.py": sha256(SCRIPTS / "s83_twinB_core.py")}
    for k, v in chk.items():
        log(f"check {k}: {v}")
    with (T5 / "s140_sim.pkl").open("wb") as f:
        pickle.dump(out, f)
    (T5 / "s140_checks.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    fh.close()


if __name__ == "__main__":
    main()
