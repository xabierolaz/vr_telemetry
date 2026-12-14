# -*- coding: utf-8 -*-
"""S78 (agent T3) - Real-trace timeline (replaces Fig. 2(d)) and Eq. (5) vs piecewise belief on dense_G, link Ccal.

Reuses, unmodified, the functions of s33_twin2_belief.py (belief_eq5, belief_piecewise, halo_eq6, discrepancy,
fig_timeline) with the s30 core pointed at the dense_G timelines of s73 (s73.stage_core).

Selection rule - FIXED IN THIS DOCSTRING BEFORE ANY dense_G / Ccal TRACE WAS INSPECTED (written 28-10-2026, before
the first run of this script):
  configuration: dense_G feed (s73), channel T with the calibrated condition Ccal (p and T_B read from
  tables/t_channel_calibration.json -> proposed_condition, S2/s36 seed rule 77001 + 100*int(1000 p) + round(1000 T_B),
  50 rollouts), contract R = 1, tau_s = 1 s, margin 4 deg; Epistemic-PD alpha = 0.05 shown alongside.
  Iterate rollout r = 0, 1, ..., 49, then flights in FLIGHT_ORDER, then supports in ground-truth file order.
  Event (a): a tick at which the support is in the true FoV (d <= 215 m), the twin shows IN_FRUSTUM_UNCONFIRMED,
             the delivered age exceeds tau_ref = 1 s and the lossless counterfactual is fresh (a datagram was lost).
  Event (b): a tick at which a stale entity (delivered age > 1 s at both ticks and growing) switches
             OUT_OF_FOV_RETAINED <-> IN_FRUSTUM_UNCONFIRMED.
  Take the first (r, flight, support) with an (a) and a (b) no more than 40 s apart (first (a) in time that has such a
  (b); earliest such (b)); plot [min(t_a, t_b) - 6 s, max(t_a, t_b) + 6 s].   (= the s33 rule, on Ccal.)
  Fallback, declared in advance: if no (r, flight, support) satisfies both events within 40 s, take the first
  (r, flight, support) in the same order with an (a) event, set t_b = t_a and plot [t_a - 6 s, t_a + 6 s].
Outputs (suffix _G): figures/fig_twin2_real_timeline_G.pdf/.png, tables/t_twin2_belief_eq5_vs_piecewise_G.csv,
  t_twin2_meta_belief_G.json; T3/stage_s78/twin2_timeline_selected.csv, s78.log
Usage: PY s78_twinG_timeline.py   (from evidence_20261028/scripts/)
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s73_twinG_feed as T3F  # noqa: E402
import s30_twin2_core as C  # noqa: E402
import s31_twin2_main as S31  # noqa: E402
import s33_twin2_belief as S33  # noqa: E402


def select(sim1, sim0, TL, window=40.0):
    first_a = None
    for r in range(len(sim1[0]["A1"])):
        for fi, (f, f0, tl) in enumerate(zip(sim1, sim0, TL)):
            S = f["S"]["EpiR1"][r]; A = f["A1"][r].astype(float); A0 = f0["A1"][0].astype(float); t = tl["t"]
            inF = f["Vref"] & (f["Dref"] <= C.D_NEAR)
            for j, pid in enumerate(tl["pids"]):
                ev_a = np.where(inF[:, j] & (S[:, j] == C.WARN) & (A[:, j] > C.TAU_REF) & (A0[:, j] <= C.TAU_REF))[0]
                if len(ev_a) and first_a is None:
                    first_a = dict(r=r, fi=fi, fid=tl["fid"], j=j, pid=pid, ka=int(ev_a[0]), kb=int(ev_a[0]), rule="fallback (a) only")
                k = np.arange(1, len(t))
                ok = (A[k, j] > C.TAU_REF) & (A[k - 1, j] > C.TAU_REF) & (A[k, j] > A[k - 1, j])
                sw = ((S[k, j] == C.RET) & (S[k - 1, j] == C.WARN)) | ((S[k, j] == C.WARN) & (S[k - 1, j] == C.RET))
                ev_b = k[ok & sw]
                for ka in ev_a:
                    near = [kb for kb in ev_b if abs(t[kb] - t[ka]) <= window]
                    if near:
                        kb = min(near, key=lambda x: t[x])
                        return dict(r=r, fi=fi, fid=tl["fid"], j=j, pid=pid, ka=int(ka), kb=int(kb), rule="main (a)+(b) within 40 s")
    return first_a


def main():
    t0 = time.time()
    st = T3F.stage_core("s78")
    logf = (st / "s78.log").open("w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); logf.write(s + "\n"); logf.flush()
    cal = S31.load_calibration(SimpleNamespace(calib=None), log)
    TL = C.build_timelines(log=log)
    pdp = C.pd_params(TL, "dense"); PDg = C.pd_global(TL, "dense")
    cfg = dict(C.BASE_CFG)
    sim0 = C.simulate(TL, C.channel_T(TL, 0.0, 1.0, 1), cfg, pdp, PDg, alphas=(0.05,))
    masks1, bursts1 = C.channel_T(TL, cal["p"], cal["TB"], C.N_MC, keep_bursts=True)
    sim1 = C.simulate(TL, masks1, cfg, pdp, PDg, alphas=(0.05,))
    rows = [S33.discrepancy(sim0, TL, S33.LAM0, "lossless (dense_G)"),
            S33.discrepancy(sim1, TL, S33.LAM0, f"Ccal p={cal['p']:.3f}, T_B={cal['TB']:.2f} s (50 CRN, dense_G)")]
    with (C.TABLES / "t_twin2_belief_eq5_vs_piecewise.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        log(r)
    sel = select(sim1, sim0, TL)
    log("selected timeline:", sel, "t_a =", round(float(TL[sel["fi"]]["t"][sel["ka"]]), 2) if sel else None,
        "t_b =", round(float(TL[sel["fi"]]["t"][sel["kb"]]), 2) if sel else None)
    if sel:
        S33.fig_timeline(sel, sim1, sim0, TL, bursts1)
    meta = {"script": "s78_twinG_timeline.py", "agent": "T3", "feed": "dense_G (s73)", "lambda_base": S33.LAM0,
            "kappa": S33.KAPPA, "r_max": S33.RMAX, "v_ifu": S33.V_IFU, "calibration": cal,
            "seed_Ccal": C.channel_seed(cal["p"], cal["TB"]), "selected": sel,
            "t_a_s": float(TL[sel["fi"]]["t"][sel["ka"]]) if sel else None, "t_b_s": float(TL[sel["fi"]]["t"][sel["kb"]]) if sel else None,
            "versions": C.env_versions(), "runtime_s": round(time.time() - t0, 1)}
    (C.TABLES / "t_twin2_meta_belief.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    logf.close()
    T3F.publish(st, "s78_twinG_timeline.py")


if __name__ == "__main__":
    main()
