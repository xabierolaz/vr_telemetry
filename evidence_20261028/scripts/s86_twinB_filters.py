# -*- coding: utf-8 -*-
"""S86 (agent T4) - Tuning of the existence filters (REVB-07): gamma_warn x ground margin, blind track identity.

Grid (fixed before running): gamma_warn in {0.5, 0.8, 0.95} x ground-side frustum margin delta in {0, 4, 8} deg, for the
Bernoulli existence filter and the persistence filter (gamma_drop = 0.05, P_FA = 0.01, lambda = 1/600 s^-1 unchanged).
The margin is a ground-side parameter of every visibility-gated policy, so the contract and Epistemic-PD are reported at
each margin too (they do not depend on gamma_warn). The reference frustum of the metrics stays at 4 deg.
Links: Ccal (50 CRN rollouts, s84 seeds) with its lossless counterfactual. For each point: the static metrics of s84
(UNW, UNW_loss, NUIS, OOFA, DEL, AoII) and the s85 retirement measures (same retirement draws, rule of s85).
Also, to check REVB-07 as the reviewer stated it (dense_G, reprojection identity; 'OOFA of the Bernoulli filter falls to
~0.3 % with delta = 0'), the same margin points are simulated on the dense_G feed with the unmodified s30 simulator.
Usage: PY s86_twinB_filters.py    (from evidence_20261028/scripts/)
Outputs: tables/t_twinB_filter_sweep.csv/.tex, t_twinB_meta_filters.json, T4/s86.log
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402
import s84_twinB_main as M  # noqa: E402
import s85_twinB_retire as RT  # noqa: E402

GAMMAS = (0.5, 0.8, 0.95)
MARGINS = (0.0, 4.0, 8.0)
POLS = ["EpiR1", "EpiPD", "Bernoulli", "Persistence"]
STATIC = ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII")


def main():
    log, fh = B.logger(B.T4 / "s86.log")
    t0 = time.time()
    TL, _ = B.load_blind("dt0", log=log)
    TLs = B.support_feed_TL(TL)
    pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
    cal = B.calibration(log)
    R = C.N_MC
    masks = C.channel_T(TL, cal["p"], cal["TB"], R); m0 = B.lossless(TL)
    U, ev = RT.draw(TL, R)
    Fr, incl = RT.feeds(TL, ev, R)
    m0R = C.channel_T(TL, 0.0, 1.0, R)
    rows = []
    for mg in MARGINS:
        for g in GAMMAS:
            cfg = {**C.BASE_CFG, "margin": mg, "gamma_warn": g}
            pols = POLS if g == 0.5 else ["Bernoulli", "Persistence"]
            # static (no retirement)
            sim0 = B.sim_blind(TL, m0, cfg, pdp, PDg, keep_hv=False)
            sim = B.sim_blind(TL, masks, cfg, pdp, PDg, keep_hv=False)
            acc = B.score(TL, sim, sim0, pols=pols)
            # retirements
            sr0 = B.sim_blind(TL, m0R, cfg, pdp, PDg, Fr=Fr, keep_hv=False)
            sr = B.sim_blind(TL, masks, cfg, pdp, PDg, Fr=Fr, keep_hv=False)
            sm = RT.summarise(RT.event_measures(TL, sr, ev, pols), ev, R)
            accr = B.score(TL, sr, sr0, pols=pols, incl=incl)
            for pol in pols:
                pr = B.per_rollout(acc[pol]); prr = B.per_rollout(accr[pol])
                row = {"identity": "blind_tracks", "margin_deg": mg, "gamma_warn": g if pol in ("Bernoulli", "Persistence") else "", "policy": pol}
                for k in STATIC:
                    row[k] = C.fmt_ci(pr[k], 2); row[k + "_mean"] = round(float(np.nanmean(pr[k])), 3)
                for k in ("fp_in", "fp_out", "fp_tot", "detected"):
                    row["retire_" + k] = C.fmt_ci(sm[pol]["per"][k], 1); row["retire_" + k + "_mean"] = round(float(np.mean(sm[pol]["per"][k])), 3)
                row["retire_ttw_median"] = sm[pol]["pooled"]["ttw_median"]; row["retire_ttd_median"] = sm[pol]["pooled"]["ttd_median"]
                for k in ("UNW_all", "NUIS_F", "OOFA", "DEL"):
                    row["retire_static_" + k + "_mean"] = round(float(np.nanmean(prr[k])), 3)
                rows.append(row)
            log(f"blind margin {mg} gamma {g}: Bernoulli OOFA {rows[-2]['OOFA']} DEL {rows[-2]['DEL']} UNW {rows[-2]['UNW_all']} | "
                f"Persistence OOFA {rows[-1]['OOFA']} ({time.time() - t0:.0f} s)")
    # dense_G (reprojection identity) check of REVB-07, unmodified s30 simulator
    pdpG = C.pd_params(TL, "dense"); PDgG = C.pd_global(TL, "dense")
    for mg in MARGINS:
        for g in GAMMAS:
            cfg = {**C.BASE_CFG, "margin": mg, "gamma_warn": g}
            mG = C.metrics(C.simulate(TL, masks, cfg, pdpG, PDgG, alphas=(0.05,)), C.simulate(TL, m0, cfg, pdpG, PDgG, alphas=(0.05,)))
            for pol in (POLS if g == 0.5 else ["Bernoulli", "Persistence"]):
                row = {"identity": "dense_G_reprojection", "margin_deg": mg, "gamma_warn": g if pol in ("Bernoulli", "Persistence") else "", "policy": pol}
                for k in STATIC:
                    row[k] = C.fmt_ci(mG[pol][k], 2); row[k + "_mean"] = round(float(np.nanmean(mG[pol][k])), 3)
                rows.append(row)
        log(f"dense_G margin {mg}: done ({time.time() - t0:.0f} s)")
    # Pareto status of each tuned filter point against the 10 default policies (s84 means, Ccal, 4 objectives)
    import pickle
    base = pickle.loads((B.T4 / "s84_acc.pkl").read_bytes())["Ccal"]["acc"]
    bm = {pol: {k: float(np.nanmean(B.per_rollout(base[pol])[k])) for k in ("UNW_all", "NUIS_F", "OOFA", "DEL")} for pol in C.POLICIES}
    for r in rows:
        if r["identity"] != "blind_tracks":
            continue
        pt = {k: r[k + "_mean"] for k in ("UNW_all", "NUIS_F", "OOFA", "DEL")}
        others = {p: v for p, v in bm.items() if not (p == r["policy"] and r["margin_deg"] == 4.0 and r["gamma_warn"] in ("", 0.5))}
        r["pareto_vs_default_set"] = not any(all(v[o] <= pt[o] + 1e-9 for o in pt) and any(v[o] < pt[o] - 1e-9 for o in pt) for v in others.values())
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (B.TABLES / "t_twinB_filter_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    L = [r"% generated by evidence_20261028/scripts/s86_twinB_filters.py (Ccal, blind track identity; mean [channel CI], 50 rollouts)",
         r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r"Policy & $\delta$ ($^\circ$) & $\gamma_\mathrm{warn}$ & UNW & NUIS & OOFA & DEL & False presence (s/ret.) & Detected ret. (\%) \\", r"\midrule"]
    for pol in ("Bernoulli", "Persistence", "EpiR1"):
        for mg in MARGINS:
            for g in (GAMMAS if pol != "EpiR1" else (0.5,)):
                r = next(x for x in rows if x["identity"] == "blind_tracks" and x["policy"] == pol and x["margin_deg"] == mg and
                         (x["gamma_warn"] == g or pol == "EpiR1"))
                star = r"$^\star$" if r.get("pareto_vs_default_set") else ""
                L.append(f"{C.POL_LABEL[pol]}{star} & {mg:g} & {g if pol != 'EpiR1' else '--'} & {r['UNW_all']} & {r['NUIS_F']} & {r['OOFA']} & {r['DEL']} & "
                         f"{r['retire_fp_tot']} & {r['retire_detected']} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (B.TABLES / "t_twinB_filter_sweep.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = {"script": "s86_twinB_filters.py", "agent": "T4", "grid": {"gamma_warn": GAMMAS, "margin_deg": MARGINS}, "calibration": cal,
            "inputs_sha256": {"T4/tracks_dt0.pkl": B.sha(B.T4 / "tracks_dt0.pkl"), "T4/s84_acc.pkl": B.sha(B.T4 / "s84_acc.pkl")},
            "versions": C.env_versions(), "runtime_s": round(time.time() - t0, 1)}
    (B.TABLES / "t_twinB_meta_filters.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", meta["runtime_s"], "s")
    fh.close()


if __name__ == "__main__":
    main()
