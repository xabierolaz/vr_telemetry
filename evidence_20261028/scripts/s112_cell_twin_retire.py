# -*- coding: utf-8 -*-
"""S112 (agent R) - SYNTHETIC SUPPORT RETIREMENTS (rule of s85, unchanged) under the cellular-trace condition.

The retirement rule, events, per-rollout feeds, event measures and summaries are those of s85_twinB_retire (imported:
draw, feeds, event_measures, summarise; rule fixed in the s85 docstring, seeds default_rng(850000 + r), 4 of the 7
discovered passes per rollout, 200 events). The same 200 events are used under every link condition (CRN).
Conditions: C0 (50 lossless rollouts, as s85), Ccal (as s85; recomputed and checked against t_twinB_retire.csv), Ccell
(s110, DUCC pooled) and Ccell_C (s110, DUCC site C).
Usage: PY s112_cell_twin_retire.py   (from evidence_20261028/scripts/)
Outputs: tables/t_cell_twin_retire.csv/.tex, t_cell_twin_meta_retire.json; local_data/evidence_20261028/R/s112.log
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402
import s84_twinB_main as M  # noqa: E402
import s85_twinB_retire as R5  # noqa: E402
import s110_cell_channels as CC  # noqa: E402

RDIR = B.HEAVY / "R"


def main():
    RDIR.mkdir(parents=True, exist_ok=True)
    log, fh = B.logger(RDIR / "s112.log")
    t0 = time.time()
    TL, _ = B.load_blind("dt0", log=log)
    TLs = B.support_feed_TL(TL)
    pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
    cal = B.calibration(log)
    R = C.N_MC
    U, ev = R5.draw(TL, R)
    log(f"{len(ev)} retirement events; units {len(U)} (eligible {sum(u['eligible'] for u in U)})")
    Fr, incl = R5.feeds(TL, ev, R)
    cfg = dict(C.BASE_CFG)
    pols = C.POLICIES
    conds = [("C0", 0.0, 1.0, C.channel_T(TL, 0.0, 1.0, R))] + B.conditions(TL, cal, ("Ccal",))
    for cn in ("Ccell", "Ccell_C"):
        mk, pe = CC.twin_masks(TL, cn, R)
        conds.append((cn, pe, float("nan"), mk))
    sim0 = B.sim_blind(TL, conds[0][3], cfg, pdp, PDg, Fr=Fr, keep_hv=False)
    out, rows = {}, []
    for lab, p, TB, masks in conds:
        sim = sim0 if lab == "C0" else B.sim_blind(TL, masks, cfg, pdp, PDg, Fr=Fr, keep_hv=False)
        acc = B.score(TL, sim, sim0, pols=pols, incl=incl)
        pr = {pol: B.per_rollout(acc[pol]) for pol in pols}
        sm = R5.summarise(R5.event_measures(TL, sim, ev, pols), ev, R)
        out[lab] = dict(pr=pr, sm=sm, p=p)
        log(f"{lab}: done ({time.time() - t0:.0f} s)")
    for lab, o in out.items():
        means = {pol: {"UNW_all": float(np.nanmean(o["pr"][pol]["UNW_all"])), "NUIS_F": float(np.nanmean(o["pr"][pol]["NUIS_F"])),
                       "OOFA": float(np.nanmean(o["pr"][pol]["OOFA"])), "DEL": float(np.nanmean(o["pr"][pol]["DEL"])),
                       "FP": float(np.mean(o["sm"][pol]["per"]["fp_tot"])), "FPin": float(np.mean(o["sm"][pol]["per"]["fp_in"]))} for pol in pols}
        f5 = M.pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL", "FP"])
        f5i = M.pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL", "FPin"])
        o["flags"] = (f5, f5i)
        for pol in pols:
            per = o["sm"][pol]["per"]; pl = o["sm"][pol]["pooled"]
            row = {"condition": lab, "realised_datagram_loss_pct": round(100 * o["p"], 4), "policy": pol, "label": C.POL_LABEL[pol]}
            for k in ("fp_in", "fp_out", "fp_tot", "fp_any", "warn_s", "warned", "deleted", "detected", "detected_obs"):
                row[k] = C.fmt_ci(per[k], 1)
                row[k + "_mean"] = round(float(np.nanmean(per[k])), 3)
            row.update({k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else v) for k, v in pl.items()})
            for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "live_F_post"):
                row["static_" + k] = C.fmt_ci(o["pr"][pol][k], 2)
                row["static_" + k + "_mean"] = round(float(np.nanmean(o["pr"][pol][k])), 3)
            row["pareto_5obj_FP"] = f5[pol]; row["pareto_5obj_FPin"] = f5i[pol]
            rows.append(row)
    with (B.TABLES / "t_cell_twin_retire.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # check Ccal / C0 against T4's s85 table
    import pandas as pd
    t4 = pd.read_csv(B.TABLES / "t_twinB_retire.csv")
    chk = {}
    for lab in ("Ccal", "C0"):
        a = t4[t4.condition == lab].set_index("policy")
        b = pd.DataFrame([r for r in rows if r["condition"] == lab]).set_index("policy")
        ks = ["fp_in_mean", "fp_out_mean", "fp_tot_mean", "detected_mean", "static_DEL_mean", "static_UNW_all_mean"]
        chk[lab] = float(max((a.loc[b.index, k].astype(float) - b[k].astype(float)).abs().max() for k in ks))
    log("check vs t_twinB_retire.csv (max abs diff):", chk)
    LAB = {"C0": "Lossless", "Ccal": "Ccal (GE, C2 uplink)", "Ccell": "Ccell (DUCC LTE, pooled)", "Ccell_C": "Ccell\\_C (DUCC LTE, site C)"}
    L = ["% generated by evidence_20261028/scripts/s112_cell_twin_retire.py (s85 rule; blind track identity)",
         r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
         r"Policy & \multicolumn{3}{c}{False presence after retirement (s/event)} & Warned & Deleted & Detected & Detected, obs. & TTW, obs. & UNW & DEL \\",
         r"\cmidrule(lr){2-4} & in FoV & out of FoV & any member & (\%) & (\%) & (\%) & (\%) & median (s) & (\% $U_F$) & (\% $U$) \\"]
    fm = lambda v: "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.1f}"  # noqa: E731
    for lab in ("Ccell", "Ccell_C", "Ccal", "C0"):
        o = out[lab]
        L += [r"\midrule", rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{LAB[lab]}: {o['sm']['EpiR1']['pooled']['n_events']} retirements, "
              rf"{o['sm']['EpiR1']['pooled']['n_observable']} observable}}}} \\"]
        f5, _ = o["flags"]
        for pol in pols:
            r = next(x for x in rows if x["condition"] == lab and x["policy"] == pol)
            L.append(f"{C.POL_LABEL[pol]}{r'$^\star$' if f5[pol] else ''} & {r['fp_in']} & {r['fp_out']} & {r['fp_any']} & {r['warned_mean']:.1f} & "
                     f"{r['deleted_mean']:.1f} & {r['detected_mean']:.1f} & {fm(o['sm'][pol]['pooled']['detected_obs_pct'])} & "
                     f"{fm(o['sm'][pol]['pooled']['ttw_median_observable'])} & {r['static_UNW_all']} & {r['static_DEL']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (B.TABLES / "t_cell_twin_retire.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = {"script": "s112_cell_twin_retire.py", "agent": "R", "rule": "s85 (unchanged): default_rng(850000 + r), ceil(7/2) = 4 passes per rollout",
            "n_events": len(ev), "check_vs_t4": chk, "realised_datagram_loss": {lab: o["p"] for lab, o in out.items()},
            "inputs_sha256": {"T4/tracks_dt0.pkl": B.sha(B.T4 / "tracks_dt0.pkl"), "scripts/s85_twinB_retire.py": B.sha(B.SCRIPTS / "s85_twinB_retire.py"),
                              "tables/t_twinB_retire_rule.json": B.sha(B.TABLES / "t_twinB_retire_rule.json")},
            "versions": C.env_versions(), "runtime_s": round(time.time() - t0, 1)}
    (B.TABLES / "t_cell_twin_meta_retire.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", meta["runtime_s"], "s")
    fh.close()


if __name__ == "__main__":
    main()
