# -*- coding: utf-8 -*-
"""S145 (agent T5) - Equivalence of the Bernoulli existence filter and the persistence filter (REVD-14).

  (1) Largest |Bernoulli - Persistence| over every objective and condition already published (no new simulation):
      t_twinB_metrics_long.csv (5 links x all metrics, mean over rollouts), t_cell_twin_main.csv (Ccell, Ccell_C),
      t_twinB_retire.csv and t_cell_twin_retire.csv (retirements), t_twinB_filter_sweep.csv (9 tunings),
      t_twinB_sync.csv (dt_sync shifts), t_twinB_display_classes.csv (phantom/duplicate display), T5 tables
      (t_t5_phantom_objective.csv, t_t5_retire.csv).
  (2) Paired per-rollout differences on Ccal (s141 'chan' draws) and between-pass bootstrap intervals (t_t5_pairs.csv).
  (3) State agreement: share of (rollout, tick, track) cells - and of displayed support-ticks within 215 m - in which the
      two filters show the same state, Ccal, re-simulated with s83.sim_blind (same seeds as s84).
Usage: PY s145_t5_bern_pers.py
Outputs: tables/t_t5_bern_pers.csv, t_t5_bern_pers_summary.json; T5/s145.log
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402
import s140_t5_core as K  # noqa: E402

T = K.TABLES


def num(x):
    try:
        v = float(str(x).split(" ")[0].strip('"'))
        return v if np.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def rd(name):
    return list(csv.DictReader((T / name).open(encoding="utf-8")))


def main():
    log, fh = K.logger("s145.log")
    rows = []

    def add(src, key, metric, b, p):
        if b is None or p is None:
            return
        rows.append({"source": src, "key": key, "metric": metric, "bernoulli": b, "persistence": p, "abs_diff": round(abs(b - p), 4)})
    # (1a) long metrics
    L = rd("t_twinB_metrics_long.csv")
    idx = {(r["condition"], r["policy"], r["metric"]): r for r in L}
    for (c, p_, m), r in idx.items():
        if p_ == "Bernoulli" and (c, "Persistence", m) in idx:
            add("t_twinB_metrics_long", c, m, num(r["mean"]), num(idx[(c, "Persistence", m)]["mean"]))
    L = rd("t_cell_twin_main.csv")
    idx = {(r["condition"], r["policy"], r["metric"]): r for r in L}
    for (c, p_, m), r in idx.items():
        if p_ == "Bernoulli" and (c, "Persistence", m) in idx and c.startswith("Ccell"):
            add("t_cell_twin_main", c, m, num(r["mean_rollouts"]), num(idx[(c, "Persistence", m)]["mean_rollouts"]))
    for name in ("t_twinB_retire.csv", "t_cell_twin_retire.csv"):
        L = rd(name)
        idx = {(r["condition"], r["policy"]): r for r in L}
        for (c, p_), r in idx.items():
            if p_ != "Bernoulli" or (c, "Persistence") not in idx:
                continue
            q = idx[(c, "Persistence")]
            for m in [k for k in r if k.endswith("_mean") or k.startswith("static_")]:
                if m.startswith("static_") and not m.endswith("_mean"):
                    continue
                add(name[:-4], c, m, num(r[m]), num(q[m]))
    L = rd("t_twinB_filter_sweep.csv")
    idx = {(r["identity"], r["margin_deg"], r["gamma_warn"], r["policy"]): r for r in L}
    for (i, mg, g, p_), r in idx.items():
        if p_ != "Bernoulli" or (i, mg, g, "Persistence") not in idx:
            continue
        q = idx[(i, mg, g, "Persistence")]
        for m in [k for k in r if k.endswith("_mean")]:
            add("t_twinB_filter_sweep", f"{i}|delta={mg}|gamma={g}", m, num(r[m]), num(q[m]))
    L = rd("t_twinB_sync.csv")
    idx = {(r["variant"], r["mode"], r["condition"], r["policy"], r["metric"]): r for r in L}
    for (v, md, c, p_, m), r in idx.items():
        if p_ == "Bernoulli" and (v, md, c, "Persistence", m) in idx:
            add("t_twinB_sync", f"{v}|{md}|{c}", m, num(r["value"]), num(idx[(v, md, c, "Persistence", m)]["value"]))
    L = rd("t_twinB_display_classes.csv")
    idx = {(r["condition"], r["policy"], r["class"]): r for r in L}
    for (c, p_, cl), r in idx.items():
        if p_ == "Bernoulli" and (c, "Persistence", cl) in idx:
            for m in ("proxy_s_215", "share_of_displayed_215"):
                add("t_twinB_display_classes", f"{c}|{cl}", m, num(r[m]), num(idx[(c, "Persistence", cl)][m]))
    for name, keyc in (("t_t5_phantom_objective.csv", ("PH_unwarned_s", "PH_all_s")), ):
        L = rd(name); idx = {(r["condition"], r["policy"]): r for r in L}
        for (c, p_), r in idx.items():
            if p_ == "Bernoulli":
                for m in keyc:
                    add(name[:-4], c, m, num(r[m]), num(idx[(c, "Persistence")][m]))
    L = rd("t_t5_retire.csv"); idx = {(r["condition"], r["policy"]): r for r in L}
    for (c, p_), r in idx.items():
        if p_ == "Bernoulli":
            for m in [k for k in r if k not in ("condition", "policy", "n_events")]:
                add("t_t5_retire", c, m, num(r[m]), num(idx[(c, "Persistence")][m]))
    with (T / "t_t5_bern_pers.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # summary: largest difference per family of measures in percentage points (rates) and seconds
    pct_metrics = {"UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "FF", "live_F_post", "live_F_all", "JUST_F", "UNDISC", "UNW_all_mean",
                   "UNW_loss_mean", "NUIS_F_mean", "OOFA_mean", "DEL_mean", "AOII_mean", "static_UNW_all_mean", "static_NUIS_F_mean",
                   "static_OOFA_mean", "static_DEL_mean", "static_UNW_loss_mean", "static_AOII_mean"}
    summ = {}
    stat = [r for r in rows if r["metric"] in pct_metrics]
    top = max(stat, key=lambda r: r["abs_diff"])
    summ["max_abs_diff_static_objectives_pp"] = top
    summ["static_objectives_n_compared"] = len(stat)
    ep = [r for r in rows if r["metric"] in ("ep_loss_warned_pct",)]
    if ep:
        summ["max_abs_diff_loss_silences_warned_pp"] = max(ep, key=lambda r: r["abs_diff"])
    fp = [r for r in rows if r["metric"] in ("fp_tot_mean", "fp_in_mean", "fp_out_mean", "retire_fp_tot_mean", "fp_unwarned_s", "on_screen_total_s")]
    summ["max_abs_diff_false_presence_s"] = max(fp, key=lambda r: r["abs_diff"])
    det = [r for r in rows if r["metric"] in ("detected_mean", "retire_detected_mean", "sensitivity_pct", "false_alarm_placebo_pct")]
    summ["max_abs_diff_retirement_detection_pp"] = max(det, key=lambda r: r["abs_diff"])
    ph = [r for r in rows if r["metric"] in ("proxy_s_215", "PH_unwarned_s", "PH_all_s")]
    summ["max_abs_diff_unsupported_display_s"] = max(ph, key=lambda r: r["abs_diff"])
    # (2) paired CIs from s141
    pr = [r for r in rd("t_t5_pairs.csv") if r["policy_q"] == "Persistence" and r["policy_p"] == "Bernoulli" and r["condition"] == "Ccal"
          and r["metric"] in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII")]
    summ["paired_Ccal"] = {r["metric"]: {"diff": r["diff_q_minus_p"], "channel_ci": [r["channel_ci_lo"], r["channel_ci_hi"]],
                                          "pass_ci": [r["pass_ci_lo"], r["pass_ci_hi"]]} for r in pr}
    # (3) state agreement on Ccal
    TL, _, pdp, PDg, cal = K.setup(log)
    masks = K.masks_for(TL, cal, "Ccal")
    sim = B.sim_blind(TL, masks, dict(C.BASE_CFG), pdp, PDg, keep_hv=False)
    same = tot = same_shown = tot_shown = 0
    same_sup = tot_sup = 0
    for tl, f in zip(TL, sim):
        a, b = f["S"]["Bernoulli"], f["S"]["Persistence"]
        same += int((a == b).sum()); tot += a.size
        sh = ((a != B.ABSENT) | (b != B.ABSENT))
        same_shown += int(((a == b) & sh).sum()); tot_shown += int(sh.sum())
        Sa = B.support_view(f, tl, "Bernoulli")[0]; Sb = B.support_view(f, tl, "Persistence")[0]
        near = (tl["D"] <= C.D_NEAR)[None]
        m = near & ((Sa != B.ABSENT) | (Sb != B.ABSENT))
        same_sup += int(((Sa == Sb) & m).sum()); tot_sup += int(m.sum())
    summ["state_agreement_all_cells_pct"] = round(100 * same / tot, 4)
    summ["state_agreement_discovered_track_ticks_pct"] = round(100 * same_shown / tot_shown, 4)
    summ["state_agreement_discovered_support_ticks_215m_pct"] = round(100 * same_sup / tot_sup, 4)
    summ["n_discovered_support_ticks_215m"] = tot_sup
    (T / "t_t5_bern_pers_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    log(json.dumps(summ, indent=1))
    fh.close()


if __name__ == "__main__":
    main()
