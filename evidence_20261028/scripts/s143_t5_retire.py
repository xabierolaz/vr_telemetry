# -*- coding: utf-8 -*-
"""S143 (agent T5) - Synthetic retirements without the tautology (REVB-06, REVD-05, REVC-08).

Same retirement rule, draws, feeds and channel realisations as s85 (RT.draw / RT.feeds, seeds 850000 + r; Ccal and
Ccell masks of s140). For every retirement event (rollout r, flight-support pass k, time t_ret) and policy:
  * presence WITHOUT a warning (s85's 'false presence': representative LIVE, retained or pending) and presence WITH a
    warning (IN_VIEW_UNCONFIRMED) after t_ret, so that on-screen time = unwarned + warned;
  * state at t_ret (first tick >= t_ret): shown, already deleted BEFORE the retirement ('pre-deleted', no member shown
    and one deleted), never shown;
  * 'detected' split into (i) pre-deleted and (ii) warned or deleted AFTER t_ret with the proxy still shown at t_ret
    (s85's 'detected' = i + ii);
  * placebo (specificity): the same event (same r, pass, t_ret and channel realisation) in the run WITHOUT any
    retirement; a warning or deletion after t_ret there is a false alarm on a support that still exists. Event-level
    sensitivity = P(flag after t_ret | retired, shown at t_ret); false-alarm rate = P(flag | placebo, shown at t_ret);
    time-level: share of the post-t_ret time with the proxy flagged (warned or deleted) in the retired and in the
    placebo run;
  * re-view: s85's 'observable' = at least one tick after t_ret with the support in the true frustum, which includes
    the rest of the pass in progress (s85_twinB_retire.py lines 32-35). Strict definition: a NEW view of the site, i.e.
    a visit of the true frustum (maximal run of in-frustum ticks, runs closer than G seconds merged; G = 0, 2, 10 s)
    that STARTS after t_ret. Both are reported.
  * 'pending' (Epistemic-PD only): the support is in the ground frustum, stale, and its silence is still explained by
    detector misses (prod (1 - P_D) >= alpha); it is displayed as retained, without a warning.
Pass-level bootstrap of the differences between policies: resample the 7 discovered passes (events move with their
pass) and the 50 rollouts (B = 2000, seed 143143).
Usage: PY s143_t5_retire.py
Outputs: tables/t_t5_retire.csv/.tex, t_t5_retire_pairs.csv, t_t5_retire_events.csv; T5/s143_fp_point.json, T5/s143.log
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
import s85_twinB_retire as RT  # noqa: E402
import s140_t5_core as K  # noqa: E402

POLS = K.POLS
GAPS = (0.0, 2.0, 10.0)


def visits(V, t, gap):
    """Start/end times of the true-frustum visits of one support, runs closer than `gap` seconds merged."""
    idx = np.where(V)[0]
    if not len(idx):
        return []
    runs = []
    s = idx[0]; prev = idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            runs.append([t[s], t[prev]]); s = i
        prev = i
    runs.append([t[s], t[prev]])
    out = [runs[0]]
    for a, b in runs[1:]:
        if a - out[-1][1] <= gap + 1e-9:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def measures(TL, sim, sim_pl, ev, pols):
    out = {p: [] for p in pols}
    for p in pols:
        V1 = {tl["fid"]: B.support_view(f, tl, p)[0] for tl, f in zip(TL, sim)}
        V0 = {tl["fid"]: B.support_view(f, tl, p)[0] for tl, f in zip(TL, sim_pl)}
        for e in ev:
            tl = TL[e["fi"]]
            t = tl["t"]; dt = np.diff(t, append=t[-1] + B.DT)
            after = t >= e["t_ret"]; ta = t[after]; d = dt[after]
            v = tl["V"][after, e["k"]]
            js = tl["sup_set"][e["k"]]
            row = {}
            for lab, S_, f in (("ret", V1, sim[e["fi"]]), ("pl", V0, sim_pl[e["fi"]])):
                s = S_[tl["fid"]][e["r"], after, e["k"]]
                Sm = f["S"][p][e["r"]][np.ix_(after, js)]
                unw = (s == B.LIVE) | (s == B.RET) | (s == B.PEND)
                warn = s == B.WARN
                shown = ((Sm != B.ABSENT) & (Sm != B.DROP)).any(1)
                gone = ~shown & (Sm == B.DROP).any(1)
                shown0 = bool(shown[0]); pre_del = bool(gone[0]); never = bool((Sm[0] == B.ABSENT).all())
                iw = np.where(warn)[0]; idl = np.where(gone)[0]
                flag_after = shown0 and bool(len(iw) or len(idl))
                row.update({f"{lab}_unw_s": float((unw * d).sum()), f"{lab}_unw_in_s": float((unw & v) @ d), f"{lab}_unw_out_s": float((unw & ~v) @ d),
                            f"{lab}_warn_s": float((warn * d).sum()), f"{lab}_gone_s": float((gone * d).sum()),
                            f"{lab}_onscreen_s": float(((unw | warn) * d).sum()),
                            f"{lab}_shown_at_ret": shown0, f"{lab}_pre_deleted": pre_del, f"{lab}_never_shown": never,
                            f"{lab}_warned": bool(len(iw)), f"{lab}_deleted": bool(len(idl)),
                            f"{lab}_detected_s85": bool(len(iw) or len(idl)), f"{lab}_flag_after": flag_after,
                            f"{lab}_flag_time_s": float(((warn | gone) * d).sum()), f"{lab}_flag_in_fov_s": float(((warn | gone) & v) @ d),
                            f"{lab}_ttw": float(ta[iw[0]] - e["t_ret"]) if len(iw) else np.nan,
                            f"{lab}_ttd": float(ta[idl[0]] - e["t_ret"]) if len(idl) and not pre_del else np.nan})
            row["post_s"] = float(d.sum()); row["post_in_fov_s"] = float(v @ d); row["observable_s85"] = bool(v.any())
            row["in_fov_at_ret"] = bool(v[0]) if len(v) else False
            for g in GAPS:
                vs = visits(tl["V"][:, e["k"]], t, g)
                row[f"reviewed_new_visit_G{g:g}"] = any(a > e["t_ret"] + 1e-9 for a, _ in vs)
            out[p].append(row)
    return out


def summarise(A, ev, cond, p):
    n = len(A)
    g = lambda k: np.array([x[k] for x in A], float)  # noqa: E731
    obs = g("observable_s85") > 0; strict = g("reviewed_new_visit_G2") > 0
    sh_r = g("ret_shown_at_ret") > 0; sh_p = g("pl_shown_at_ret") > 0
    r = {"condition": cond, "policy": p, "n_events": n,
         "fp_unwarned_s": g("ret_unw_s").mean(), "fp_unwarned_in_fov_s": g("ret_unw_in_s").mean(), "fp_unwarned_out_fov_s": g("ret_unw_out_s").mean(),
         "on_screen_warned_s": g("ret_warn_s").mean(), "on_screen_total_s": g("ret_onscreen_s").mean(),
         "share_post_time_on_screen_pct": 100 * g("ret_onscreen_s").sum() / g("post_s").sum(),
         "detected_s85_pct": 100 * g("ret_detected_s85").mean(),
         "pre_deleted_pct": 100 * g("ret_pre_deleted").mean(), "never_shown_pct": 100 * g("ret_never_shown").mean(),
         "shown_at_ret_pct": 100 * sh_r.mean(),
         "detected_after_ret_pct_all": 100 * g("ret_flag_after").mean(),
         "sensitivity_pct": 100 * g("ret_flag_after")[sh_r].mean() if sh_r.any() else np.nan,
         "false_alarm_placebo_pct": 100 * g("pl_flag_after")[sh_p].mean() if sh_p.any() else np.nan,
         "placebo_pre_deleted_pct": 100 * g("pl_pre_deleted").mean(),
         "flag_time_share_retired_pct": 100 * g("ret_flag_time_s").sum() / g("post_s").sum(),
         "flag_time_share_placebo_pct": 100 * g("pl_flag_time_s").sum() / g("post_s").sum(),
         "flag_in_fov_share_retired_pct": 100 * g("ret_flag_in_fov_s").sum() / max(1e-9, g("post_in_fov_s").sum()),
         "flag_in_fov_share_placebo_pct": 100 * g("pl_flag_in_fov_s").sum() / max(1e-9, g("post_in_fov_s").sum()),
         "n_observable_s85": int(obs.sum()), "n_reviewed_new_visit_G0": int(g("reviewed_new_visit_G0").sum()),
         "n_reviewed_new_visit_G2": int(strict.sum()), "n_reviewed_new_visit_G10": int(g("reviewed_new_visit_G10").sum()),
         "n_in_fov_at_ret": int(g("in_fov_at_ret").sum()),
         "detected_s85_pct_observable": 100 * g("ret_detected_s85")[obs].mean() if obs.any() else np.nan,
         "detected_after_pct_observable": 100 * g("ret_flag_after")[obs].mean() if obs.any() else np.nan,
         "detected_after_pct_reviewed_G2": 100 * g("ret_flag_after")[strict].mean() if strict.any() else np.nan,
         "false_alarm_placebo_pct_observable": 100 * g("pl_flag_after")[obs & sh_p].mean() if (obs & sh_p).any() else np.nan,
         "ttw_median_observable_s": float(np.nanmedian(g("ret_ttw")[obs])) if np.isfinite(g("ret_ttw")[obs]).any() else np.nan}
    r["youden_J_pct"] = r["sensitivity_pct"] - r["false_alarm_placebo_pct"] if np.isfinite(r["sensitivity_pct"]) else np.nan
    return r


def boot_pairs(Ameas, ev, pairs, keys, B_=2000, seed=143143):
    """Pass x rollout bootstrap of mean differences per event."""
    units = sorted({(e["fid"], e["pid"]) for e in ev})
    uix = np.array([units.index((e["fid"], e["pid"])) for e in ev]); rix = np.array([e["r"] for e in ev])
    R = rix.max() + 1; U_ = len(units)
    rng = np.random.default_rng(seed)
    WU = rng.multinomial(U_, np.full(U_, 1.0 / U_), size=B_); WR = rng.multinomial(R, np.full(R, 1.0 / R), size=B_)
    w = WU[:, uix] * WR[:, rix]                                         # (B, n_events) weight of each event
    rows = []
    for q, p in pairs:
        for k in keys:
            x = np.array([a[k] for a in Ameas[q]], float) - np.array([a[k] for a in Ameas[p]], float)
            bs = (w * x[None]).sum(1) / np.maximum(w.sum(1), 1e-12)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append({"policy_q": q, "policy_p": p, "measure": k, "diff_per_event": round(float(x.mean()), 3),
                         "pass_ci_lo": round(float(lo), 3), "pass_ci_hi": round(float(hi), 3), "excludes_0": bool(lo > 0 or hi < 0)})
    return rows


def main():
    log, fh = K.logger("s143.log")
    t0 = time.time()
    TL, rows, pdp, PDg, cal = K.setup(log)
    cfg = dict(C.BASE_CFG)
    R = C.N_MC
    U, ev = RT.draw(TL, R)
    Fr, _ = RT.feeds(TL, ev, R)
    res, allrows, prs = {}, [], []
    ref = {(r["condition"], r["policy"]): r for r in csv.DictReader((K.TABLES / "t_twinB_retire.csv").open(encoding="utf-8"))}
    chk = {}
    for cond in ("Ccal", "Ccell"):
        masks = K.masks_for(TL, cal, cond)
        sim = B.sim_blind(TL, masks, cfg, pdp, PDg, Fr=Fr, keep_hv=False)
        simp = B.sim_blind(TL, masks, cfg, pdp, PDg, keep_hv=False)
        A = measures(TL, sim, simp, ev, POLS)
        res[cond] = A
        for p in POLS:
            r = summarise(A[p], ev, cond, p); allrows.append(r)
            if cond == "Ccal":
                rr = ref[("Ccal", p)]
                chk.setdefault("max_abs_diff_fp_tot_vs_s85", 0.0)
                chk["max_abs_diff_fp_tot_vs_s85"] = max(chk["max_abs_diff_fp_tot_vs_s85"], abs(r["fp_unwarned_s"] - float(rr["fp_tot_mean"])))
                chk.setdefault("max_abs_diff_warn_s_vs_s85", 0.0)
                chk["max_abs_diff_warn_s_vs_s85"] = max(chk["max_abs_diff_warn_s_vs_s85"], abs(r["on_screen_warned_s"] - float(rr["warn_s_mean"])))
                chk.setdefault("max_abs_diff_detected_vs_s85", 0.0)
                chk["max_abs_diff_detected_vs_s85"] = max(chk["max_abs_diff_detected_vs_s85"], abs(r["detected_s85_pct"] - float(rr["detected_mean"])))
                chk["n_observable_s85"] = r["n_observable_s85"]
        pairs = [("Bernoulli", "EpiR1"), ("AoI30", "Bernoulli"), ("AoI30", "EpiR1"), ("HoldLast", "EpiR1"), ("Persistence", "Bernoulli"),
                 ("AoI2", "AoI30"), ("EpiPD", "EpiR1")]
        for x in boot_pairs(A, ev, pairs, ["ret_unw_s", "ret_unw_in_s", "ret_onscreen_s", "ret_flag_after", "pl_flag_after", "pl_flag_time_s"]):
            prs.append({"condition": cond, **x})
        log(f"{cond}: done ({time.time() - t0:.0f} s)")
    for k, v in chk.items():
        log(f"check {k}: {v}")
    out = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in allrows]
    with (K.TABLES / "t_t5_retire.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    with (K.TABLES / "t_t5_retire_pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prs[0])); w.writeheader(); w.writerows(prs)
    with (K.TABLES / "t_t5_retire_events.csv").open("w", newline="", encoding="utf-8") as f:
        keys = list(res["Ccal"]["EpiR1"][0])
        w = csv.writer(f); w.writerow(["rollout", "flight_id", "support", "t_ret_s", "policy"] + keys)
        for p in POLS:
            for e, a in zip(ev, res["Ccal"][p]):
                w.writerow([e["r"], e["fid"], e["pid"], round(e["t_ret"], 3), p] + [round(a[k], 3) if isinstance(a[k], float) else a[k] for k in keys])
    (K.T5 / "s143_fp_point.json").write_text(json.dumps({c: {r["policy"]: r["fp_unwarned_s"] for r in allrows if r["condition"] == c} for c in res}), encoding="utf-8")
    # tex
    NM = {"HoldLast": "Hold-last", "AoI2": r"AoI, $\tau=2$~s", "AoI5": r"AoI, $\tau=5$~s", "AoI10": r"AoI, $\tau=10$~s", "AoI30": r"AoI, $\tau=30$~s",
          "EpiR1": "Rule, $R=1$", "EpiR2": "Rule, $R=2$", "EpiPD": "Epistemic-PD", "Bernoulli": "Bernoulli filter", "Persistence": "Persistence filter"}
    L = ["% generated by evidence_20261028/scripts/s143_t5_retire.py (agent T5): synthetic retirements, calibrated link, 200 events",
         r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{On screen after retirement (s/event)} & \multicolumn{2}{c}{Flag after retirement (\%)} & Deleted & \multicolumn{2}{c}{Flagged time (\%)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){8-9}",
         r"Policy & unwarned & warned & total & retired & placebo & before (\%) & retired & placebo \\", r"\midrule"]
    for r in out:
        if r["condition"] != "Ccal":
            continue
        L.append(f"{NM[r['policy']]} & {r['fp_unwarned_s']:.1f} & {r['on_screen_warned_s']:.1f} & {r['on_screen_total_s']:.1f} & {r['sensitivity_pct']:.1f} & "
                 f"{r['false_alarm_placebo_pct']:.1f} & {r['pre_deleted_pct']:.1f} & {r['flag_time_share_retired_pct']:.1f} & {r['flag_time_share_placebo_pct']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (K.TABLES / "t_t5_retire.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("done", round(time.time() - t0, 1), "s")
    fh.close()


if __name__ == "__main__":
    main()
