# -*- coding: utf-8 -*-
"""S85 (agent T4) - SYNTHETIC SUPPORT RETIREMENTS on the real traces (blind track identity, s83), REVB-03 / REVC-06.

This is a declared synthetic scenario injected into the recorded detector stream: in the real flights no support ever
disappears. Everything else (clock, poses, detections, geolocation, blind tracks, scoring, channel realisations) is
exactly the s84 baseline.

RETIREMENT RULE (fixed here before the script was first run; not tuned afterwards)
  * Units: the DISCOVERED passes, i.e. (flight, surveyed support) pairs with at least one blind track assigned to the
    support by the fixed lossless scoring of s83 (Hungarian track or duplicate). Discovery time t_disc = time of the first
    on-board detection of any of those tracks (channel-independent). Flight window end t_end = last tick of the flight.
  * Eligible units: t_end - 10 s >= t_disc + 5 s (so that the retirement leaves >= 5 s before and >= 10 s after).
  * Rollout r (r = 0..49) uses its own generator numpy.random.default_rng(850000 + r):
      1. k = ceil(n_eligible / 2) units are drawn uniformly without replacement (rng.choice on the eligible list ordered
         by flight order and corridor support order), then sorted in that same order;
      2. for each drawn unit, in that order, t_ret = rng.uniform(t_disc + 5, t_end - 10).
    The same retirements are used for every policy and every link condition (common random numbers).
  * From t_ret on (ticks with t >= t_ret) the detector no longer sees the support: every detection of the tracks
    assigned to it (Hungarian track and duplicates) is removed from the stream sent by the aircraft, and the ground
    truth is 'absent'. Nothing else changes (the other detections, the tracks' online positions up to t_ret, the clock).
  * Channel: the s84 realisations (same seeds and clock) for C0 (50 lossless rollouts), Ccal and Ctrace_shift; each
    rollout also gets its lossless counterfactual with the same retirements (for UNW_loss / NUIS).
MEASURES (per retirement event; means over events, per-rollout means for the t-CI over the 50 rollouts)
  * false presence after retirement: seconds with t >= t_ret in which the support is displayed as PRESENT WITHOUT A
    WARNING (its representative proxy - freshest member track, s83.support_view - in LIVE, OUT_OF_FOV_RETAINED or
    Epistemic-PD pending), split by whether the (former) support position is inside the true frustum (Eq. 3, logged
    synced pose, 4 deg) - 'in FoV' - or not - 'out of FoV'; all ranges. Variant 'any member': seconds in which ANY of
    its member tracks is displayed present without a warning.
  * warned time after retirement (representative in IN_FRUSTUM_UNCONFIRMED);
  * time to first warning (first tick >= t_ret with the representative warned) and time to deletion (first tick >= t_ret
    with no member displayed and at least one member deleted); events without them before the flight ends count as not
    warned / not deleted; 'detected' = warned or deleted before the end of the flight. A proxy already deleted at t_ret
    counts as deleted with time 0 (nothing false is on screen). Events with no member delivered before t_ret
    ('never shown', possible under loss) are counted and reported;
  * observable events: at least one tick with t >= t_ret with the support inside the true frustum.
  * static metrics (s30 definitions) on the NON-retired supports only (retired supports excluded from every
    denominator of that rollout): UNW, UNW_loss, NUIS, OOFA, DEL, AoII.
  * Pareto on 5 objectives: UNW, NUIS, OOFA, DEL (non-retired) + mean false-presence seconds per retirement (all
    positions); also with false presence in the FoV only.
Usage: PY s85_twinB_retire.py   (from evidence_20261028/scripts/; needs s83's cache)
Outputs: tables/t_twinB_retire.csv/.tex, t_twinB_retire_events.csv (Ccal), t_twinB_retire_rule.json, t_twinB_meta_retire.json,
  T4/s85_res.pkl, T4/s85.log
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402
import s84_twinB_main as M  # noqa: E402

SEED0 = 850000
PRE_S, POST_S = 5.0, 10.0


def units(TL):
    out = []
    for fi, tl in enumerate(TL):
        for k, js in enumerate(tl["sup_set"]):
            if not js:
                continue
            si0 = int(min(np.where(tl["Ftr"][:, j])[0].min() for j in js))
            t_disc = float(tl["t"][si0]); t_end = float(tl["t"][-1])
            out.append(dict(fi=fi, fid=tl["fid"], k=k, pid=tl["pids"][k], t_disc=t_disc, t_end=t_end,
                            eligible=bool(t_end - POST_S >= t_disc + PRE_S)))
    return out


def draw(TL, R):
    U = units(TL)
    el = [u for u in U if u["eligible"]]
    kk = int(math.ceil(len(el) / 2))
    ev = []
    for r in range(R):
        rng = np.random.default_rng(SEED0 + r)
        pick = sorted(rng.choice(len(el), size=kk, replace=False).tolist())
        for i in pick:
            u = el[i]
            ev.append(dict(r=r, **u, t_ret=float(rng.uniform(u["t_disc"] + PRE_S, u["t_end"] - POST_S))))
    return U, ev


def feeds(TL, ev, R):
    Fr, incl = {}, {}
    for fi, tl in enumerate(TL):
        n, T = tl["Ftr"].shape; P = len(tl["pids"])
        F = np.repeat(tl["Ftr"][None], R, 0); I = np.ones((R, n, P), bool)
        for e in ev:
            if e["fi"] != fi:
                continue
            after = tl["t"] >= e["t_ret"]
            for j in tl["sup_set"][e["k"]]:
                F[e["r"], after, j] = False
            I[e["r"], :, e["k"]] = False
        Fr[tl["fid"]] = F; incl[tl["fid"]] = I
    return Fr, incl


def event_measures(TL, sim, ev, pols):
    """Per event and policy: false presence (rep / any member), warned time, TTW, TTD."""
    out = {p: [] for p in pols}
    for p in pols:
        views = {tl["fid"]: B.support_view(f, tl, p) for tl, f in zip(TL, sim)}
        for e in ev:
            tl = TL[e["fi"]]; f = sim[e["fi"]]
            S, _, _ = views[tl["fid"]]
            t = tl["t"]; dt = np.diff(t, append=t[-1] + B.DT)
            after = t >= e["t_ret"]
            s = S[e["r"], after, e["k"]]; v = tl["V"][after, e["k"]]; d = dt[after]; ta = t[after]
            pres = (s == B.LIVE) | (s == B.RET) | (s == B.PEND)
            js = tl["sup_set"][e["k"]]
            Sm = f["S"][p][e["r"]][np.ix_(after, js)]
            anyp = ((Sm == B.LIVE) | (Sm == B.RET) | (Sm == B.PEND)).any(1)
            shown = ((Sm != B.ABSENT) & (Sm != B.DROP)).any(1)
            gone = ~shown & (Sm == B.DROP).any(1)          # deleted: no member displayed and at least one member deleted
            never = bool((Sm[0] == B.ABSENT).all())          # no member delivered before t_ret (nothing to retire on screen)
            iw = np.where(s == B.WARN)[0]; idl = np.where(gone)[0]
            ttw = float(ta[iw[0]] - e["t_ret"]) if len(iw) else np.nan
            ttd = float(ta[idl[0]] - e["t_ret"]) if len(idl) else np.nan
            out[p].append(dict(fp_in=float(((pres & v) * d).sum()),
                               fp_out=float(((pres & ~v) * d).sum()), fp_any=float((anyp * d).sum()),
                               warn_s=float(((s == B.WARN) * d).sum()), post_s=float(d.sum()), ttw=ttw, ttd=ttd,
                               warned=bool(len(iw)), deleted=bool(len(idl)), detected=bool(len(iw) or len(idl)),
                               observable=bool(v.any()), infov_after_s=float((v * d).sum()), never_shown=never))
    return out


def summarise(evm, ev, R):
    """Per-rollout means over events (for t-CIs) and pooled values."""
    rr = np.array([e["r"] for e in ev])
    res = {}
    for p, L in evm.items():
        A = {k: np.array([x[k] for x in L], float) for k in L[0]}
        A["fp_tot"] = A["fp_in"] + A["fp_out"]
        per = {}
        for k in ("fp_in", "fp_out", "fp_tot", "fp_any", "warn_s"):
            per[k] = np.array([A[k][rr == r].mean() for r in range(R)])
        for k in ("warned", "deleted", "detected"):
            per[k] = np.array([100 * A[k][rr == r].mean() for r in range(R)])
        obs = A["observable"] > 0
        per["detected_obs"] = np.array([100 * A["detected"][(rr == r) & obs].mean() if ((rr == r) & obs).any() else np.nan for r in range(R)])
        ob = obs & np.isfinite(A["ttw"])
        pooled = {"ttw_median": float(np.nanmedian(A["ttw"])) if np.isfinite(A["ttw"]).any() else np.nan,
                  "ttw_median_observable": float(np.median(A["ttw"][ob])) if ob.any() else np.nan,
                  "n_never_shown": int(A["never_shown"].sum()),
                  "warned_obs_pct": 100 * float(A["warned"][obs].mean()) if obs.any() else np.nan,
                  "deleted_obs_pct": 100 * float(A["deleted"][obs].mean()) if obs.any() else np.nan,
                  "fp_in_mean_obs": float(A["fp_in"][obs].mean()) if obs.any() else np.nan,
                  "ttw_mean": float(np.nanmean(A["ttw"])) if np.isfinite(A["ttw"]).any() else np.nan,
                  "ttd_median": float(np.nanmedian(A["ttd"])) if np.isfinite(A["ttd"]).any() else np.nan,
                  "ttd_mean": float(np.nanmean(A["ttd"])) if np.isfinite(A["ttd"]).any() else np.nan,
                  "n_events": len(L), "n_observable": int(obs.sum()),
                  "fp_tot_share_of_post": 100 * float(A["fp_tot"].sum() / A["post_s"].sum()),
                  "fp_in_share_of_infov_after": 100 * float(A["fp_in"].sum() / max(1e-9, A["infov_after_s"].sum())),
                  "detected_pct": 100 * float(A["detected"].mean()), "detected_obs_pct": 100 * float(A["detected"][obs].mean()) if obs.any() else np.nan}
        res[p] = dict(per=per, pooled=pooled, A=A)
    return res


def main():
    B.T4.mkdir(parents=True, exist_ok=True)
    log, fh = B.logger(B.T4 / "s85.log")
    t0 = time.time()
    TL, _ = B.load_blind("dt0", log=log)
    TLs = B.support_feed_TL(TL)
    pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
    cal = B.calibration(log)
    R = C.N_MC
    U, ev = draw(TL, R)
    rule = {"rule": __doc__.split("RETIREMENT RULE")[1].split("MEASURES")[0].strip(), "seed_rollout_r": f"{SEED0} + r",
            "units": U, "k_per_rollout": int(math.ceil(sum(u["eligible"] for u in U) / 2)),
            "events": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k not in ("fi",)} for e in ev]}
    (B.TABLES / "t_twinB_retire_rule.json").write_text(json.dumps(rule, indent=2, default=str), encoding="utf-8")
    log(f"units {len(U)} (eligible {sum(u['eligible'] for u in U)}): " + ", ".join(f"{u['fid']}:{u['pid']}[{u['t_disc']:.1f},{u['t_end']:.1f}]" for u in U))
    log(f"{len(ev)} retirement events ({rule['k_per_rollout']} per rollout)")
    Fr, incl = feeds(TL, ev, R)
    cfg = dict(C.BASE_CFG)
    pols = C.POLICIES
    conds = [("C0", 0.0, 1.0, C.channel_T(TL, 0.0, 1.0, R))] + B.conditions(TL, cal, ("Ccal", "Ctrace_shift"))
    sim0 = B.sim_blind(TL, conds[0][3], cfg, pdp, PDg, Fr=Fr, keep_hv=False)
    out, rows = {}, []
    for lab, p, TB, masks in conds:
        sim = sim0 if lab == "C0" else B.sim_blind(TL, masks, cfg, pdp, PDg, Fr=Fr, keep_hv=False)
        acc = B.score(TL, sim, sim0, pols=pols, incl=incl)
        pr = {pol: B.per_rollout(acc[pol]) for pol in pols}
        evm = event_measures(TL, sim, ev, pols)
        sm = summarise(evm, ev, R)
        out[lab] = dict(acc=acc, pr=pr, sm=sm, p=p, TB=TB)
        if lab == "Ccal":
            with (B.TABLES / "t_twinB_retire_events.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["rollout", "flight_id", "support", "t_disc_s", "t_ret_s", "observable", "policy", "fp_in_s", "fp_out_s", "fp_any_member_s",
                            "warn_s", "ttw_s", "ttd_s", "detected"])
                for pol in pols:
                    for e, x in zip(ev, evm[pol]):
                        w.writerow([e["r"], e["fid"], e["pid"], round(e["t_disc"], 3), round(e["t_ret"], 3), x["observable"], pol,
                                    round(x["fp_in"], 3), round(x["fp_out"], 3), round(x["fp_any"], 3), round(x["warn_s"], 3),
                                    "" if not np.isfinite(x["ttw"]) else round(x["ttw"], 3), "" if not np.isfinite(x["ttd"]) else round(x["ttd"], 3),
                                    x["detected"]])
        log(f"{lab}: done ({time.time() - t0:.0f} s)")
    # ---------- table + Pareto
    for lab, o in out.items():
        means = {pol: {"UNW_all": float(np.nanmean(o["pr"][pol]["UNW_all"])), "NUIS_F": float(np.nanmean(o["pr"][pol]["NUIS_F"])),
                       "OOFA": float(np.nanmean(o["pr"][pol]["OOFA"])), "DEL": float(np.nanmean(o["pr"][pol]["DEL"])),
                       "FP": float(np.mean(o["sm"][pol]["per"]["fp_tot"])), "FPin": float(np.mean(o["sm"][pol]["per"]["fp_in"]))} for pol in pols}
        f4 = M.pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL"])
        f5 = M.pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL", "FP"])
        f5i = M.pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL", "FPin"])
        o["flags"] = (f4, f5, f5i)
        for pol in pols:
            per = o["sm"][pol]["per"]; pl = o["sm"][pol]["pooled"]
            row = {"condition": lab, "policy": pol, "label": C.POL_LABEL[pol]}
            for k in ("fp_in", "fp_out", "fp_tot", "fp_any", "warn_s", "warned", "deleted", "detected", "detected_obs"):
                row[k] = C.fmt_ci(per[k], 1)
                row[k + "_mean"] = round(float(np.nanmean(per[k])), 3)
            row.update({k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else v) for k, v in pl.items()})
            for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "live_F_post"):
                row["static_" + k] = C.fmt_ci(o["pr"][pol][k], 2)
                row["static_" + k + "_mean"] = round(float(np.nanmean(o["pr"][pol][k])), 3)
            row["pareto_4obj"] = f4[pol]; row["pareto_5obj_FP"] = f5[pol]; row["pareto_5obj_FPin"] = f5i[pol]
            rows.append(row)
    with (B.TABLES / "t_twinB_retire.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = [r"% generated by evidence_20261028/scripts/s85_twinB_retire.py (synthetic retirements on the real traces; blind track identity)",
         r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
         r"Policy & \multicolumn{3}{c}{False presence after retirement (s/event)} & Warned & Deleted & Detected & Detected, obs. & TTW, obs. & UNW & DEL \\",
         r"\cmidrule(lr){2-4} & in FoV & out of FoV & any member & (\%) & (\%) & (\%) & (\%) & median (s) & (\% $U_F$) & (\% $U$) \\"]
    for lab in ("Ccal", "C0"):
        o = out[lab]
        L += [r"\midrule", rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{'Ccal' if lab == 'Ccal' else 'Lossless'}: {o['sm']['EpiR1']['pooled']['n_events']} retirements, "
              rf"{o['sm']['EpiR1']['pooled']['n_observable']} observable}}}} \\"]
        f4, f5, f5i = o["flags"]
        for pol in pols:
            r = next(x for x in rows if x["condition"] == lab and x["policy"] == pol)
            star = r"$^\star$" if f5[pol] else ""
            fm = lambda v: "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.1f}"  # noqa: E731
            L.append(f"{C.POL_LABEL[pol]}{star} & {r['fp_in']} & {r['fp_out']} & {r['fp_any']} & {r['warned_mean']:.1f} & {r['deleted_mean']:.1f} & "
                     f"{r['detected_mean']:.1f} & {fm(o['sm'][pol]['pooled']['detected_obs_pct'])} & {fm(o['sm'][pol]['pooled']['ttw_median_observable'])} & "
                     f"{r['static_UNW_all']} & {r['static_DEL']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (B.TABLES / "t_twinB_retire.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    with (B.T4 / "s85_res.pkl").open("wb") as f:
        pickle.dump({lab: {"pr": o["pr"], "sm": {p: {"per": v["per"], "pooled": v["pooled"]} for p, v in o["sm"].items()}, "flags": o["flags"]}
                     for lab, o in out.items()}, f)
    meta = {"script": "s85_twinB_retire.py", "agent": "T4", "scenario": "synthetic retirements on the real traces (declared)",
            "seed_rule": f"default_rng({SEED0} + r)", "n_events": len(ev), "calibration": cal, "cfg": cfg, "P_D_global_blind": PDg,
            "inputs_sha256": {"T4/tracks_dt0.pkl": B.sha(B.T4 / "tracks_dt0.pkl"), "scripts/s83_twinB_core.py": B.sha(B.SCRIPTS / "s83_twinB_core.py")},
            "versions": C.env_versions(), "runtime_s": round(time.time() - t0, 1)}
    (B.TABLES / "t_twinB_meta_retire.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", meta["runtime_s"], "s")
    fh.close()


if __name__ == "__main__":
    main()
