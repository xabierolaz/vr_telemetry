# -*- coding: utf-8 -*-
"""S159 (agent V5b) - (A) contingency table of the 200 synthetic retirements (REVC-17, REVD-17, REVB-21) and
(B) repeatability of the detector chain on the key outputs (REVB-16).

(A) Retirements: the 200 events of s85 (RT.draw on T4/tracks_dt0.pkl, seeds 850000 + r; read only). For every event,
    from the reference (true) frustum of its support (tl['V'], Eq. 3, synced pose, delta = 4 deg) on the twin ticks:
      in view at t_ret   : the first tick with t >= t_ret has the support in the true frustum;
      later view (s85)   : at least one tick with t >= t_ret in the true frustum (s85 'observable');
      NEW view           : a visit of the true frustum (maximal run of consecutive in-frustum ticks, runs separated by
                           <= G s merged; G = 0, 2, 10 s) that STARTS after t_ret. A new view of an event that was in view
                           at t_ret is a RE-ENTRY: the support left the frustum and came back.
    Partition: {in view at t_ret, not} x {new view after t_ret, not}; s85 'observable' = in view at t_ret OR new view.
    Checked event by event against tables/t_t5_retire_events.csv (agent T5). Detection by cell from that table
    (marks after t_ret with the proxy shown at t_ret: rule EpiR1, Bernoulli, AoI 30 s; Ccal).
(B) Repeatability:
    B1  GPU batch composition: the pictures altered by loss in the V4 Ccal rollouts were detected again one per batch
        (s157 'Ccal_rerun'; V4 used batches of up to 16). Per picture: same set of top-1 boxes per model, maximum box
        coordinate and confidence difference. Per rollout and on the headline aggregates: s157 scoring of Ccal_rerun
        against the V4 scores of the same rollouts (s134 pickles).
    B2  Run-to-run detector agreement of 92-93 % (tables/t_detector_rerun_reproducibility.json: presence agreement of the
        re-run S1 detectors with the authors' cache on 619 frames). Propagated as a perturbation of the detector output
        of BOTH arms: for each model (YOLOE, LOFO) and each picture (twin 5 Hz tick / displayed video picture), an existing
        top-1 box is removed with probability q_drop = only_rerun / (both + only_rerun) and, if the model has no box, the
        box of the same model from the nearest picture of the same arm (twin: S1 ticks within +-2 ticks; video: lossless
        decodes of the sampled frames within +-6 frames) is added with probability q_add = only_authors / (only_authors +
        neither). The same picture always gets the same perturbation within a draw (hash-seeded), as a deterministic
        detector would. 20 draws (seeds 159000 + i), nominal geometry, Ccal (50 CRN replicates): whole-flight twin
        (s155.twin_run) and matched task (s155.task_clip). Box jitter (median IoU 0.77-0.87) is not propagated.
Usage: PY s159_v5b_retire_repeat.py retire | gpu | perturb [--draws 20] | tables
Outputs: tables/t_v5b_retire_contingency.csv/.tex, t_v5b_retire_cells.csv, t_v5b_repeat_gpu.csv/.json,
  t_v5b_repeat_perturb.csv/.json; local_data/evidence_20261028/V5b/perturb/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from common import EVID, FLIGHT_ORDER, HEAVY  # noqa: E402

V5B = HEAVY / "V5b"
TABLES = EVID / "tables"
GAPS = (0.0, 2.0, 10.0)


# ----------------------------------------------------------------------------------------------- (A) retirements
def visits(V, t, gap):
    idx = np.where(V)[0]
    if not len(idx):
        return []
    runs = []; s = idx[0]; prev = idx[0]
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


def retire():
    import s83_twinB_core as B
    import s85_twinB_retire as RT
    TL, _ = B.load_blind("dt0", log=lambda *a: None)
    U, ev = RT.draw(TL, 50)
    rows = []
    for e in ev:
        tl = TL[e["fi"]]; t = tl["t"]; V = tl["V"][:, e["k"]]
        after = t >= e["t_ret"]
        v = V[after]
        rec = {"rollout": e["r"], "flight_id": e["fid"], "support": e["pid"], "t_ret_s": e["t_ret"], "t_disc_s": e["t_disc"], "t_end_s": e["t_end"],
               "in_view_at_ret": bool(v[0]) if len(v) else False, "later_view_s85": bool(v.any())}
        for g in GAPS:
            vs = visits(V, t, g)
            nv = [a for a, _ in vs if a > e["t_ret"] + 1e-9]
            rec[f"new_view_G{g:g}"] = bool(nv)
            rec[f"t_to_new_view_G{g:g}_s"] = float(nv[0] - e["t_ret"]) if nv else np.nan
        # time the current visit (if in view at t_ret) stays in view after t_ret
        if rec["in_view_at_ret"]:
            i0 = int(np.where(after)[0][0]); j = i0
            while j < len(V) and V[j]:
                j += 1
            rec["rest_of_current_visit_s"] = float(t[j - 1] - e["t_ret"])
        rows.append(rec)
    E = pd.DataFrame(rows)
    # check against T5's event table (same order: events of s85 for each policy)
    T5 = pd.read_csv(TABLES / "t_t5_retire_events.csv")
    t5 = T5[T5.policy == "EpiR1"].reset_index(drop=True)
    chk = {"n_events": len(E), "t_ret_max_abs_diff_s": float(np.abs(t5.t_ret_s.values - E.t_ret_s.values).max()),
           "in_view_at_ret_equal": bool((t5.in_fov_at_ret.astype(bool).values == E.in_view_at_ret.values).all()),
           "observable_equal": bool((t5.observable_s85.astype(bool).values == E.later_view_s85.values).all()),
           "new_view_G0_equal": bool((t5.reviewed_new_visit_G0.astype(bool).values == E.new_view_G0.values).all()),
           "new_view_G2_equal": bool((t5.reviewed_new_visit_G2.astype(bool).values == E.new_view_G2.values).all())}
    E.to_csv(V5B / "retire_events_geometry.csv", index=False, float_format="%.4f")
    # contingency
    ct = []
    for g in GAPS:
        nv = E[f"new_view_G{g:g}"]; iv = E.in_view_at_ret
        lv = E.later_view_s85
        cells = {"in_view_and_new_view (re-entry)": int((iv & nv).sum()), "in_view_no_new_view (rest of current pass only)": int((iv & ~nv).sum()),
                 "not_in_view_new_view": int((~iv & nv).sum()),
                 "not_in_view_later_view_merged_into_current_visit": int((~iv & ~nv & lv).sum()),
                 "not_in_view_no_later_view": int((~iv & ~lv).sum())}
        if g == 0:
            assert cells["not_in_view_later_view_merged_into_current_visit"] == 0
        ct.append({"G_s": g, **cells, "in_view_at_ret": int(iv.sum()), "new_view": int(nv.sum()), "later_view_s85": int(E.later_view_s85.sum()),
                   "total": len(E)})
    CT = pd.DataFrame(ct)
    CT.to_csv(TABLES / "t_v5b_retire_contingency.csv", index=False)
    # detection by cell (T5 events, Ccal; flag after t_ret with the proxy shown at t_ret; placebo for comparison)
    cell = np.where(E.in_view_at_ret & E.new_view_G0, "A_in_view_reentry", np.where(E.in_view_at_ret, "B_in_view_rest_of_pass",
                    np.where(E.new_view_G0, "C_new_view", "D_no_later_view")))
    det_rows = []
    for pol in ("EpiR1", "Bernoulli", "AoI30", "HoldLast"):
        tp = T5[T5.policy == pol].reset_index(drop=True)
        for cname in sorted(set(cell)):
            m = cell == cname
            sh = tp.ret_shown_at_ret.astype(bool).values & m
            det_rows.append({"policy": pol, "cell": cname, "n_events": int(m.sum()), "n_shown_at_ret": int(sh.sum()),
                             "flag_after_pct_of_shown": float(100 * tp.ret_flag_after.astype(bool).values[sh].mean()) if sh.any() else np.nan,
                             "placebo_flag_after_pct": float(100 * tp.pl_flag_after.astype(bool).values[tp.pl_shown_at_ret.astype(bool).values & m].mean())
                             if (tp.pl_shown_at_ret.astype(bool).values & m).any() else np.nan,
                             "unwarned_presence_s_mean": float(tp.ret_unw_s.values[m].mean()), "unwarned_in_fov_s_mean": float(tp.ret_unw_in_s.values[m].mean()),
                             "median_ttw_s": float(np.nanmedian(tp.ret_ttw.values[m])) if np.isfinite(tp.ret_ttw.values[m]).any() else np.nan})
    pd.DataFrame(det_rows).to_csv(TABLES / "t_v5b_retire_cells.csv", index=False, float_format="%.3f")
    by_pass = E.assign(cell=cell).groupby(["flight_id", "support", "cell"]).size().unstack(fill_value=0)
    by_pass.to_csv(TABLES / "t_v5b_retire_by_pass.csv")
    r0 = CT[CT.G_s == 0].iloc[0]
    L = ["% generated by evidence_20261028/scripts/s159_v5b_retire_repeat.py (agent V5b): partition of the 200 synthetic retirements",
         r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r" & New view after $t_{\mathrm{ret}}$ & No new view & Total \\", r"\midrule",
         f"In view at $t_{{\\mathrm{{ret}}}}$ & {r0['in_view_and_new_view (re-entry)']} (re-entry) & {r0['in_view_no_new_view (rest of current pass only)']} & {r0.in_view_at_ret} \\\\",
         f"Not in view at $t_{{\\mathrm{{ret}}}}$ & {r0.not_in_view_new_view} & {r0.not_in_view_no_later_view} & {r0.total - r0.in_view_at_ret} \\\\",
         r"\midrule", f"Total & {r0.new_view} & {r0.total - r0.new_view} & {r0.total} \\\\", r"\bottomrule", r"\end{tabular}"]
    (TABLES / "t_v5b_retire_contingency.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    (TABLES / "t_v5b_retire_checks.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    print(CT.to_string()); print(chk); print(pd.DataFrame(det_rows).to_string()); print(by_pass)


# ----------------------------------------------------------------------------------------------- (B1) GPU batches
def gpu():
    import s131_v4_lib as L
    cids = [c["clip"] for c in L.clips("neutral")]
    prow = []
    for c in L.clips("neutral"):
        for cfg in ("h264", "h265"):
            v4 = json.loads((c["out_dir"] / f"det_mc_{cfg}_500.json").read_text())
            rr_f = V5B / "clips" / c["clip"] / f"det_rerun_{cfg}_500.json"
            if not rr_f.exists():
                continue
            rr = json.loads(rr_f.read_text())
            for h, v in rr.items():
                if h not in v4:
                    continue
                a = {x[0]: x for x in v4[h]["M"]}; b = {x[0]: x for x in v["M"]}
                same_set = set(a) == set(b)
                dbox = max((max(abs(p - q) for p, q in zip(a[k][2:6], b[k][2:6])) for k in set(a) & set(b)), default=0.0)
                dconf = max((abs(a[k][1] - b[k][1]) for k in set(a) & set(b)), default=0.0)
                prow.append({"clip": c["clip"], "cfg": cfg, "hash": h, "same_model_set": same_set, "max_box_diff_px": dbox, "max_conf_diff": dconf,
                             "box_diff_gt_1px": dbox > 1.0})
    P = pd.DataFrame(prow)
    import s157_v5b_channels as V
    V.install()
    v4 = pd.concat([pd.read_pickle(L.V4 / "score" / f"score_{c}.pkl") for c in cids], ignore_index=True)
    v4 = v4[(v4.variant == "main") & (v4.det == "M") & (v4.rate == "5Hz") & (v4.cond == "Ccal") & v4.stream.isin(["h264_500", "h265_500", "twin"])]
    rr = pd.concat([pd.read_pickle(V5B / "score" / f"score_{c}_rerun.pkl") for c in cids], ignore_index=True)
    rr = rr[rr.cond == "Ccal_rerun"]
    k = ["clip", "stream", "mc", "ident", "mem"]
    m = rr.merge(v4[k + ["tp", "fa", "n", "pairs"]], on=k, suffixes=("_rerun", "_v4"))
    m["d_tp"] = m.tp_rerun - m.tp_v4; m["d_fa"] = m.fa_rerun - m.fa_v4
    agg = []
    for (ident, mem), g in m[m.stream != "twin"].groupby(["ident", "mem"]):
        rec = {"ident_mem": f"{ident}/{mem}", "n_rollouts": int(g.groupby(["clip", "stream", "mc"]).ngroups),
               "rollouts_with_tp_diff": int((g.groupby(["clip", "stream", "mc"]).d_tp.apply(lambda s: (s != 0).any())).sum()),
               "max_abs_tp_diff": int(g.d_tp.abs().max()), "rollouts_with_fa_diff": int((g.groupby(["clip", "stream", "mc"]).d_fa.apply(lambda s: (s != 0).any())).sum())}
        for s in ("h264_500", "h265_500"):
            gs = g[g.stream == s]
            a_ = gs.groupby("mc").tp_rerun.sum() / gs.groupby("mc").pairs_v4.sum()
            b_ = gs.groupby("mc").tp_v4.sum() / gs.groupby("mc").pairs_v4.sum()
            rec[f"recall_{s}_v4"] = float(100 * b_.mean()); rec[f"recall_{s}_rerun"] = float(100 * a_.mean())
            rec[f"recall_{s}_delta_pp"] = float(100 * (a_ - b_).mean())
            rec[f"recall_{s}_delta_max_rep_pp"] = float(100 * (a_ - b_).abs().max())
        agg.append(rec)
    A = pd.DataFrame(agg)
    twin_eq = bool((m[m.stream == "twin"].d_tp == 0).all())
    summ = {"pictures_compared": int(len(P)), "pictures_same_model_set": int(P.same_model_set.sum()),
            "pictures_box_diff_gt_1px": int(P.box_diff_gt_1px.sum()), "max_box_diff_px": float(P.max_box_diff_px.max()) if len(P) else None,
            "max_conf_diff": float(P.max_conf_diff.max()) if len(P) else None, "twin_rows_identical": twin_eq,
            "v4_check6_twin_ticks": "1548 ticks of 16 clips, 0 set discrepancies, max diff 0.09 px or conf (t_v4_matched_checks.json)"}
    P.to_csv(V5B / "repeat_gpu_pictures.csv", index=False)
    A.to_csv(TABLES / "t_v5b_repeat_gpu.csv", index=False, float_format="%.4f")
    (TABLES / "t_v5b_repeat_gpu.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1)); print(A.to_string())


# ----------------------------------------------------------------------------------------------- (B2) perturbation
def rates():
    r = json.loads((TABLES / "t_detector_rerun_reproducibility.json").read_text())
    q = {}
    for k, lab in (("YOLOE", "YOLOE"), ("YOLOv11n", "LOFO")):
        x = r[k]
        q[lab] = {"drop": x["only_rerun"] / (x["both"] + x["only_rerun"]), "add": x["only_authors"] / (x["only_authors"] + x["neither"])}
    return q


def _u(*key):
    return int.from_bytes(hashlib.sha256("|".join(str(k) for k in key).encode()).digest()[:8], "little") / 2.0 ** 64


def _model(c):
    return "YOLOE" if "YOLOE" in c[0] else "LOFO"


def perturb_list(cands, neigh, draw, key, q):
    """cands: S1-format candidate list; neigh: list of candidate lists of the neighbouring pictures (nearest first)."""
    out = []
    have = {_model(c) for c in cands}
    for c in cands:
        if _u(draw, key, _model(c), "drop") >= q[_model(c)]["drop"]:
            out.append(c)
    for mdl in ("YOLOE", "LOFO"):
        if mdl in have:
            continue
        if _u(draw, key, mdl, "add") < q[mdl]["add"]:
            for nb in neigh:
                b = [c for c in nb if _model(c) == mdl]
                if b:
                    out.append(list(b[0])); break
    out.sort(key=lambda c: 0 if "YOLOE" in c[0] else 1)        # S1 order: YOLOE first, then LOFO
    return out


def perturb(a):
    import s155_v5b_doe as D
    import s73_twinG_feed as T3F
    import s83_twinB_core as B
    import s131_v4_lib as L
    q = rates()
    dense0 = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))
    Dg = D.load_design(); x = D.physical(Dg.iloc[0])
    cal = B.calibration(lambda *z: None)
    out_dir = V5B / "perturb"; out_dir.mkdir(parents=True, exist_ok=True)
    cids = [c["clip"] for c in L.clips("neutral")]
    lossless = {}
    for c in L.clips("neutral"):
        for cfg in ("h264", "h265"):
            ll = json.loads((c["out_dir"] / f"det_lossless_{cfg}_500.json").read_text())
            lossless[(c["clip"], cfg)] = ll
    for i in range(a.draws):
        f = out_dir / f"draw_{i:02d}.json"
        if f.exists():
            continue
        t0 = time.time(); draw = 159000 + i
        pert = {}
        for fid, d in dense0.items():
            fr = sorted(int(k) for k in d)
            pos = {v: j for j, v in enumerate(fr)}
            pd_ = {}
            for k, rec in d.items():
                j = pos[int(k)]
                neigh = [d[str(fr[jj])]["candidates"] for jj in sorted({j - 1, j + 1, j - 2, j + 2}, key=lambda z: abs(z - j)) if 0 <= jj < len(fr)]
                pd_[k] = dict(rec, candidates=perturb_list(rec["candidates"], neigh, draw, (fid, k), q))
            pert[fid] = pd_
        hd = out_dir / f"heavy_{i:02d}"; hd.mkdir(exist_ok=True)
        (hd / "dense_candidates_5hz.json").write_text(json.dumps(pert), encoding="utf-8")

        def override(hd=hd):
            T3F.HEAVY = hd
        tw = D.twin_run(x, f"pert{i}", cal, feed_override=override)
        # matched task: same perturbation of the twin's S1 ticks, and of every displayed video picture
        rows = []
        with D.Patch(x):
            for c in L.clips("neutral"):
                cid = c["clip"]; dfl = pert[c["flight"]]
                twin_fn = lambda f, cd, dfl=dfl: dfl[str(f)]["candidates"]  # noqa: E731

                def video_fn(hh, cd, cid=cid):
                    ll, kk = vid_index[cid]
                    k = kk.get(hh)
                    neigh = []
                    if k is not None:
                        for cfg_ in ("h264", "h265"):
                            l2 = lossless[(cid, cfg_)]
                            for dk in sorted({0, -3, 3, -6, 6}, key=abs):
                                kh = k + dk
                                if 0 <= kh < L.NF and l2["hash"][kh] in l2["det"] and l2["hash"][kh] != hh:
                                    neigh.append(l2["det"][l2["hash"][kh]]["M"])
                    return perturb_list(cd, neigh, draw, ("v", hh), q)
                rows += D.task_clip(cid, x, det_override=(twin_fn, video_fn))
        ts = D.task_summary(rows)
        json.dump({"draw": i, "twin": tw, "task": ts, "seconds": round(time.time() - t0, 1)}, f.open("w"), default=float)
        print(f"draw {i}: {time.time() - t0:.0f} s rule UNW {tw['rule_UNW_all']:.3f} NUIS {tw['rule_NUIS_F']:.3f} "
              f"diff265 {ts['diff_twin_h265_500_BW1_Ccal']:.3f}", flush=True)


vid_index = {}


def build_vid_index():
    """hash of a displayed picture -> output frame k (from the V4 rollouts), for the neighbour lookup."""
    import s131_v4_lib as L
    for c in L.clips("neutral"):
        kk = {}
        for cfg in ("h264", "h265"):
            ll = json.loads((c["out_dir"] / f"det_lossless_{cfg}_500.json").read_text())
            for k, h in enumerate(ll["hash"]):
                kk.setdefault(h, k)
            for l in (c["out_dir"] / f"mc_{cfg}_500.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(l)
                for k, h in r["kh"].items():
                    kk.setdefault(h, int(k))
        vid_index[c["clip"]] = (None, kk)


def perturb_tables():
    import s155_v5b_doe as D
    base_t = json.loads((D.DOE / "twin_000.json").read_text()); base_k = json.loads((D.DOE / "task_000.json").read_text())
    rows = []
    for f in sorted((V5B / "perturb").glob("draw_*.json")):
        d = json.loads(f.read_text())
        rows.append({"draw": d["draw"], **{f"twin_{k}": v for k, v in d["twin"].items() if isinstance(v, (int, float))},
                     **{f"task_{k}": v for k, v in d["task"].items() if isinstance(v, (int, float)) and "Ccal" in k}})
    P = pd.DataFrame(rows)
    keys = [("twin_rule_UNW_all", base_t["rule_UNW_all"]), ("twin_rule_NUIS_F", base_t["rule_NUIS_F"]), ("twin_hold_UNW_all", base_t["hold_UNW_all"]),
            ("twin_phantom_share_215_pct", base_t["phantom_share_215_pct"]), ("twin_rule_live_F_post", base_t["rule_live_F_post"]),
            ("twin_bern_DEL", base_t["bern_DEL"]), ("twin_breakeven_rule_hold", base_t["breakeven_rule_hold"]), ("twin_n_phantom", base_t["n_phantom"]),
            ("task_recall_twin_BW1_Ccal", base_k["recall_twin_BW1_Ccal"]), ("task_recall_h265_500_BW1_Ccal", base_k["recall_h265_500_BW1_Ccal"]),
            ("task_diff_twin_h265_500_BW1_Ccal", base_k["diff_twin_h265_500_BW1_Ccal"]), ("task_diff_twin_h264_500_BW1_Ccal", base_k["diff_twin_h264_500_BW1_Ccal"]),
            ("task_diff_twin_h264_500_R3W0_Ccal", base_k["diff_twin_h264_500_R3W0_Ccal"]), ("task_diff_twin_h265_500_R3W0_Ccal", base_k["diff_twin_h265_500_R3W0_Ccal"])]
    S = []
    for k, b in keys:
        v = P[k].astype(float)
        S.append({"output": k, "nominal": b, "draws": len(v), "mean": v.mean(), "sd": v.std(ddof=1), "min": v.min(), "max": v.max(),
                  "p2.5": v.quantile(0.025), "p97.5": v.quantile(0.975), "mean_minus_nominal": v.mean() - b})
    S = pd.DataFrame(S)
    S.to_csv(TABLES / "t_v5b_repeat_perturb.csv", index=False, float_format="%.4f")
    P.to_csv(V5B / "perturb_draws.csv", index=False, float_format="%.5f")
    (TABLES / "t_v5b_repeat_perturb.json").write_text(json.dumps({"rates": rates(), "n_draws": len(P)}, indent=1), encoding="utf-8")
    print(S.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["retire", "gpu", "perturb", "tables"]); ap.add_argument("--draws", type=int, default=20)
    a = ap.parse_args()
    if a.what == "retire":
        retire()
    elif a.what == "gpu":
        gpu()
    elif a.what == "perturb":
        build_vid_index(); perturb(a)
    else:
        perturb_tables()


if __name__ == "__main__":
    main()
