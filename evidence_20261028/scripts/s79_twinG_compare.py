# -*- coding: utf-8 -*-
"""S79 (agent T3) - dense_G (G's perception chain, s74) vs dense (S2 chain, s36 of agent T2): does any conclusion change?

Reads only per-rollout outputs already produced (no simulation):
  dense   : local_data/evidence_20261028/T/twin2_cal_per_rollout.csv (s36), tables/t_twin2_pareto_cal.csv,
            tables/t_twin2_sens_factorial_effects_cal.csv, T/timelines_T.pkl (s30 cache, for P_D and denominators)
  dense_G : local_data/evidence_20261028/T3/stage_s74/twin2_cal_per_rollout.csv (s74), tables/t_twin2_pareto_cal_G.csv,
            tables/t_twin2_sens_factorial_effects_cal_G.csv, T3/timelines_G.pkl (s73)
The two feeds run on different clocks (the dense_G ticks are the video frames with pose row f + dt_G), so their channel
realisations are not common random numbers: differences carry Welch 95 % CIs over the 50 rollouts of each.
Quantities: live confirmation (post-discovery and all supports), empirical P_D (S2 definition: hits / post-discovery
in-frustum support-ticks within 215 m), UNW, UNW_loss, NUIS, OOFA, DEL, AoII, warned loss-caused episodes (pooled, with
the number of episodes), Pareto zones (dominated policies on (UNW, NUIS, OOFA, DEL) and on (UNW_loss, NUIS, OOFA, DEL)),
the order of the main effects of the factorial, and the denominators.
Usage: PY s79_twinG_compare.py   (from evidence_20261028/scripts/)
Outputs: tables/t_twin2_denseG_vs_dense.csv/.tex, t_twin2_denseG_vs_dense_pareto_zones.csv,
         t_twin2_denseG_vs_dense_sens_order.csv, t_twin2_meta_compare_G.json
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s73_twinG_feed as T3F  # noqa: E402
from common import sha256  # noqa: E402

PR_OLD = C.HEAVY / "T" / "twin2_cal_per_rollout.csv"
PR_NEW = T3F.T3 / "stage_s74" / "twin2_cal_per_rollout.csv"
CONDS = ("C0", "Ccal", "Ctrace_shift", "C1", "Cstress")
POLS = ["EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence", "AoI5", "AoI30", "EpiR2"]
METS = ["live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII"]


def welch(a, b):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    d = a.mean() - b.mean()
    if len(a) < 2 or len(b) < 2:
        return d, np.nan, np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = math.sqrt(va + vb)
    if se == 0:
        return d, d, d
    df = se ** 4 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = st.t.ppf(0.975, df) * se
    return d, d - h, d + h


def stats_feed(TL):
    hit = den = 0
    for tl in TL:
        F = tl["feeds"]["dense"]; m = tl["V"] & (np.cumsum(F, 0) > 0) & (tl["D"] <= C.D_NEAR)
        hit += int((F & m).sum()); den += int(m.sum())
    near = sum(int((tl["D"] <= C.D_NEAR).sum()) for tl in TL); inF = sum(int((tl["V"] & (tl["D"] <= C.D_NEAR)).sum()) for tl in TL)
    disc = sorted({f"{tl['fid']}:{p}" for tl in TL for j, p in enumerate(tl["pids"]) if tl["feeds"]["dense"][:, j].any()})
    sup = sorted({d.split(":")[1] for d in disc})
    return {"P_D_empirical": hit / max(1, den), "hits": hit, "post_disc_inF": den, "U": near, "U_F": inF, "U_O": near - inF,
            "ticks": int(sum(len(tl["t"]) for tl in TL)), "det_ticks": int(sum(tl["feeds"]["dense"].sum() for tl in TL)),
            "passes": len(disc), "supports_discovered": len(sup), "supports": ";".join(sup)}


def main():
    with (C.HEAVY / "T" / "timelines_T.pkl").open("rb") as f:
        TL_old = pickle.load(f)
    TL_new = T3F.build_timelines_G()
    fs = {"dense": stats_feed(TL_old), "dense_G": stats_feed(TL_new)}
    po = pd.read_csv(PR_OLD); pn = pd.read_csv(PR_NEW)

    def arr(df, c, p, k):
        x = df[(df.condition == c) & (df.policy == p) & (df.metric == k)].sort_values("rollout").value.to_numpy(float)
        return x
    par_o = pd.read_csv(C.TABLES / "t_twin2_pareto_cal.csv"); par_n = pd.read_csv(C.TABLES / "t_twin2_pareto_cal_G.csv")
    rows = []
    for c in CONDS:
        for p in POLS:
            for k in METS + ["ep_loss_warned_pct"]:
                if k == "ep_loss_warned_pct":
                    ro = par_o[(par_o.condition == c) & (par_o.policy == p)]; rn = par_n[(par_n.condition == c) & (par_n.policy == p)]
                    if not len(ro) or c == "C0":
                        continue
                    rows.append({"condition": c, "policy": p, "metric": "ep_loss_warned_pooled_pct",
                                 "dense": f"{ro.ep_loss_warned_pooled_pct.iloc[0]:.1f} {ro.ep_loss_warned_pooled_boot_ci95.iloc[0]} (n_ep={int(ro.ep_loss_total.iloc[0])})",
                                 "dense_G": f"{rn.ep_loss_warned_pooled_pct.iloc[0]:.1f} {rn.ep_loss_warned_pooled_boot_ci95.iloc[0]} (n_ep={int(rn.ep_loss_total.iloc[0])})",
                                 "mean_dense": ro.ep_loss_warned_pooled_pct.iloc[0], "mean_dense_G": rn.ep_loss_warned_pooled_pct.iloc[0],
                                 "diff_G_minus_dense": round(rn.ep_loss_warned_pooled_pct.iloc[0] - ro.ep_loss_warned_pooled_pct.iloc[0], 2),
                                 "welch_ci95": "", "significant_95": ""})
                    continue
                a, b = arr(pn, c, p, k), arr(po, c, p, k)
                if not len(a) or not len(b):
                    continue
                d, lo, hi = welch(a, b)
                rows.append({"condition": c, "policy": p, "metric": k, "dense": C.fmt_ci(b, 2), "dense_G": C.fmt_ci(a, 2),
                             "mean_dense": round(float(np.nanmean(b)), 3), "mean_dense_G": round(float(np.nanmean(a)), 3),
                             "diff_G_minus_dense": round(float(d), 3),
                             "welch_ci95": f"[{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) and lo != hi else "",
                             "significant_95": bool(np.isfinite(lo) and (lo > 0 or hi < 0)) if len(a) > 1 else ""})
    with (C.TABLES / "t_twin2_denseG_vs_dense.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Pareto zones
    zones = []
    for c in CONDS:
        for lab, df in (("dense", par_o), ("dense_G", par_n)):
            d = df[df.condition == c]
            zones.append({"condition": c, "feed": lab,
                          "dominated_UNW_axis": ";".join(d[~d.pareto_UNWall_NUIS_OOFA_DEL.astype(bool)].policy),
                          "dominated_UNWloss_axis": ";".join(d[~d.pareto_UNWloss_NUIS_OOFA_DEL.astype(bool)].policy)})
    pd.DataFrame(zones).to_csv(C.TABLES / "t_twin2_denseG_vs_dense_pareto_zones.csv", index=False)
    # sensitivity: order of main effects (|effect|) for the contract and Epistemic-PD
    so = []
    for lab, fn in (("dense", "t_twin2_sens_factorial_effects_cal.csv"), ("dense_G", "t_twin2_sens_factorial_effects_cal_G.csv")):
        e = pd.read_csv(C.TABLES / fn)
        for pol in ("EpiR1", "EpiPD"):
            for k in ("NUIS_F", "UNW_all", "UNW_loss", "live_F_post"):
                x = e[(e.policy == pol) & (e.metric == k) & (e.order == 1)].copy()
                x["a"] = x.effect.abs(); x = x.sort_values("a", ascending=False)
                so.append({"feed": lab, "policy": pol, "metric": k,
                           "order_by_abs_main_effect": " > ".join(f"{r.term}({r.effect:+.2f})" for r in x.itertuples()),
                           "max_abs_2fi": round(float(e[(e.policy == pol) & (e.metric == k) & (e.order == 2)].effect.abs().max()), 3)})
    pd.DataFrame(so).to_csv(C.TABLES / "t_twin2_denseG_vs_dense_sens_order.csv", index=False)
    # compact tex (Ccal)
    get = lambda c, p, k, fd: next((r[fd] for r in rows if r["condition"] == c and r["policy"] == p and r["metric"] == k), "--")  # noqa: E731
    L = [r"% generated by evidence_20261028/scripts/s79_twinG_compare.py", r"\begin{tabular}{@{}llll@{}}", r"\toprule",
         r"Quantity (Ccal) & Policy & S2 chain (\texttt{dense}) & G chain (\texttt{dense\_G}) \\", r"\midrule",
         rf"Detection ticks associated / supports discovered & -- & {fs['dense']['det_ticks']} / {fs['dense']['supports_discovered']} & {fs['dense_G']['det_ticks']} / {fs['dense_G']['supports_discovered']} \\",
         rf"Empirical $P_D$ (post-discovery, in FoV) & -- & {fs['dense']['P_D_empirical']:.3f} & {fs['dense_G']['P_D_empirical']:.3f} \\",
         rf"$U_F$ / $U_O$ (support-ticks) & -- & {fs['dense']['U_F']} / {fs['dense']['U_O']} & {fs['dense_G']['U_F']} / {fs['dense_G']['U_O']} \\"]
    for k, lab in (("live_F_post", r"Live confirmation after discovery (\%)"), ("live_F_all", r"Live confirmation, all supports (\%)")):
        L.append(f"{lab} & any & {get('Ccal', 'EpiR1', k, 'dense')} & {get('Ccal', 'EpiR1', k, 'dense_G')} \\\\")
    for p in ("EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence"):
        for k, lab in (("UNW_all", r"UNW (\% $U_F$)"), ("UNW_loss", r"UNW$_\mathrm{loss}$ (\% $U_F$)"), ("NUIS_F", r"NUIS (\% $U_F$)"),
                       ("OOFA", r"OOFA (\% $U_O$)"), ("DEL", r"DEL (\% $U$)"), ("ep_loss_warned_pooled_pct", r"Warned loss ep. (\%)")):
            if (p == "HoldLast" and k in ("NUIS_F", "OOFA", "DEL", "ep_loss_warned_pooled_pct")) or (p in ("EpiR1", "EpiPD") and k == "DEL"):
                continue
            L.append(f"{lab} & {C.POL_LABEL[p]} & {get('Ccal', p, k, 'dense')} & {get('Ccal', p, k, 'dense_G')} \\\\")
    zc = {z["feed"]: z for z in zones if z["condition"] == "Ccal"}
    L.append(rf"Pareto-dominated (UNW axis) & -- & {zc['dense']['dominated_UNW_axis'].replace('EpiR2', 'Contract R=2')} & {zc['dense_G']['dominated_UNW_axis'].replace('EpiR2', 'Contract R=2')} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (C.TABLES / "t_twin2_denseG_vs_dense.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = {"script": "s79_twinG_compare.py", "agent": "T3", "feed_stats": fs, "pareto_zones": zones,
            "inputs_sha256": {"T/twin2_cal_per_rollout.csv": sha256(PR_OLD), "T3/stage_s74/twin2_cal_per_rollout.csv": sha256(PR_NEW),
                              "T/timelines_T.pkl": sha256(C.HEAVY / "T" / "timelines_T.pkl"), "T3/timelines_G.pkl": sha256(T3F.CACHE),
                              "tables/t_twin2_pareto_cal.csv": sha256(C.TABLES / "t_twin2_pareto_cal.csv"),
                              "tables/t_twin2_pareto_cal_G.csv": sha256(C.TABLES / "t_twin2_pareto_cal_G.csv")}}
    (C.TABLES / "t_twin2_meta_compare_G.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(json.dumps(fs, indent=2))
    print(pd.DataFrame(zones).to_string())
    print(pd.DataFrame(so).to_string())
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(d[d.condition == "Ccal"][["policy", "metric", "dense", "dense_G", "diff_G_minus_dense", "welch_ci95", "significant_95"]].to_string())


if __name__ == "__main__":
    main()
