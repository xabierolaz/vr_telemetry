# -*- coding: utf-8 -*-
"""S111 (agent R) - Twin with BLIND TRACK IDENTITY (T4, s83/s84) under the cellular-trace condition (Ccell).

Nothing of T4 is modified: the simulator, scoring, bootstrap and Pareto code are imported from s83_twinB_core and
s84_twinB_main (run_all, pareto_flags, pareto_flags_sig, pooled_warned, cluster_boot, per_rollout) and called with an
extra channel condition, as T4 did with s30.
Conditions (50 CRN rollouts each; C0 = one deterministic lossless rollout):
  C0, Ccal, Ctrace_shift : s83.conditions (same seeds and clock as s84) -> recomputed here and checked against
                           tables/t_twinB_metrics_long.csv (must be identical);
  Ccell                  : s110.twin_masks(TL, "Ccell")   = s99 DUCC LTE uplink window, source "pooled", replicate r = rollout r;
  Ccell_C                : s110.twin_masks(TL, "Ccell_C") = the same with DUCC site C (lossiest site), cellular stress.
  One realisation per (flight, r) drops the 5 Hz obstacle datagrams, the R = 2 copy and the 20 Hz pose packets.
Uncertainty: channel CI (t over the 50 rollouts) and between-pass CI (two-stage cluster bootstrap of s83, B = 2000,
seed 84084, flight x support clusters), as in s84.
Usage: PY s111_cell_twin_main.py   (from evidence_20261028/scripts/)
Outputs: tables/t_cell_twin_metrics_long.csv, t_cell_twin_main.csv/.tex, t_cell_twin_diff.csv, t_cell_twin_meta_main.json;
         local_data/evidence_20261028/R/s111_acc.pkl, R/s111.log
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
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402
import s84_twinB_main as M  # noqa: E402
import s110_cell_channels as CC  # noqa: E402

RDIR = B.HEAVY / "R"
CONDS = ("C0", "Ccal", "Ctrace_shift", "Ccell", "Ccell_C")
TEXL = {"C0": "Lossless", "Ccal": "Ccal (GE, C2 uplink)", "Ctrace_shift": "Ctrace\\_shift (C2 trace)",
        "Ccell": "Ccell (DUCC LTE, pooled)", "Ccell_C": "Ccell\\_C (DUCC LTE, site C)"}
POLS_TAB = ("EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence", "AoI5", "AoI30")
MET_TAB = ("live_F_post", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "ep_loss_warned_pct")


def main():
    RDIR.mkdir(parents=True, exist_ok=True)
    log, fh = B.logger(RDIR / "s111.log")
    t_start = time.time()
    TL, _ = B.load_blind("dt0", log=log)
    TLs = B.support_feed_TL(TL)
    pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
    cal = B.calibration(log)
    conds = B.conditions(TL, cal, ("C0", "Ccal", "Ctrace_shift"))
    cellp = {}
    for cn in ("Ccell", "Ccell_C"):
        mk, pe = CC.twin_masks(TL, cn)
        cellp[cn] = pe
        conds.append((cn, pe, float("nan"), mk))
        log(f"{cn}: mean realised obstacle-datagram loss {100 * pe:.3f} %")
    cfg = dict(C.BASE_CFG)
    res, _ = M.run_all(TL, conds, cfg, pdp, PDg, log)
    CL = B.clusters(TL)
    lab_pass = np.array([f"{a}|{b}" for a, b in CL]); lab_fl = np.array([a for a, _ in CL])

    # ---------- long table (same layout as t_twinB_metrics_long.csv)
    long_rows = []
    for lab, R_ in res.items():
        for pol in C.policy_names(M.ALPHAS):
            pr = R_["pr"][pol]; acc = R_["acc"][pol]
            for k in M.KEYM:
                c = C.ci_mean(np.asarray(pr[k], float))
                row = {"condition": lab, "p_loss": R_["p"], "T_B_s": R_["TB"], "policy": pol, "metric": k,
                       "mean": round(c["mean"], 4) if np.isfinite(c["mean"]) else "", "ci95_lo": round(c["lo"], 4) if c["n"] > 1 else "",
                       "ci95_hi": round(c["hi"], 4) if c["n"] > 1 else "", "n_rollouts": c["n"], "by_construction": M.by_construction(pol, k)}
                if k in B.RATIO or k in B.MEANS:
                    pt, lo, hi, K = B.cluster_boot(acc, k, lab_pass)
                    row.update(pooled=round(pt, 4) if np.isfinite(pt) else "", pass_boot_lo=round(lo, 4) if np.isfinite(lo) else "",
                               pass_boot_hi=round(hi, 4) if np.isfinite(hi) else "", n_pass_clusters=K)
                    pt, lo, hi, K = B.cluster_boot(acc, k, lab_fl)
                    row.update(flight_boot_lo=round(lo, 4) if np.isfinite(lo) else "", flight_boot_hi=round(hi, 4) if np.isfinite(hi) else "",
                               n_flight_clusters=K)
                long_rows.append(row)
    fields = list(dict.fromkeys(k for r in long_rows for k in r))
    with (B.TABLES / "t_cell_twin_metrics_long.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(long_rows)

    # ---------- check against T4 (C0, Ccal, Ctrace_shift must be identical to s84)
    import pandas as pd
    t4 = pd.read_csv(B.TABLES / "t_twinB_metrics_long.csv")
    mine = pd.DataFrame(long_rows)
    chk = {}
    for lab in ("C0", "Ccal", "Ctrace_shift"):
        a = t4[t4.condition == lab].set_index(["policy", "metric"])["mean"]
        b = mine[mine.condition == lab].set_index(["policy", "metric"])["mean"]
        j = pd.concat([pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")], axis=1, keys=["t4", "r"]).dropna()
        chk[lab] = {"n_compared": int(len(j)), "max_abs_diff": float((j.t4 - j.r).abs().max()) if len(j) else None}
    log("check vs t_twinB_metrics_long.csv:", chk)

    # ---------- compact table: headline metrics with channel CI and between-pass CI, Pareto flags
    flags = {}
    for lab, R_ in res.items():
        means = {pol: {k: float(np.nanmean(R_["pr"][pol][k])) for k in ("UNW_all", "NUIS_F", "OOFA", "DEL")} for pol in C.POLICIES}
        fa = M.pareto_flags(means, ["UNW_all", "NUIS_F", "OOFA", "DEL"])
        fs = M.pareto_flags_sig(R_["pr"], C.POLICIES, ["UNW_all", "NUIS_F", "OOFA", "DEL"]) if lab != "C0" else fa
        flags[lab] = (fa, fs)
    crow = []
    for lab in CONDS:
        R_ = res[lab]
        for pol in C.POLICIES:
            for k in MET_TAB:
                acc = R_["acc"][pol]
                c = C.ci_mean(R_["pr"][pol][k])
                pt, lo, hi, K = B.cluster_boot(acc, k, lab_pass)
                row = {"condition": lab, "realised_datagram_loss_pct": round(100 * R_["p"], 4) if lab != "C0" else 0.0,
                       "policy": pol, "label": C.POL_LABEL[pol], "metric": k, "by_construction": M.by_construction(pol, k),
                       "mean_rollouts": round(c["mean"], 4) if np.isfinite(c["mean"]) else "",
                       "channel_ci95_lo": round(c["lo"], 4) if c["n"] > 1 and np.isfinite(c["lo"]) else "",
                       "channel_ci95_hi": round(c["hi"], 4) if c["n"] > 1 and np.isfinite(c["hi"]) else "",
                       "pooled": round(pt, 4) if np.isfinite(pt) else "", "pass_boot_lo": round(lo, 4) if np.isfinite(lo) else "",
                       "pass_boot_hi": round(hi, 4) if np.isfinite(hi) else "", "n_pass_clusters": K,
                       "pareto_4obj": flags[lab][0][pol], "pareto_4obj_paired_sig": flags[lab][1][pol]}
                if k == "ep_loss_warned_pct":
                    pw = M.pooled_warned(acc)
                    row.update(pooled_warned_pct=round(pw["share"], 3) if np.isfinite(pw["share"]) else "",
                               pooled_warned_rollout_boot_ci95=f"[{pw['lo']:.2f}, {pw['hi']:.2f}]" if np.isfinite(pw["share"]) else "",
                               n_loss_episodes=pw["n_ep"])
                crow.append(row)
    fields = list(dict.fromkeys(k for r in crow for k in r))
    with (B.TABLES / "t_cell_twin_main.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(crow)

    def get(lab, pol, k):
        return next(x for x in crow if x["condition"] == lab and x["policy"] == pol and x["metric"] == k)

    def cell(lab, pol, k, nd=2):
        r = get(lab, pol, k)
        if r["by_construction"]:
            return "--$^{\\dagger}$"
        if k == "ep_loss_warned_pct":
            if lab == "C0" or r.get("pooled_warned_pct", "") == "":
                return "--"
            return f"{r['pooled_warned_pct']:.1f} ({r['n_loss_episodes']})"
        if lab == "C0" and k == "UNW_loss":
            return "--"
        if r["mean_rollouts"] == "":
            return "--"
        s = f"{r['mean_rollouts']:.{nd}f}"
        if lab != "C0" and r["channel_ci95_lo"] != "" and r["channel_ci95_hi"] - r["channel_ci95_lo"] >= 0.005:
            s += f" [{r['channel_ci95_lo']:.{nd}f}, {r['channel_ci95_hi']:.{nd}f}]"
        return s
    L = ["% generated by evidence_20261028/scripts/s111_cell_twin_main.py (blind track identity; cellular-trace condition)",
         r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
         r"Link & Policy & Live after disc. & UNW & UNW$_\mathrm{loss}$ & NUIS & OOFA & DEL & Warned loss silences \\",
         r" & & (\% $U_F^{\mathrm{post}}$) & (\% $U_F$) & (\% $U_F$) & (\% $U_F$) & (\% $U_O$) & (\% $U$) & (\%, pooled (episodes)) \\",
         r"\midrule"]
    for lab in CONDS:
        first = True
        for pol in ("EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence", "AoI30"):
            star = r"$^\star$" if flags[lab][0][pol] else ""
            live = cell(lab, pol, "live_F_post") if pol == "EpiR1" else ""
            if pol == "EpiR1":
                r = get(lab, pol, "live_F_post")
                if r["pass_boot_lo"] != "":
                    live += f" \\{{{r['pass_boot_lo']:.1f}, {r['pass_boot_hi']:.1f}\\}}"
            L.append(f"{TEXL[lab] if first else ''} & {C.POL_LABEL[pol]}{star} & {live} & " +
                     " & ".join(cell(lab, pol, k) for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "ep_loss_warned_pct")) + r" \\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    L.append("% [ ] channel 95 % CI over 50 CRN rollouts; { } between-pass 95 % CI (cluster bootstrap, flight x support); "
             "star = Pareto-efficient on (UNW, NUIS, OOFA, DEL); dagger = by construction")
    (B.TABLES / "t_cell_twin_main.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- differences Ccell - C0 (C0 deterministic) and Ccell - Ccal (independent channels: Welch)
    drow = []
    for lab in ("Ccell", "Ccell_C"):
        for ref in ("C0", "Ccal"):
            for pol in POLS_TAB:
                for k in ("live_F_post", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII"):
                    x = np.asarray(res[lab]["pr"][pol][k], float); y = np.asarray(res[ref]["pr"][pol][k], float)
                    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
                    if not len(x) or not len(y):
                        continue
                    d = x.mean() - y.mean()
                    vx = x.var(ddof=1) / len(x) if len(x) > 1 else 0.0; vy = y.var(ddof=1) / len(y) if len(y) > 1 else 0.0
                    se = math.sqrt(vx + vy)
                    if se > 0:
                        dfw = (vx + vy) ** 2 / ((vx ** 2 / (len(x) - 1) if len(x) > 1 else 0) + (vy ** 2 / (len(y) - 1) if len(y) > 1 else 0))
                        hw = st.t.ppf(0.975, dfw) * se
                    else:
                        hw = 0.0
                    drow.append({"condition": lab, "reference": ref, "policy": pol, "metric": k, "diff": round(float(d), 4),
                                 "ci95": f"[{d - hw:.4f}, {d + hw:.4f}]", "ci_type": "t (reference deterministic)" if ref == "C0" else "Welch"})
    with (B.TABLES / "t_cell_twin_diff.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(drow[0])); w.writeheader(); w.writerows(drow)

    with (RDIR / "s111_acc.pkl").open("wb") as f:
        pickle.dump({lab: {"p": R_["p"], "TB": R_["TB"], "acc": R_["acc"], "disp": R_["disp"]} for lab, R_ in res.items()} | {"_clusters": CL}, f)
    real = []
    for cn in ("Ccell", "Ccell_C"):
        real += CC.realisation_info(cn, [tl["fid"] for tl in TL])
    with (RDIR / "s111_realisations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(real[0])); w.writeheader(); w.writerows(real)
    disp = {lab: {pol: {cls: {k: float(np.mean(v[k])) for k in ("proxy_s_215", "share_of_displayed_215")} for cls, v in res[lab]["disp"][pol].items()}
                  for pol in ("EpiR1", "HoldLast", "Bernoulli")} for lab in CONDS}
    meta = {"script": "s111_cell_twin_main.py", "agent": "R", "conditions": list(CONDS),
            "cell_channel": "s99.CellTraceChannel.from_realization(flight, r, 0.0, source) via s110.twin_masks",
            "realised_obstacle_datagram_loss": cellp, "calibration_Ccal": cal, "cfg": cfg,
            "check_vs_t4": chk, "display_classes_means": disp,
            "seeds": {"Ccell": "s99.seed_of(flight, r, 'pooled') = 99000 + 1000*i_flight + r",
                      "Ccell_C": "s99.seed_of(flight, r, 'C') = 129000 + 1000*i_flight + r",
                      "Ccal/C0/Ctrace_shift": "as s84", "cluster_bootstrap": 84084, "pooled_warned_bootstrap": 36036},
            "inputs_sha256": {"T4/tracks_dt0.pkl": B.sha(B.T4 / "tracks_dt0.pkl"),
                              "C2/cell_realizations_index.csv": B.sha(B.HEAVY / "C2" / "cell_realizations_index.csv"),
                              "C2/cell_realizations_bursts.csv.gz": B.sha(B.HEAVY / "C2" / "cell_realizations_bursts.csv.gz"),
                              "scripts/s83_twinB_core.py": B.sha(B.SCRIPTS / "s83_twinB_core.py"),
                              "scripts/s84_twinB_main.py": B.sha(B.SCRIPTS / "s84_twinB_main.py"),
                              "scripts/s99_cell_trace_channel.py": B.sha(B.SCRIPTS / "s99_cell_trace_channel.py")},
            "versions": C.env_versions(), "runtime_s": round(time.time() - t_start, 1)}
    (B.TABLES / "t_cell_twin_meta_main.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", meta["runtime_s"], "s")
    fh.close()


if __name__ == "__main__":
    main()
