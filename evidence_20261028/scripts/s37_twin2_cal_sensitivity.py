# -*- coding: utf-8 -*-
"""S37 - Sensitivity analysis rebased to the trace-calibrated headline condition Ccal (agent T2, F-14).

Base point (fixed before running): dense feed, channel T (physical-time GE shared by pose, datagrams and the
R=2 copy), p = 0.058, T_B = 2.39 s (agent C, tables/t_channel_calibration.json -> meta.proposed_condition,
exact values read from the file), tau_s = 1.0 s, ground margin 4 deg, k_int = 3, Epistemic-PD alpha = 0.05,
50 CRN rollouts with the S2/s31 seed rule (77001 + 100*int(1000 p) + round(1000 T_B)), i.e. the base run is
identical to the Ccal run of s31/s36. Metric reference is not varied (true frustum with 4 deg, tau_ref = 1 s).

(1) One-factor-at-a-time: tau_s in {0.6, 1, 2} s; margin in {0, 2, 4, 8} deg; k_int in {1, 3, 5} (R=2 only);
    p in {CI low, point, CI high} = {0.029, 0.058, 0.103} at the base T_B; T_B in {1.12, 2.39, 4.31} s at the
    base p; association dense (nearest support) vs dense_g (r95-gated; P_D refitted on that feed); plus
    channel model GE-calibrated vs trace replay with circular shift (Ctrace_shift, seed 64200).
    tau_AoI is read from the base run (AoI2/5/10/30 are separate policies).
(2) 2^5 full factorial: tau_s {0.6, 2.0}, margin {0, 8}, p {0.029, 0.103}, T_B {1.12, 4.31} s (95 % CI ends of the
    calibration), feed {dense, dense_g}; main effects and two-factor interactions, per rollout index, t-CI.
Outputs: tables/t_twin2_sens_ofat_cal.csv/.tex, t_twin2_sens_factorial_effects_cal.csv/.tex,
t_twin2_meta_sensitivity_cal.json, figures/fig_twin2_sensitivity_cal.pdf/.png, local_data/.../T/s37.log
Usage: PY s37_twin2_cal_sensitivity.py   (from evidence_20261028/scripts/)
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s31_twin2_main as S31  # noqa: E402

RESP_POL = ["EpiR1", "EpiR2", "EpiPD", "Bernoulli", "Persistence", "HoldLast", "AoI2", "AoI5", "AoI10", "AoI30"]
RESP_MET = ["live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "JUST_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct",
            "TTW_mean_s", "TTW_loss_mean_s"]
EPIPD_COL = "#c03f8f"


def main():
    t0 = time.time()
    C.TDIR.mkdir(parents=True, exist_ok=True)
    logf = (C.TDIR / "s37.log").open("w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); logf.write(s + "\n"); logf.flush()
    cal = S31.load_calibration(SimpleNamespace(calib=None), log)
    p0, tb0 = cal["p"], cal["TB"]
    plo, phi = [float(x) for x in cal["p_ci95"]]; tblo, tbhi = [float(x) for x in cal["T_B_ci95"]]
    BASE = dict(p=p0, TB=tb0, tau_s=1.0, margin=4.0, k_int=3, feed="dense", channel="GE")
    log("base", BASE, "p CI", (plo, phi), "T_B CI", (tblo, tbhi))
    TL = C.build_timelines(log=log)
    PDP = {fd: C.pd_params(TL, fd) for fd in ("dense", "dense_g")}
    PDG = {fd: C.pd_global(TL, fd) for fd in ("dense", "dense_g")}
    trace_masks = C.channel_trace(TL, C.N_MC, "shifted")
    cache = {}

    def run(pt):
        cfg = {"tau_s": pt["tau_s"], "margin": pt["margin"], "k_int": pt["k_int"], "feed": pt["feed"]}
        m, _, _ = C.run_condition(TL, pt["p"], pt["TB"], cfg, PDP[pt["feed"]], PDG[pt["feed"]],
                                  n_mc=C.N_MC, cf_cache=cache, alphas=(0.05,),
                                  masks=(trace_masks if pt["channel"] == "trace_shift" else None))
        return m
    levels = {"tau_s": [0.6, 1.0, 2.0], "margin": [0.0, 2.0, 4.0, 8.0], "k_int": [1, 3, 5],
              "p": [plo, p0, phi], "TB": [tblo, tb0, tbhi], "feed": ["dense", "dense_g"], "channel": ["GE", "trace_shift"]}
    ofat_rows, store = [], {}
    base_m = None
    for fac, lv in levels.items():
        for v in lv:
            pt = dict(BASE); pt[fac] = v
            if pt == BASE and base_m is not None:
                m = base_m
            else:
                m = run(pt)
                if pt == BASE:
                    base_m = m
            store[(fac, v)] = m
            for pol in RESP_POL:
                row = {"factor": fac, "level": round(v, 4) if isinstance(v, float) else v, "is_base": pt == BASE, "policy": pol}
                for k in RESP_MET:
                    ci = C.ci_mean(m[pol][k])
                    row[k] = round(ci["mean"], 3) if np.isfinite(ci["mean"]) else ""
                    row[k + "_ci95"] = f"[{ci['lo']:.3f}, {ci['hi']:.3f}]" if ci["n"] > 1 else ""
                ofat_rows.append(row)
            log(f"OFAT {fac}={v} ({time.time() - t0:.0f} s)")
    with (C.TABLES / "t_twin2_sens_ofat_cal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ofat_rows[0])); w.writeheader(); w.writerows(ofat_rows)
    # compact OFAT .tex: contract (R=2 in the k_int rows) and Epistemic-PD
    flab = {"tau_s": r"$\tau_s$ (s)", "margin": r"ground margin ($^\circ$)", "k_int": r"$k_\mathrm{int}$ (R=2)", "p": r"$p$",
            "TB": r"$T_B$ (s)", "feed": "association", "channel": "channel model"}
    vlab = lambda v: {"dense": "nearest", "dense_g": "r95-gated", "GE": "GE calibrated", "trace_shift": "trace, shifted"}.get(v, f"{v:.3g}" if not isinstance(v, str) else v)  # noqa: E731
    L = [r"% generated by evidence_20261028/scripts/s37_twin2_cal_sensitivity.py", r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"Factor & Level & UNW (\% $U_F$) & UNW$_\mathrm{loss}$ (\% $U_F$) & NUIS (\% $U_F$) & OOFA (\% $U_O$) & Warned loss ep. (\%) \\",
         r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Three-state contract (R=2 in the $k_\mathrm{int}$ rows)}} \\"]
    for pol_main in ("EpiR1", "EpiPD"):
        if pol_main == "EpiPD":
            L += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Epistemic-PD ($\alpha=0.05$)}} \\"]
        for fac, lv in levels.items():
            if fac == "k_int" and pol_main == "EpiPD":
                continue
            for i, v in enumerate(lv):
                pol = "EpiR2" if fac == "k_int" else pol_main
                m = store[(fac, v)][pol]
                cells = [C.fmt_ci(m[k], 2) if np.isfinite(np.asarray(m[k], float)).any() else "--"
                         for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "ep_loss_warned_pct")]
                base_mark = r"$^\ast$" if (dict(BASE, **{fac: v}) == BASE) else ""
                L.append(f"{flab[fac] if i == 0 else ''} & {vlab(v)}{base_mark} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (C.TABLES / "t_twin2_sens_ofat_cal.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- 2^5 factorial (CI ends for p and T_B)
    F = {"tau_s": (0.6, 2.0), "margin": (0.0, 8.0), "p": (plo, phi), "TB": (tblo, tbhi), "feed": ("dense", "dense_g")}
    names = list(F)
    design = list(itertools.product([-1, 1], repeat=len(names)))
    Y = {}
    for i, s in enumerate(design):
        pt = dict(BASE)
        for nm, sg in zip(names, s):
            pt[nm] = F[nm][0] if sg < 0 else F[nm][1]
        m = run(pt)
        for pol in ("EpiR1", "EpiPD", "Bernoulli", "HoldLast"):
            for k in ("live_F_post", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII"):
                Y.setdefault((pol, k), []).append(np.asarray(m[pol][k], float))
        log(f"factorial point {i + 1}/32 {pt} ({time.time() - t0:.0f} s)")
    X = np.array(design, float)
    eff_rows = []
    terms = [(j,) for j in range(len(names))] + list(itertools.combinations(range(len(names)), 2))
    for (pol, k), arr in Y.items():
        arr = np.stack(arr)
        grand = arr.mean(0)
        for tm in terms:
            sgn = np.prod(X[:, list(tm)], axis=1)
            eff = (sgn[:, None] * arr).sum(0) / (len(design) / 2)
            ci = C.ci_mean(eff)
            eff_rows.append({"policy": pol, "metric": k, "term": " x ".join(names[j] for j in tm), "order": len(tm),
                             "effect": round(ci["mean"], 4), "ci95_lo": round(ci["lo"], 4), "ci95_hi": round(ci["hi"], 4),
                             "significant_95": bool(ci["lo"] > 0 or ci["hi"] < 0), "grand_mean": round(float(grand.mean()), 4)})
    eff_rows.sort(key=lambda r: (r["policy"], r["metric"], -abs(r["effect"])))
    with (C.TABLES / "t_twin2_sens_factorial_effects_cal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eff_rows[0])); w.writeheader(); w.writerows(eff_rows)
    L = [r"% generated by evidence_20261028/scripts/s37_twin2_cal_sensitivity.py", r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"Policy & Factor (low $\rightarrow$ high) & $\Delta$UNW (pp) & $\Delta$UNW$_\mathrm{loss}$ (pp) & $\Delta$NUIS (pp) & $\Delta$OOFA (pp) & $\Delta$AoII (pp) \\",
         r"\midrule"]
    lab = {"tau_s": r"$\tau_s$ 0.6$\rightarrow$2.0 s", "margin": r"$\Delta\psi_\mathrm{margin}$ 0$\rightarrow$8$^\circ$",
           "p": rf"$p$ {plo:.3f}$\rightarrow${phi:.3f}", "TB": rf"$T_B$ {tblo:.2f}$\rightarrow${tbhi:.2f} s",
           "feed": r"assoc. nearest$\rightarrow$r95-gated"}
    for pol in ("EpiR1", "EpiPD"):
        first = True
        for nm in names:
            cells = []
            for k in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "AOII"):
                r = [x for x in eff_rows if x["policy"] == pol and x["metric"] == k and x["term"] == nm][0]
                cells.append(f"{r['effect']:+.2f} [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]")
            L.append(f"{C.POL_LABEL[pol] if first else ''} & {lab[nm]} & " + " & ".join(cells) + r" \\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (C.TABLES / "t_twin2_sens_factorial_effects_cal.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    fig_ofat(store, levels, BASE)
    meta = {"script": "s37_twin2_cal_sensitivity.py", "agent": "T2", "base": BASE, "calibration": cal,
            "levels": {k: [str(x) for x in v] for k, v in levels.items()}, "factorial": {k: [str(x) for x in v] for k, v in F.items()},
            "seeds": {"GE": "77001 + 100*int(1000 p) + round(1000 T_B)", "trace_shift": C.TRACE_SEEDS["shifted"]},
            "P_D_global": PDG, "P_D_params": PDP, "versions": C.env_versions(), "runtime_s": round(time.time() - t0, 1)}
    (C.TABLES / "t_twin2_meta_sensitivity_cal.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", round(time.time() - t0, 1), "s")
    logf.close()


def fig_ofat(store, levels, BASE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5})
    facs = [("tau_s", r"$\tau_s$ (s)"), ("margin", "ground margin (deg)"), ("k_int", r"$k_\mathrm{int}$ (R=2)"),
            ("p", rf"$p$ ($T_B$={BASE['TB']:.2f} s)"), ("TB", rf"$T_B$ (s), $p$={BASE['p']:.3f}"), ("feed", "association"),
            ("channel", "channel model")]
    rows = [("UNW_all", "stale in-FoV, no warning\n(% of in-FoV)"), ("NUIS_F", "warnings a perfect link\nwould also raise (% of in-FoV)"),
            ("OOFA", "alarms on out-of-FoV\nsupports (% of out-of-FoV)")]
    pols = [("EpiR1", "#2a78d6", "o"), ("EpiPD", EPIPD_COL, "h"), ("Bernoulli", "#1baf7a", "P")]
    tick = {"dense": "nearest", "dense_g": "r95", "GE": "GE cal.", "trace_shift": "trace"}
    fig, axs = plt.subplots(len(rows), len(facs), figsize=(7.4, 5.0), sharey="row")
    for j, (fac, xl) in enumerate(facs):
        lv = levels[fac]; xs = np.arange(len(lv))
        for i, (k, yl) in enumerate(rows):
            ax = axs[i, j]
            for pol, col, mk in pols:
                pp = "EpiR2" if (fac == "k_int" and pol == "EpiR1") else pol
                ms = [C.ci_mean(store[(fac, v)][pp][k]) for v in lv]
                ax.errorbar(xs, [c["mean"] for c in ms], yerr=[c["hw"] for c in ms], color=col, marker=mk, ms=3.5, lw=1.0,
                            elinewidth=0.6, capsize=1.5)
            bi = [ii for ii, v in enumerate(lv) if v == BASE[fac]]
            for ii in bi:
                ax.axvline(ii, color="#b5b5b2", lw=0.6, ls=":", zorder=0)
            ax.set_xticks(xs)
            ax.set_xticklabels([tick[v] if isinstance(v, str) else "%.3g" % v for v in lv], fontsize=5.8)
            if i == len(rows) - 1:
                ax.set_xlabel(xl, fontsize=6.3)
            if j == 0:
                ax.set_ylabel(yl, fontsize=6.3)
    h = [Line2D([], [], color=c, marker=mk, ms=3.5, lw=1.0, label=(C.POL_LABEL[p] + (" (R=2 in the k_int column)" if p == "EpiR1" else "")))
         for p, c, mk in pols] + [Line2D([], [], color="#b5b5b2", lw=0.6, ls=":", label="base point (calibrated channel)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(C.FIGS / f"fig_twin2_sensitivity_cal.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


if __name__ == "__main__":
    main()
