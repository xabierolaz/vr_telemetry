# -*- coding: utf-8 -*-
"""S32 - Sensitivity analysis / design of experiments on the twin model (F-14).

Base point (fixed before running): dense feed, channel T, p = 0.15, T_B = 1.03 s, tau_s = 1.0 s,
ground margin 4 deg, k_int = 3, Epistemic-PD alpha = 0.05, 50 CRN rollouts (S2 seeds).
Metric reference is NOT varied (true frustum with 4 deg, tau_ref = 1.0 s; see s30 docstring), so a
change of tau_s or of the ground margin is a change of the POLICY judged against a fixed truth.

(1) One-factor-at-a-time: tau_s in {0.6, 1.0, 2.0} s; margin in {0, 2, 4, 8} deg; k_int in {1, 3, 5}
    (only R=2 reacts); p in {0, 0.05, 0.15, 0.30} at T_B = 1.03 s; T_B in {0.037, 0.25, 1.03, 3.09} s at
    p = 0.15; detector feed dense vs dense_g (P_D of the stream, P_D(d) refitted LOFO on that feed);
    tau_AoI and alpha are read from the base run (they are policies / policy variants).
(2) 2^5 full factorial on tau_s {0.6, 2.0}, margin {0, 8}, p {0.05, 0.30}, T_B {0.25, 3.09} s,
    feed {dense, dense_g}; main effects and two-factor interactions with 95 % CI over rollouts
    (effect computed per rollout index, t-interval over the 50 rollouts).
Outputs: tables/t_twin2_sens_ofat.csv, t_twin2_sens_factorial_effects.csv/.tex,
figures/fig_twin2_sensitivity.pdf/.png, local_data/.../T/s32.log
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402

RESP_POL = ["EpiR1", "EpiR2", "EpiPD", "Bernoulli", "Persistence", "HoldLast", "AoI5", "AoI30"]
RESP_MET = ["live_F_post", "UNW_all", "UNW_loss", "NUIS_F", "JUST_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct",
            "TTW_mean_s", "TTW_loss_mean_s"]
BASE = dict(p=0.15, TB=C.TB_L5, tau_s=1.0, margin=4.0, k_int=3, feed="dense")


def main():
    t0 = time.time()
    logf = (C.TDIR / "s32.log").open("w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); logf.write(s + "\n"); logf.flush()
    TL = C.build_timelines(log=log)
    PDP = {fd: C.pd_params(TL, fd) for fd in ("dense", "dense_g")}
    PDG = {fd: C.pd_global(TL, fd) for fd in ("dense", "dense_g")}
    log("P_D global", PDG)
    cache = {}

    def run(pt, n_mc=C.N_MC):
        cfg = {"tau_s": pt["tau_s"], "margin": pt["margin"], "k_int": pt["k_int"], "feed": pt["feed"]}
        m, _, _ = C.run_condition(TL, pt["p"], pt["TB"], cfg, PDP[pt["feed"]], PDG[pt["feed"]],
                                  n_mc=(1 if pt["p"] <= 0 else n_mc), cf_cache=cache, alphas=(0.05,))
        return m
    # ---------------- OFAT
    levels = {"tau_s": [0.6, 1.0, 2.0], "margin": [0.0, 2.0, 4.0, 8.0], "k_int": [1, 3, 5],
              "p": [0.0, 0.05, 0.15, 0.30], "TB": [5 / 136.0, 0.25, C.TB_L5, C.TB_L15], "feed": ["dense", "dense_g"]}
    ofat_rows = []
    ofat_store = {}
    for fac, lv in levels.items():
        for v in lv:
            pt = dict(BASE); pt[fac] = v
            m = run(pt)
            ofat_store[(fac, v)] = m
            for pol in RESP_POL:
                row = {"factor": fac, "level": round(v, 4) if isinstance(v, float) else v, "is_base": pt == BASE, "policy": pol}
                for k in RESP_MET:
                    ci = C.ci_mean(m[pol][k])
                    row[k] = round(ci["mean"], 3); row[k + "_ci95"] = f"[{ci['lo']:.3f}, {ci['hi']:.3f}]" if ci["n"] > 1 else ""
                ofat_rows.append(row)
            log(f"OFAT {fac}={v} ({time.time() - t0:.0f} s)")
    with (C.TABLES / "t_twin2_sens_ofat.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ofat_rows[0])); w.writeheader(); w.writerows(ofat_rows)
    # ---------------- 2^5 factorial
    F = {"tau_s": (0.6, 2.0), "margin": (0.0, 8.0), "p": (0.05, 0.30), "TB": (0.25, C.TB_L15), "feed": ("dense", "dense_g")}
    names = list(F)
    design = list(itertools.product([-1, 1], repeat=len(names)))
    Y = {}  # (pol, metric) -> array (n_points, R)
    for i, s in enumerate(design):
        pt = dict(BASE)
        for nm, sg in zip(names, s):
            pt[nm] = F[nm][0] if sg < 0 else F[nm][1]
        m = run(pt)
        for pol in ("EpiR1", "EpiPD", "Bernoulli"):
            for k in ("live_F_post", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII"):
                Y.setdefault((pol, k), []).append(np.asarray(m[pol][k], float))
        log(f"factorial point {i + 1}/32 {pt} ({time.time() - t0:.0f} s)")
    X = np.array(design, float)
    eff_rows = []
    terms = [(j,) for j in range(len(names))] + list(itertools.combinations(range(len(names)), 2))
    for (pol, k), arr in Y.items():
        arr = np.stack(arr)                       # (32, R)
        grand = arr.mean(0)
        for tm in terms:
            sgn = np.prod(X[:, list(tm)], axis=1)
            eff = (sgn[:, None] * arr).sum(0) / (len(design) / 2)   # high-minus-low average, per rollout
            ci = C.ci_mean(eff)
            eff_rows.append({"policy": pol, "metric": k, "term": " x ".join(names[j] for j in tm), "order": len(tm),
                             "effect": round(ci["mean"], 4), "ci95_lo": round(ci["lo"], 4), "ci95_hi": round(ci["hi"], 4),
                             "significant_95": bool(ci["lo"] > 0 or ci["hi"] < 0), "grand_mean": round(float(grand.mean()), 4)})
    eff_rows.sort(key=lambda r: (r["policy"], r["metric"], -abs(r["effect"])))
    with (C.TABLES / "t_twin2_sens_factorial_effects.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eff_rows[0])); w.writeheader(); w.writerows(eff_rows)
    # compact .tex: main effects for EpiR1 / EpiPD on three responses
    L = [r"% generated by evidence_20261028/scripts/s32_twin2_sensitivity.py",
         r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"Policy & Factor (low $\rightarrow$ high) & $\Delta$UNW (pp) & $\Delta$NUIS (pp) & $\Delta$OOFA (pp) & $\Delta$AoII (pp) \\", r"\midrule"]
    lab = {"tau_s": r"$\tau_s$ 0.6$\rightarrow$2.0 s", "margin": r"$\Delta\psi_\mathrm{margin}$ 0$\rightarrow$8$^\circ$",
           "p": r"$p$ 0.05$\rightarrow$0.30", "TB": r"$T_B$ 0.25$\rightarrow$3.09 s", "feed": r"assoc. nearest$\rightarrow$r95-gated"}
    for pol in ("EpiR1", "EpiPD"):
        first = True
        for nm in names:
            cells = []
            for k in ("UNW_all", "NUIS_F", "OOFA", "AOII"):
                r = [x for x in eff_rows if x["policy"] == pol and x["metric"] == k and x["term"] == nm][0]
                cells.append(f"{r['effect']:+.2f} [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]")
            L.append(f"{C.POL_LABEL[pol] if first else ''} & {lab[nm]} & " + " & ".join(cells) + r" \\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (C.TABLES / "t_twin2_sens_factorial_effects.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    fig_ofat(ofat_store, levels)
    meta = {"script": "s32_twin2_sensitivity.py", "base": BASE, "levels": {k: [str(x) for x in v] for k, v in levels.items()},
            "factorial": {k: [str(x) for x in v] for k, v in F.items()}, "P_D_global": PDG, "P_D_params": PDP,
            "versions": C.env_versions(), "runtime_s": round(time.time() - t0, 1)}
    (C.TABLES / "t_twin2_meta_sensitivity.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", round(time.time() - t0, 1), "s")
    logf.close()


def fig_ofat(store, levels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5})
    facs = [("tau_s", r"$\tau_s$ (s)"), ("margin", r"ground margin $\Delta\psi$ (deg)"), ("k_int", r"$k_\mathrm{int}$ (R=2)"),
            ("p", r"$p_\mathrm{loss}$ ($T_B$=1.03 s)"), ("TB", r"$T_B$ (s), $p$=0.15"), ("feed", "association")]
    rows = [("UNW_all", "stale in-FoV, no warning\n(% of in-FoV)"), ("NUIS_F", "warnings a perfect link\nwould also raise (% of in-FoV)"),
            ("OOFA", "alarms on out-of-FoV\nsupports (% of out-of-FoV)")]
    pols = [("EpiR1", "#2a78d6", "o"), ("EpiPD", "#6250d6", "h"), ("Bernoulli", "#1baf7a", "P")]
    fig, axs = plt.subplots(len(rows), len(facs), figsize=(7.4, 5.0), sharey="row")
    for j, (fac, xl) in enumerate(facs):
        lv = levels[fac]
        xs = np.arange(len(lv))
        for i, (k, yl) in enumerate(rows):
            ax = axs[i, j]
            for pol, col, mk in pols:
                pp = "EpiR2" if (fac == "k_int" and pol == "EpiR1") else pol
                ms = [C.ci_mean(store[(fac, v)][pp][k]) for v in lv]
                ax.errorbar(xs, [c["mean"] for c in ms], yerr=[c["hw"] for c in ms], color=col, marker=mk, ms=3.5, lw=1.0,
                            elinewidth=0.6, capsize=1.5, label=(C.POL_LABEL[pp] if j == 2 or pol != "EpiR1" else C.POL_LABEL[pol]))
            ax.set_xticks(xs)
            ax.set_xticklabels([("%.3g" % v) if not isinstance(v, str) else ("nearest" if v == "dense" else "r95-gated") for v in lv],
                               fontsize=6)
            if i == len(rows) - 1:
                ax.set_xlabel(xl, fontsize=6.5)
            if j == 0:
                ax.set_ylabel(yl, fontsize=6.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=mk, ms=3.5, lw=1.0, label=(C.POL_LABEL[p] + (" (R=2 in the k_int column)" if p == "EpiR1" else "")))
         for p, c, mk in pols]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(C.FIGS / f"fig_twin2_sensitivity.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


if __name__ == "__main__":
    main()
