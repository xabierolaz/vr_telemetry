# -*- coding: utf-8 -*-
"""S156 (agent V5b) - Regression metamodel of the s155 Latin-hypercube experiment (Kleijnen 2015, ch. 2-3).

Fixed before fitting:
  * Responses (C2 stress link Ccal, means over 50 CRN replicates):
      matched task (12 neutral clips): Delta recall twin - H.265 and twin - H.264 at 500 kbps, blind tracks + 1 s memory
      (B/W1; also gate 3 deg + latest, R3/W0), recall of each arm;
      whole-flight twin: three-state rule UNW and NUIS (% of U_F), phantom share of the displayed proxy time within 215 m
      (rule), hold-last UNW, rule live confirmation, Bernoulli DEL / OOFA, break-even a* rule / hold-last, U_F.
  * Coded factors x in [-1, 1] (s155 docstring). Matched-task responses use the 9 factors that enter the task (dgs and
    gwarn act only on the display policies and are left out); twin responses use all 11.
  * Metamodels (ordinary least squares on the 192 LHS runs, coded units): M1 main effects; M2 main + pure quadratic;
    M3 main + all two-factor interactions (the form asked for); M4 full second order (M3 + pure quadratic). The
    REPORTED metamodel is M4, because the first pass showed strong curvature; M3 is kept in the effects CSV.
    Standardised effect = coefficient in coded units: a linear coefficient is half the change of y across the range of
    the factor at the centre of the others; a quadratic coefficient is the curvature (centre vs. ends). 95 % intervals:
    t(df_resid) with heteroscedasticity-consistent HC3 standard errors. A term is 'relevant' if its interval excludes 0.
  * Adequacy of every form: R^2, adjusted R^2, leave-one-out cross-validated R^2 (PRESS) and the 32 independent
    validation runs (prediction RMSE and R^2); curvature: partial F test of the pure quadratic terms (M4 vs M3).
  * Propagated uncertainty (REVC-06): distribution of every response over the 128 + 32 runs, i.e. uniform inputs over the
    stated ranges (Monte Carlo propagation), percentiles 2.5 / 50 / 97.5; nominal point (run 0) for reference.
  * Variance shares: share of the M4 metamodel's explained variance attributable to each factor (its linear and
    quadratic terms and half of each interaction it is part of), computed on the design points.
Usage: PY s156_v5b_doe_metamodel.py
Outputs: tables/t_v5b_doe_runs.csv, t_v5b_doe_effects.csv, t_v5b_doe_fit.csv, t_v5b_doe_propagation.csv,
  t_v5b_doe_effects.tex (replacement of the one-factor-at-a-time sensitivity), t_v5b_doe_factors.tex (design table)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import s155_v5b_doe as D  # noqa: E402

TABLES = D.TABLES
TASK_Y = {"diff_twin_h265_500_BW1_Ccal": "Recall twin - H.265 (B/W1)", "diff_twin_h264_500_BW1_Ccal": "Recall twin - H.264 (B/W1)",
          "diff_twin_h265_500_R3W0_Ccal": "Recall twin - H.265 (R3/W0)", "diff_twin_h264_500_R3W0_Ccal": "Recall twin - H.264 (R3/W0)",
          "recall_twin_BW1_Ccal": "Recall twin (B/W1)", "recall_h265_500_BW1_Ccal": "Recall H.265 (B/W1)", "recall_h264_500_BW1_Ccal": "Recall H.264 (B/W1)",
          "pairs_BW1_Ccal": "Pairs in the reference frustum (12 clips)"}
TWIN_Y = {"rule_UNW_all": "Rule UNW (% U_F)", "rule_NUIS_F": "Rule NUIS (% U_F)", "phantom_share_215_pct": "Phantom share of displayed time (%)",
          "hold_UNW_all": "Hold-last UNW (% U_F)", "rule_live_F_post": "Live confirmation (%)", "bern_DEL": "Bernoulli DEL (% U)",
          "bern_OOFA": "Bernoulli OOFA (% U_O)", "bern_UNW_all": "Bernoulli UNW (% U_F)", "breakeven_rule_hold": "a* rule / hold-last",
          "U_F": "U_F (in-frustum support-ticks)", "n_phantom": "Phantom tracks", "rule_UNW_loss": "Rule UNW_loss (% U_F)"}
TASK_F = ["dtA", "dtB", "hB", "dz", "dref", "fov", "pitch", "rid", "rsc"]
TWIN_F = D.FACTORS
LABEL = {"dtA": r"$\Delta t_{\mathrm{sync}}$, corridor A", "dtB": r"$\Delta t_{\mathrm{sync}}$, corridor B", "hB": "Tower height (B)",
         "dz": "Terrain elevation offset", "dref": r"Reference frustum margin $\delta$", "dgs": r"Ground frustum margin $\delta_g$",
         "fov": "Vertical field of view", "pitch": "Mount pitch offset", "rid": "On-board identity radius", "rsc": "Scoring gate",
         "gwarn": r"$\gamma_{\mathrm{warn}}$"}


def load():
    Dg = D.load_design()
    rows = []
    for _, r in Dg.iterrows():
        run = int(r.run)
        rec = r.to_dict()
        for what in ("twin", "task"):
            f = D.DOE / f"{what}_{run:03d}.json"
            if f.exists():
                d = json.loads(f.read_text())
                rec.update({k: v for k, v in d.items() if isinstance(v, (int, float)) and k not in ("run", "seconds")})
        rows.append(rec)
    return pd.DataFrame(rows)


def mm(X, quad=False):
    k = X.shape[1]
    cols = [np.ones(len(X))] + [X[:, i] for i in range(k)]
    names = ["intercept"] + list(range(k))
    for i in range(k):
        for j in range(i + 1, k):
            cols.append(X[:, i] * X[:, j]); names.append((i, j))
    if quad:
        for i in range(k):
            cols.append(X[:, i] ** 2); names.append(("q", i))
    return np.stack(cols, 1), names


def ols(Xm, y):
    beta, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    res = y - Xm @ beta
    n, p = Xm.shape
    XtXi = np.linalg.pinv(Xm.T @ Xm)
    H = np.einsum("ij,jk,ik->i", Xm, XtXi, Xm)
    hc3 = XtXi @ (Xm.T * (res / (1 - H)) ** 2) @ Xm @ XtXi
    sse = float(res @ res)
    return beta, res, H, np.sqrt(np.diag(hc3)), sse, n - p


def design_matrix(X, form):
    n, k = X.shape
    cols = [np.ones(n)]; names = ["intercept"]
    for i in range(k):
        cols.append(X[:, i]); names.append((i,))
    if form in ("M3", "M4"):
        for i in range(k):
            for j in range(i + 1, k):
                cols.append(X[:, i] * X[:, j]); names.append((i, j))
    if form in ("M2", "M4"):
        for i in range(k):
            cols.append(X[:, i] ** 2); names.append((i, i))
    return np.stack(cols, 1), names


def term_name(nm, facs):
    if nm == "intercept":
        return "intercept"
    if len(nm) == 1:
        return facs[nm[0]]
    if nm[0] == nm[1]:
        return facs[nm[0]] + "^2"
    return f"{facs[nm[0]]}:{facs[nm[1]]}"


def fit_response(df, ycol, facs, report=("M4", "M3")):
    lhs = df[df.kind == "lhs"]; val = df[df.kind == "validation"]
    X = lhs[[f"x_{f}" for f in facs]].to_numpy(float); y = lhs[ycol].to_numpy(float)
    Xv = val[[f"x_{f}" for f in facs]].to_numpy(float); yv = val[ycol].to_numpy(float)
    sst = float(((y - y.mean()) ** 2).sum())
    eff, fits, sse_of = [], [], {}
    for form in ("M1", "M2", "M3", "M4"):
        Xm, names = design_matrix(X, form)
        beta, res, H, se, sse, dfr = ols(Xm, y)
        sse_of[form] = (sse, dfr, Xm.shape[1])
        press = float(((res / (1 - H)) ** 2).sum())
        Xvm, _ = design_matrix(Xv, form); pv = Xvm @ beta
        ok = np.isfinite(yv)
        rmse_v = float(np.sqrt(((yv[ok] - pv[ok]) ** 2).mean())) if ok.any() else np.nan
        r2_v = float(1 - ((yv[ok] - pv[ok]) ** 2).sum() / max(((yv[ok] - yv[ok].mean()) ** 2).sum(), 1e-12)) if ok.any() else np.nan
        rec = {"response": ycol, "form": form, "n": len(y), "params": Xm.shape[1], "df_resid": dfr, "R2": 1 - sse / sst,
               "R2_adj": 1 - (sse / dfr) / (sst / (len(y) - 1)), "R2_loo": 1 - press / sst, "resid_sd": float(np.sqrt(sse / dfr)),
               "y_sd": float(np.std(y, ddof=1)), "val_rmse": rmse_v, "val_R2": r2_v}
        if form in report:
            tq = stats.t.ppf(0.975, dfr)
            for b, s_, nm in zip(beta, se, names):
                eff.append({"response": ycol, "form": form, "term": term_name(nm, facs), "effect": float(b), "se_hc3": float(s_),
                            "lo": float(b - tq * s_), "hi": float(b + tq * s_), "relevant": bool((b - tq * s_) > 0 or (b + tq * s_) < 0)})
        if form == "M4":
            contrib = {f: np.zeros(len(y)) for f in facs}
            for b, nm in zip(beta, names):
                if nm == "intercept":
                    continue
                if len(nm) == 1:
                    contrib[facs[nm[0]]] += b * X[:, nm[0]]
                elif nm[0] == nm[1]:
                    contrib[facs[nm[0]]] += b * (X[:, nm[0]] ** 2 - np.mean(X[:, nm[0]] ** 2))
                else:
                    contrib[facs[nm[0]]] += 0.5 * b * X[:, nm[0]] * X[:, nm[1]]; contrib[facs[nm[1]]] += 0.5 * b * X[:, nm[0]] * X[:, nm[1]]
            tot = sum(contrib.values())
            for f in facs:
                rec[f"varshare_{f}"] = float(np.cov(contrib[f], tot)[0, 1] / max(np.var(tot, ddof=1), 1e-12))
        fits.append(rec)
    s3, d3, p3 = sse_of["M3"]; s4, d4, p4 = sse_of["M4"]
    F = ((s3 - s4) / (p4 - p3)) / (s4 / d4) if d4 > 0 and s4 > 0 else np.nan
    for r in fits:
        r["quad_F_M4_vs_M3"] = F; r["quad_p"] = float(1 - stats.f.cdf(F, p4 - p3, d4)) if np.isfinite(F) else np.nan
    return eff, fits


def main():
    df = load()
    df.to_csv(TABLES / "t_v5b_doe_runs.csv", index=False, float_format="%.6g")
    E, Fi, Pr = [], [], []
    for ys, facs in ((TASK_Y, TASK_F), (TWIN_Y, TWIN_F)):
        for y in ys:
            if y not in df or df[df.kind == "lhs"][y].isna().any():
                print("missing", y); continue
            e, f = fit_response(df, y, facs)
            E += e; Fi += f
            v = df[df.kind != "nominal"][y].astype(float)
            Pr.append({"response": y, "label": ys[y], "nominal": float(df[df.kind == "nominal"][y].iloc[0]), "n_runs": int(v.notna().sum()),
                       "p2.5": v.quantile(0.025), "p25": v.quantile(0.25), "median": v.median(), "p75": v.quantile(0.75), "p97.5": v.quantile(0.975),
                       "min": v.min(), "max": v.max(), "share_runs_positive": float((v > 0).mean())})
    E = pd.DataFrame(E); Fi = pd.DataFrame(Fi); Pr = pd.DataFrame(Pr)
    E.to_csv(TABLES / "t_v5b_doe_effects.csv", index=False, float_format="%.5f")
    Fi.to_csv(TABLES / "t_v5b_doe_fit.csv", index=False, float_format="%.4f")
    Pr.to_csv(TABLES / "t_v5b_doe_propagation.csv", index=False, float_format="%.4f")
    # ---- LaTeX: main effects and relevant interactions for the four key responses
    keys = [("diff_twin_h265_500_BW1_Ccal", r"$\Delta$ recall, twin $-$ H.265"), ("diff_twin_h264_500_BW1_Ccal", r"$\Delta$ recall, twin $-$ H.264"),
            ("rule_UNW_all", "Rule UNW"), ("rule_NUIS_F", "Rule NUIS"), ("phantom_share_215_pct", "Phantom share")]
    keys = [k for k in keys if k[0] in set(E.response)]

    E4 = E[E.form == "M4"]

    def cell(resp, term):
        r = E4[(E4.response == resp) & (E4.term == term)]
        if not len(r):
            return "--"
        r = r.iloc[0]
        s = f"{r.effect:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
        return r"\textbf{" + s + "}" if r.relevant else s
    L = ["% generated by evidence_20261028/scripts/s156_v5b_doe_metamodel.py (agent V5b): standardized effects (coded units, half the change over the range),",
         "% 95 % HC3 intervals; bold = interval excludes zero; -- = factor does not enter the response",
         r"\begin{tabular}{@{}l" + "r" * len(keys) + "@{}}", r"\toprule", "Term & " + " & ".join(k[1] for k in keys) + r" \\", r"\midrule"]
    L.append("Mean (centre) & " + " & ".join(cell(k[0], "intercept") for k in keys) + r" \\")
    for f in TWIN_F:
        L.append(LABEL[f] + " & " + " & ".join(cell(k[0], f) for k in keys) + r" \\")
        L.append(r"\quad curvature & " + " & ".join(cell(k[0], f + "^2") for k in keys) + r" \\")
    inter = sorted({t for t in E4[(E4.relevant) & E4.term.str.contains(":") & E4.response.isin([k[0] for k in keys])].term})
    if inter:
        L.append(r"\midrule")
        for t in inter:
            a, b = t.split(":")
            L.append(f"{LABEL[a]} $\\times$ {LABEL[b]}".replace("$ $\\times$ $", r" \times ") + " & " + " & ".join(cell(k[0], t) for k in keys) + r" \\")
    L.append(r"\midrule")
    for lab, col in (("$R^2$ / LOO $R^2$ / validation $R^2$", None), ("Validation RMSE (32 runs)", "val_rmse")):
        vals = []
        for k in keys:
            f = Fi[(Fi.response == k[0]) & (Fi.form == "M4")].iloc[0]
            vals.append(f"{f.R2:.2f} / {f.R2_loo:.2f} / {f.val_R2:.2f}" if col is None else f"{f.val_rmse:.2f}")
        L.append(lab + " & " + " & ".join(vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "t_v5b_doe_effects.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    # ---- LaTeX: design factors
    Lf = ["% generated by evidence_20261028/scripts/s156_v5b_doe_metamodel.py (agent V5b): factors of the Latin-hypercube experiment",
          r"\begin{tabular}{@{}llll@{}}", r"\toprule", r"Factor & Range & Nominal & Enters \\", r"\midrule"]
    rng_txt = {"dtA": "bootstrap 95\\,\\% CI of each flight", "dtB": "$[-1.07, 1.20]$~s (CI)", "hB": "$26$--$45$~m", "dz": "$\\pm 5$~m",
               "dref": "$0$--$4^\\circ$", "dgs": "$0$--$8^\\circ$", "fov": "$77^\\circ \\pm 5\\,\\%$", "pitch": "$\\pm 2^\\circ$", "rid": "$25$--$75$~m",
               "gwarn": "$0.5$--$0.95$", "rsc": "$25$--$75$~m"}
    nom = {"dtA": "per-flight estimate", "dtB": "$0.60$~s", "hB": "$26$~m", "dz": "$0$", "dref": "$4^\\circ$ (twin), $0^\\circ$ (task)", "dgs": "$4^\\circ$",
           "fov": "$77^\\circ$", "pitch": "horizon estimate", "rid": "$35$~m", "rsc": "$35$~m", "gwarn": "$0.5$"}
    ent = {f: "both" for f in TWIN_F}; ent.update(dgs="policies", gwarn="filters", rsc="both (definition of the measure)")
    for f in TWIN_F:
        Lf.append(f"{LABEL[f]} & {rng_txt[f]} & {nom[f]} & {ent[f]} \\\\")
    Lf += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "t_v5b_doe_factors.tex").write_text("\n".join(Lf) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(Fi[["response", "form", "params", "R2", "R2_loo", "val_R2", "val_rmse", "resid_sd", "y_sd", "quad_p"]].to_string())
    print(Pr.to_string())
    for y in [k[0] for k in keys]:
        e = E4[(E4.response == y) & (E4.term != "intercept")].copy()
        e["a"] = e.effect.abs()
        print("\n", y); print(e.sort_values("a", ascending=False).head(12)[["term", "effect", "lo", "hi", "relevant"]].to_string())


if __name__ == "__main__":
    main()
