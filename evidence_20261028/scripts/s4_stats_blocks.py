# -*- coding: utf-8 -*-
"""S4 - F-03: block-level tests, TOST and mixed models recomputed from the package CSV.

Input : reproducibility/multiflight_geolocation_errors.csv (authors' per-observation errors)
Output: tables/t_f03_stats_old_vs_new.csv + .tex, tables/f03_manifest.json

Units of analysis (all from the CSV, no other input):
  * frame    : one primary observation per (flight, frame) - the authors' frame-level test.
  * block5s  : median per (flight, floor(t/5 s)) block - the authors' own block definition
               (tools/run_multiflight_evaluation.py:756-764).
  * pass     : median per (flight, pole_id) encounter (cluster used by the authors' bootstrap).
  * mixed    : linear mixed model err ~ condition with random intercepts for flight and for
               the 5 s block nested in flight (statsmodels MixedLM, REML), Wald test on the
               condition effect; TOST on the fixed effect with +/-2.5 m margins (90% CI rule).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, REPRO, sha256  # noqa: E402

import statsmodels  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

CSV = REPRO / "multiflight_geolocation_errors.csv"
DELTA = 2.5


def wil(x, y):
    d = np.asarray(x) - np.asarray(y)
    d = d[np.abs(d) > 1e-9]
    if len(d) < 2:
        return dict(n=len(d), W=np.nan, p=np.nan)
    r = stats.wilcoxon(d, zero_method="wilcox", correction=True, alternative="two-sided")
    return dict(n=len(d), W=float(r.statistic), p=float(r.pvalue))


def tost_wilcoxon(x, y, delta=DELTA):
    d = np.asarray(x) - np.asarray(y)
    _, pu = stats.wilcoxon(d - delta, alternative="less", zero_method="wilcox", correction=True)
    _, pl = stats.wilcoxon(d + delta, alternative="greater", zero_method="wilcox", correction=True)
    return float(max(pu, pl))


def tost_t(x, y, delta=DELTA):
    d = np.asarray(x) - np.asarray(y)
    n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    t1 = (m + delta) / se; t2 = (m - delta) / se
    p1 = 1 - stats.t.cdf(t1, n - 1); p2 = stats.t.cdf(t2, n - 1)
    return dict(t1=float(t1), t2=float(t2), p=float(max(p1, p2)), df=n - 1)


def mixed(long_df):
    """err ~ C(cond) + (1|flight) + (1|flight:block)."""
    md = smf.mixedlm("err ~ C(cond)", long_df, groups=long_df["flight"],
                     re_formula="1", vc_formula={"block": "0 + C(block)"})
    fit = md.fit(reml=True, method="lbfgs")
    name = [k for k in fit.params.index if k.startswith("C(cond)")][0]
    est = float(fit.params[name]); se = float(fit.bse[name]); p = float(fit.pvalues[name])
    lo90, hi90 = est - 1.645 * se, est + 1.645 * se
    return dict(est=est, se=se, p=p, ci90=[lo90, hi90], tost_equiv=bool(lo90 > -DELTA and hi90 < DELTA),
                converged=bool(fit.converged), n_obs=int(len(long_df)), n_flights=int(long_df["flight"].nunique()),
                n_blocks=int(long_df.groupby(["flight", "block"]).ngroups))


def mixed_slope(long_df):
    """err ~ C(cond) + (1 + C(cond) | block): random intercept AND random condition slope per 5 s block,
    so the condition effect is tested against between-block variability (no frame pseudoreplication)."""
    md = smf.mixedlm("err ~ C(cond)", long_df, groups=long_df["block"], re_formula="~C(cond)")
    fit = md.fit(reml=True, method="lbfgs")
    name = [k for k in fit.params.index if k.startswith("C(cond)")][0]
    est = float(fit.params[name]); se = float(fit.bse[name]); p = float(fit.pvalues[name])
    lo90, hi90 = est - 1.645 * se, est + 1.645 * se
    return dict(est=est, se=se, p=p, ci90=[lo90, hi90], tost_equiv=bool(lo90 > -DELTA and hi90 < DELTA),
                converged=bool(fit.converged), n_blocks=int(long_df["block"].nunique()))


def main():
    df = pd.read_csv(CSV)
    df["block"] = (df["t_rel_s"] // 5.0).astype(int)
    prim = df[df["is_primary_frame_obs"] == True].copy()  # noqa: E712
    rows = []

    # ---------- A3 vs A4 ----------
    a = prim.dropna(subset=["err_a3_13pole_z0_m"])
    fr = wil(a["err_a3_13pole_z0_m"], a["err_a4_proposed_m"])
    blk = a.groupby(["flight_id", "block"]).agg(a3=("err_a3_13pole_z0_m", "median"), a4=("err_a4_proposed_m", "median"))
    bw = wil(blk["a3"], blk["a4"])
    ps = a.groupby(["flight_id", "pole_id"]).agg(a3=("err_a3_13pole_z0_m", "median"), a4=("err_a4_proposed_m", "median"))
    pw = wil(ps["a3"], ps["a4"])
    long = pd.concat([
        pd.DataFrame({"err": a["err_a3_13pole_z0_m"], "cond": "A3", "flight": a["flight_id"], "block": a["flight_id"] + ":" + a["block"].astype(str)}),
        pd.DataFrame({"err": a["err_a4_proposed_m"], "cond": "A4", "flight": a["flight_id"], "block": a["flight_id"] + ":" + a["block"].astype(str)}),
    ], ignore_index=True)
    mm = mixed(long)
    ms = mixed_slope(long)
    rows += [
        ("A3 vs A4", "frame (Wilcoxon)", "n=257, W=10122.0, p=6.26e-8", f"n={fr['n']}, W={fr['W']:.1f}, p={fr['p']:.3g}"),
        ("A3 vs A4", "5 s block (Wilcoxon)", "n=36, W=152.0, p=0.0046", f"n={bw['n']}, W={bw['W']:.1f}, p={bw['p']:.3g}; A4 worse in {(blk['a4']>blk['a3']).sum()}/{len(blk)} blocks"),
        ("A3 vs A4", "flight x support pass (Wilcoxon)", "not reported", f"n={pw['n']}, W={pw['W']:.1f}, p={pw['p']:.3g}"),
        ("A3 vs A4", "mixed model (1|flight)+(1|block)", "not reported",
         f"A4-A3 = {mm['est']:.2f} m (SE {mm['se']:.2f}), p={mm['p']:.3g}; {mm['n_blocks']} blocks, {mm['n_flights']} flights"),
        ("A3 vs A4", "mixed model (1+cond|block)", "not reported",
         f"A4-A3 = {ms['est']:.2f} m (SE {ms['se']:.2f}), p={ms['p']:.3g}; {ms['n_blocks']} blocks; converged={ms['converged']}"),
        ("A3 vs A4", "medians frame-level (context)", "A3 16.71 / A4 15.27 (pooled)",
         f"unique frames: A3 median {a['err_a3_13pole_z0_m'].median():.2f}, A4 median {a['err_a4_proposed_m'].median():.2f}; A3 mean {a['err_a3_13pole_z0_m'].mean():.2f}, A4 mean {a['err_a4_proposed_m'].mean():.2f}"),
    ]

    # ---------- detectors ----------
    piv = df.pivot_table(index=["flight_id", "frame_idx"], columns="detector", values="err_a4_proposed_m", aggfunc="first").dropna()
    piv = piv.reset_index()
    tmap = df.groupby(["flight_id", "frame_idx"])["t_rel_s"].first()
    piv["t"] = [tmap[(f, i)] for f, i in zip(piv["flight_id"], piv["frame_idx"])]
    piv["block"] = (piv["t"] // 5.0).astype(int)
    pmap = df[df["is_primary_frame_obs"] == True].set_index(["flight_id", "frame_idx"])["pole_id"]  # noqa: E712
    piv["pole"] = [pmap.get((f, i), "?") for f, i in zip(piv["flight_id"], piv["frame_idx"])]
    L, E = piv["YOLOv11n-LOFO"], piv["YOLOE-26s-seg"]
    dfr = wil(L, E); tw = tost_wilcoxon(L, E); tt = tost_t(L, E)
    db = piv.groupby(["flight_id", "block"]).agg(L=("YOLOv11n-LOFO", "median"), E=("YOLOE-26s-seg", "median"))
    dbw = wil(db["L"], db["E"]); dbt = tost_wilcoxon(db["L"], db["E"]); dbtt = tost_t(db["L"], db["E"])
    dp = piv.groupby(["flight_id", "pole"]).agg(L=("YOLOv11n-LOFO", "median"), E=("YOLOE-26s-seg", "median"))
    dpw = wil(dp["L"], dp["E"])
    longd = pd.concat([
        pd.DataFrame({"err": L, "cond": "LOFO", "flight": piv["flight_id"], "block": piv["flight_id"] + ":" + piv["block"].astype(str)}),
        pd.DataFrame({"err": E, "cond": "YOLOE", "flight": piv["flight_id"], "block": piv["flight_id"] + ":" + piv["block"].astype(str)}),
    ], ignore_index=True)
    mmd = mixed(longd)
    msd = mixed_slope(longd)
    rows += [
        ("LOFO vs YOLOE", "frame (Wilcoxon)", "n=135, W=3785.0, p=0.0771", f"n={dfr['n']}, W={dfr['W']:.1f}, p={dfr['p']:.3g}"),
        ("LOFO vs YOLOE", "5 s block (Wilcoxon)", "n=21, W=67.0, p=0.0637", f"n={dbw['n']}, W={dbw['W']:.1f}, p={dbw['p']:.3g}"),
        ("LOFO vs YOLOE", "flight x support pass (Wilcoxon)", "not reported", f"n={dpw['n']}, W={dpw['W']:.1f}, p={dpw['p']:.3g}"),
        ("LOFO vs YOLOE", "TOST +/-2.5 m, frame, Wilcoxon", "p_TOST=1.85e-5", f"p_TOST={tw:.3g}"),
        ("LOFO vs YOLOE", "TOST +/-2.5 m, frame, paired t", "t1=6.95, t2=-4.27", f"t1={tt['t1']:.2f}, t2={tt['t2']:.2f}, p_TOST={tt['p']:.3g} (df={tt['df']})"),
        ("LOFO vs YOLOE", "TOST +/-2.5 m, 5 s block, Wilcoxon", "not reported", f"p_TOST={dbt:.3g} (n={len(db)})"),
        ("LOFO vs YOLOE", "TOST +/-2.5 m, 5 s block, paired t", "not reported", f"t1={dbtt['t1']:.2f}, t2={dbtt['t2']:.2f}, p_TOST={dbtt['p']:.3g} (df={dbtt['df']})"),
        ("LOFO vs YOLOE", "mixed model (1|flight)+(1|block), TOST by 90% CI",
         "not reported", f"YOLOE-LOFO = {mmd['est']:.2f} m (SE {mmd['se']:.2f}), p={mmd['p']:.3g}; 90% CI [{mmd['ci90'][0]:.2f}, {mmd['ci90'][1]:.2f}] -> equivalence {'YES' if mmd['tost_equiv'] else 'NO'}"),
        ("LOFO vs YOLOE", "mixed model (1+cond|block), TOST by 90% CI", "not reported",
         f"YOLOE-LOFO = {msd['est']:.2f} m (SE {msd['se']:.2f}), p={msd['p']:.3g}; 90% CI [{msd['ci90'][0]:.2f}, {msd['ci90'][1]:.2f}] -> equivalence {'YES' if msd['tost_equiv'] else 'NO'}; converged={msd['converged']}"),
    ]
    out = pd.DataFrame(rows, columns=["contrast", "unit_of_analysis", "manuscript_value", "recomputed_from_csv"])
    tdir = EVID / "tables"; tdir.mkdir(exist_ok=True)
    out.to_csv(tdir / "t_f03_stats_old_vs_new.csv", index=False)

    def esc(s):
        return (str(s).replace("_", r"\_").replace("%", r"\%").replace("+/-", r"$\pm$").replace("->", r"$\rightarrow$")
                .replace("(1|", r"(1$|$").replace("x support", r"$\times$ support"))
    tex = [r"% generated by evidence_20261028/scripts/s4_stats_blocks.py", r"\begin{tabular}{@{}p{0.13\linewidth}p{0.25\linewidth}p{0.2\linewidth}p{0.38\linewidth}@{}}",
           r"\toprule", r"Contrast & Unit of analysis & Manuscript & Recomputed from CSV \\", r"\midrule"]
    for r in rows:
        tex.append(" & ".join(esc(c) for c in r) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "t_f03_stats_old_vs_new.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    manifest = {"input": str(CSV), "sha256": sha256(CSV), "scipy": __import__("scipy").__version__,
                "statsmodels": statsmodels.__version__, "pandas": pd.__version__, "numpy": np.__version__,
                "a3a4_mixed": mm, "det_mixed": mmd, "a3a4_mixed_slope": ms, "det_mixed_slope": msd, "n_blocks_a3a4": int(len(blk)), "n_blocks_det": int(len(db))}
    (tdir / "f03_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(out.to_string())
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
