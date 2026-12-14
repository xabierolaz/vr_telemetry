# -*- coding: utf-8 -*-
"""S48 (agent G) - F-03 / F-11 contrasts recomputed on the NEW errors, per corridor and aggregated.
Run with the stats venv:  local_data/evidence_20261028/venv_stats/Scripts/python.exe s48_stats_blocks_geo.py

Contrasts (paired, same boxes):
  A3 vs A4      : same box, same identity (reprojection, tau = 3 deg), A3 = centre z=0 ray, A4 = base contact.
  YOLOE vs LOFO : frames where BOTH detectors give a horizon-gated box associated to the SAME support;
                  the SAME geometric rule (A4 base contact, 'full') is applied to both (F-11). Also on the
                  authors' 135 co-detected frames (C0, ROW-gated, as in the paper), re-scored with that rule.
Settings: C2_heldout (primary) and C0_authors (authors' mount/dt), dense5hz and authors619 frame sets.
Units: frame (Wilcoxon), 5 s block medians (Wilcoxon), flight x support pass medians (Wilcoxon),
mixed models err ~ cond + (1|flight) + (1|block) and err ~ cond + (1+cond|block) (statsmodels, REML),
TOST +-2.5 m via the 90% CI of the mixed-model effect and via block-level Wilcoxon TOST.
Output: tables/t_geo_f03_contrasts.csv/.tex, tables/t_geo_f03_manifest.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, HEAVY, sha256  # noqa: E402

import statsmodels  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

warnings.filterwarnings("ignore")
G = HEAVY / "G"
T = EVID / "tables"
DELTA = 2.5


def wil(d):
    d = np.asarray(d, float); d = d[np.abs(d) > 1e-9]
    if len(d) < 3:
        return dict(n=len(d), W=np.nan, p=np.nan)
    r = stats.wilcoxon(d, zero_method="wilcox", correction=True)
    return dict(n=len(d), W=float(r.statistic), p=float(r.pvalue))


def tost_w(d):
    d = np.asarray(d, float)
    if len(d) < 3:
        return np.nan
    _, pu = stats.wilcoxon(d - DELTA, alternative="less", zero_method="wilcox", correction=True)
    _, pl = stats.wilcoxon(d + DELTA, alternative="greater", zero_method="wilcox", correction=True)
    return float(max(pu, pl))


def mixed(long, slope=False):
    try:
        if slope:
            fit = smf.mixedlm("err ~ C(cond)", long, groups=long["block"], re_formula="~C(cond)").fit(reml=True, method="lbfgs")
        else:
            fit = smf.mixedlm("err ~ C(cond)", long, groups=long["flight"], re_formula="1",
                              vc_formula={"block": "0 + C(block)"}).fit(reml=True, method="lbfgs")
        k = [c for c in fit.params.index if c.startswith("C(cond)")][0]
        e, se = float(fit.params[k]), float(fit.bse[k])
        return dict(est=e, se=se, p=float(fit.pvalues[k]), ci90=(e - 1.645 * se, e + 1.645 * se),
                    equiv=bool(e - 1.645 * se > -DELTA and e + 1.645 * se < DELTA), conv=bool(fit.converged))
    except Exception as ex:  # noqa: BLE001
        return dict(est=np.nan, se=np.nan, p=np.nan, ci90=(np.nan, np.nan), equiv=False, conv=False, err=str(ex)[:80])


def contrast(df, a_col, b_col, label_a, label_b):
    """df: one row per paired unit with columns flight, t, pass, a, b."""
    out = {}
    d = df[b_col] - df[a_col]
    out["n_frames"] = len(df)
    out["median_a"] = float(df[a_col].median()); out["median_b"] = float(df[b_col].median())
    out["b_worse_frac_frames"] = float((d > 0).mean()) if len(df) else np.nan
    out["frame"] = wil(d)
    df = df.assign(block=df.flight + ":" + (df.t // 5).astype(int).astype(str))
    blk = df.groupby("block").agg(a=(a_col, "median"), b=(b_col, "median"))
    out["block"] = wil(blk.b - blk.a); out["n_blocks"] = len(blk); out["b_worse_blocks"] = int((blk.b > blk.a).sum())
    out["tost_block_wilcoxon"] = tost_w(blk.b - blk.a)
    ps = df.groupby("pass").agg(a=(a_col, "median"), b=(b_col, "median"))
    out["pass"] = wil(ps.b - ps.a); out["n_passes"] = len(ps); out["b_worse_passes"] = int((ps.b > ps.a).sum())
    long = pd.concat([pd.DataFrame({"err": df[a_col], "cond": "0_" + label_a, "flight": df.flight, "block": df.block}),
                      pd.DataFrame({"err": df[b_col], "cond": "1_" + label_b, "flight": df.flight, "block": df.block})], ignore_index=True)
    out["mixed"] = mixed(long) if df.flight.nunique() > 1 else dict(est=np.nan, p=np.nan, ci90=(np.nan, np.nan), equiv=False, conv=False, note="1 flight: (1|flight) not estimable")
    out["mixed_slope"] = mixed(long, slope=True) if len(blk) >= 3 else dict(est=np.nan, p=np.nan, ci90=(np.nan, np.nan), equiv=False, conv=False)
    return out


def fmt(o, a, b):
    m, ms = o["mixed"], o["mixed_slope"]
    return {"n_frames": o["n_frames"], f"median_{a}": round(o["median_a"], 2), f"median_{b}": round(o["median_b"], 2),
            f"{b}_worse_frames_%": round(100 * o["b_worse_frac_frames"], 1),
            "frame_wilcoxon": f"n={o['frame']['n']}, W={o['frame']['W']:.1f}, p={o['frame']['p']:.3g}",
            "block5s_wilcoxon": f"n={o['block']['n']}, W={o['block']['W']:.1f}, p={o['block']['p']:.3g}; {b} worse in {o['b_worse_blocks']}/{o['n_blocks']}",
            "pass_wilcoxon": f"n={o['pass']['n']}, W={o['pass']['W']:.1f}, p={o['pass']['p']:.3g}; {b} worse in {o['b_worse_passes']}/{o['n_passes']}",
            "mixed_(1|flight)+(1|block)": f"{b}-{a}={m['est']:.2f} m (SE {m.get('se', np.nan):.2f}), p={m['p']:.3g}, 90%CI [{m['ci90'][0]:.2f}, {m['ci90'][1]:.2f}], conv={m['conv']}" + (f" {m.get('note', '')}" if m.get("note") else ""),
            "mixed_(1+cond|block)": f"{b}-{a}={ms['est']:.2f} m (SE {ms.get('se', np.nan):.2f}), p={ms['p']:.3g}, 90%CI [{ms['ci90'][0]:.2f}, {ms['ci90'][1]:.2f}], equiv(+-2.5)={ms['equiv']}, conv={ms['conv']}",
            "tost_block_wilcoxon_p": round(o["tost_block_wilcoxon"], 4) if np.isfinite(o["tost_block_wilcoxon"]) else ""}


def main():
    d = pd.read_csv(G / "geo_obs.csv", low_memory=False)
    d["err_id"] = pd.to_numeric(d.err_id, errors="coerce")
    rows = []
    for fs in ("dense5hz", "authors619"):
        for cfg in ("C2_heldout", "C0_authors"):
            # ---- A3 vs A4 (same box, same identity) -----------------------------------------------
            base = d[(d.frameset == fs) & (d.config == cfg) & d.hr_gate & d.id_C2.notna()]
            a3 = base[base.geom == "A3"].set_index(["flight_id", "frame", "detector"])
            a4 = base[base.geom == "A4_full"]
            a4 = a4[a4.is_primary_frame].set_index(["flight_id", "frame", "detector"])
            j = a4[["err_id", "t_rel_s", "id_C2", "corridor"]].join(a3[["err_id"]], rsuffix="_a3", how="inner").reset_index()
            pairs = pd.DataFrame({"flight": j.flight_id, "t": j.t_rel_s, "pass": j.flight_id + ":" + j.id_C2, "corridor": j.corridor,
                                  "A3": j.err_id_a3, "A4": j.err_id})
            for corr in ("A", "B", "ALL"):
                p = pairs if corr == "ALL" else pairs[pairs.corridor == corr]
                if len(p) >= 3:
                    rows.append({"contrast": "A3 vs A4 (A4 base contact, both detectors)", "frameset": fs, "config": cfg, "corridor": corr,
                                 **fmt(contrast(p, "A3", "A4", "A3", "A4"), "A3", "A4")})
            # ---- detectors, same rule, same identity ------------------------------------------------
            x = d[(d.frameset == fs) & (d.config == cfg) & (d.geom == "A4_full") & d.hr_gate & d.id_C2.notna()]
            e = x[x.detector.str.startswith("YOLOE")].set_index(["flight_id", "frame"])
            l = x[x.detector.str.startswith("YOLOv11n")].set_index(["flight_id", "frame"])
            jj = e[["err_id", "t_rel_s", "id_C2", "corridor"]].join(l[["err_id", "id_C2"]], rsuffix="_l", how="inner").reset_index()
            jj = jj[jj.id_C2 == jj.id_C2_l]
            dp = pd.DataFrame({"flight": jj.flight_id, "t": jj.t_rel_s, "pass": jj.flight_id + ":" + jj.id_C2, "corridor": jj.corridor,
                               "YOLOE": jj.err_id, "LOFO": jj.err_id_l})
            for corr in ("A", "B", "ALL"):
                p = dp if corr == "ALL" else dp[dp.corridor == corr]
                if len(p) >= 3:
                    rows.append({"contrast": "LOFO vs YOLOE (same base-contact rule, same identity)", "frameset": fs, "config": cfg, "corridor": corr,
                                 **fmt(contrast(p, "YOLOE", "LOFO", "YOLOE", "LOFO"), "YOLOE", "LOFO")})
    # ---- authors' 135 co-detected frames (C0, ROW, authors' rule), re-scored with the same rule ------
    a = d[(d.frameset == "authors619") & (d.config == "C0_authors") & d.hr_gate]
    co = a[(a.geom == "A4_authors") & a.row_gate_authors].groupby(["flight_id", "frame"]).detector.nunique()
    co = co[co == 2].index
    for geom, lab in (("A4_authors", "authors' rules (YOLOE full / LOFO h/H) - as published"), ("A4_full", "same base-contact rule for both")):
        x = a[(a.geom == geom)].set_index(["flight_id", "frame"])
        x = x[x.index.isin(co)]
        for assoc, ecol, icol in (("nearest GT", "err_nearest", "nearest_id"), ("reprojection tau=3", "err_id", "id_C2")):
            e = x[x.detector.str.startswith("YOLOE")]; l = x[x.detector.str.startswith("YOLOv11n")]
            jj = e[[ecol, "t_rel_s", icol, "corridor"]].join(l[[ecol, icol]], rsuffix="_l", how="inner").reset_index()
            jj = jj[jj[icol].notna() & (jj[icol] == jj[icol + "_l"])]
            dp = pd.DataFrame({"flight": jj.flight_id, "t": jj.t_rel_s, "pass": jj.flight_id + ":" + jj[icol].astype(str), "corridor": jj.corridor,
                               "YOLOE": pd.to_numeric(jj[ecol]), "LOFO": pd.to_numeric(jj[ecol + "_l"])})
            for corr in ("A", "B", "ALL"):
                p = dp if corr == "ALL" else dp[dp.corridor == corr]
                if len(p) >= 3:
                    rows.append({"contrast": f"LOFO vs YOLOE on the authors' {len(co)} co-detected frames, {lab}, {assoc}", "frameset": "authors619",
                                 "config": "C0_authors", "corridor": corr, **fmt(contrast(p, "YOLOE", "LOFO", "YOLOE", "LOFO"), "YOLOE", "LOFO")})
    out = pd.DataFrame(rows)
    out.to_csv(T / "t_geo_f03_contrasts.csv", index=False)
    keep = out[(out.config == "C2_heldout") | out.contrast.str.contains("co-detected")]
    tex = [r"% generated by evidence_20261028/scripts/s48_stats_blocks_geo.py", r"\begin{tabular}{@{}p{0.2\linewidth}llp{0.2\linewidth}p{0.2\linewidth}p{0.22\linewidth}@{}}", r"\toprule",
           r"Contrast & Set & Corr. & 5\,s blocks (Wilcoxon) & passes (Wilcoxon) & mixed model $(1+c|\mathrm{block})$ \\", r"\midrule"]
    for _, r in keep.iterrows():
        esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("+-", r"$\pm$")  # noqa: E731
        tex.append(f"{esc(r.contrast)} & {esc(r.frameset)} & {r.corridor} & {esc(r['block5s_wilcoxon'])} & {esc(r['pass_wilcoxon'])} & {esc(r['mixed_(1+cond|block)'])} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (T / "t_geo_f03_contrasts.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (T / "t_geo_f03_manifest.json").write_text(json.dumps({"input": str(G / "geo_obs.csv"), "sha256": sha256(G / "geo_obs.csv"),
        "scipy": __import__("scipy").__version__, "statsmodels": statsmodels.__version__, "pandas": pd.__version__, "numpy": np.__version__,
        "n_authors_codetected_frames": int(len(co))}, indent=2), encoding="utf-8")
    pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 140)
    print(out.drop(columns=["frame_wilcoxon"]).to_string())


if __name__ == "__main__":
    main()
