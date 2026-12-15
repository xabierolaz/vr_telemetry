# -*- coding: utf-8 -*-
"""S162-R4 - Aggregates the 12-clip capacity-limited FIFO bottleneck simulation (720p + R4 360p/480p),
computes exact hierarchical bootstrap CIs (flight -> clip -> replicate, B=2000, s153.Engine),
verifies invariance against the original 6-stream CSVs, and generates:
  - t_cap_summary.csv & t_cap_diffs.csv
  - tables/paper_tab_capacity.tex
  - tables/supp_tab_capacity_full.tex
  - figures/paper/fig_capacity_prior.pdf & .png

Supports --from-csv for portable regeneration from aggregate CSVs without private .pkl files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CAPS = [float("inf"), 1000.0, 750.0, 500.0, 350.0, 200.0, 100.0]
ORIG_STREAMS = ["twin_json", "twin_bin", "h264_500", "h265_500", "h264_250", "h265_250"]
R4_STREAMS = ["h265_480p_150", "h265_360p_150", "h265_360p_100", "h265_360p_100_1sl_bin"]
ALL_STREAMS = ORIG_STREAMS + R4_STREAMS
VIDEO_STREAMS = [s for s in ALL_STREAMS if not s.startswith("twin")]


def make_engine(cids, L, S153, B=2000):
    clips_meta = {c["clip"]: c for c in L.clips("neutral")}
    flight_of = {cid: clips_meta[cid]["flight"] for cid in cids}
    eng = S153.Engine(cids, flight_of, B=B)
    rng = np.random.default_rng(153010)
    eng.WR[10] = rng.multinomial(10, np.full(10, 0.1), size=B).astype(float)
    return eng


def decide(lo95, hi95, lo90, hi90):
    dstar = max(abs(lo90), abs(hi90))
    if lo95 > 0.0 or hi95 < 0.0:
        return "difference detected", None
    if lo90 > -5.0 and hi90 < 5.0:
        return r"equivalent within $\pm 5$", dstar
    if lo90 > -10.0 and hi90 < 10.0:
        return r"equivalent within $\pm 10$", dstar
    return "no difference detected", dstar


def fmt_ci(lo, hi):
    return f"\\scriptsize [${lo:+.1f}$,~${hi:+.1f}$]"


def aggregate_pkls(orig_cap_dir: Path, r4_cap_dir: Path, scripts_dir: Path):
    sys.path.insert(0, str(scripts_dir))
    import s131_v4_lib as L
    import s153_v5a_tables as S153

    cids = S153.NEUTRAL
    eng = make_engine(cids, L, S153, B=2000)

    orig_dfs = [pd.read_pickle(orig_cap_dir / f"cap_{cid}_b500.pkl") for cid in cids]
    r4_dfs = [pd.read_pickle(r4_cap_dir / f"cap_{cid}_b500.pkl") for cid in cids]
    df = pd.concat(orig_dfs + r4_dfs, ignore_index=True)

    ll = df[(df.cond == "lossless") & (df.mc == 0)]
    cc = df[df.cond == "Ccell"]
    df = pd.concat([ll, cc], ignore_index=True)

    summary_rows = []
    diff_rows = []
    for cond in ["Ccell", "lossless"]:
        sub_c = df[df.cond == cond]
        for cap in CAPS:
            sub = sub_c[sub_c.cap_kbps == cap]
            cubes = {}
            for st in ALL_STREAMS:
                g = sub[sub.stream == st]
                cubes[st] = S153.Cube(g, ["pairs", "tp", "ov", "fa", "n", "inst_fa", "n_inst"], cids)
                rec = eng.point(cubes[st], S153.MET["recall"])
                f1 = eng.point(cubes[st], S153.MET["F1"])
                summary_rows.append(
                    dict(
                        cond=cond,
                        cap_kbps=cap,
                        stream=st,
                        recall=rec,
                        f1=f1,
                        q_drop_pct=float(g.q_drop_pct.mean()),
                        tot_loss_pct=float(g.tot_loss_pct.mean()),
                        mean_dly_ms=float(g.mean_dly_ms.mean()),
                        p95_dly_ms=float(g.p95_dly_ms.mean()),
                        frozen_pct=float(g.frozen_pct.mean()) if g.frozen_pct.notna().any() else np.nan,
                        stale_disp_pct=float(g.stale_new_pct.mean()) if g.stale_new_pct.notna().any() else np.nan,
                    )
                )
            ct = cubes["twin_json"]
            for st in VIDEO_STREAMS:
                cv = cubes[st]
                pt = eng.point(ct, S153.MET["recall"], cv)
                bh = eng.boot(ct, S153.MET["recall"], cv, "hier")
                lo95, hi95 = [float(x) for x in np.percentile(bh, [2.5, 97.5])]
                lo90, hi90 = [float(x) for x in np.percentile(bh, [5.0, 95.0])]
                dec, dstar = decide(lo95, hi95, lo90, hi90)
                diff_rows.append(
                    dict(
                        cond=cond,
                        cap_kbps=cap,
                        stream=st,
                        diff=pt,
                        lo95=lo95,
                        hi95=hi95,
                        lo90=lo90,
                        hi90=hi90,
                        delta_star=dstar if dstar is not None else np.nan,
                        decision=dec,
                    )
                )

            # Check twin_bin vs 1-slice binary-pose stream in Ccell for reporting
            if cond == "Ccell":
                ct_bin = cubes["twin_bin"]
                cv_bin = cubes["h265_360p_100_1sl_bin"]
                pt_b = eng.point(ct_bin, S153.MET["recall"], cv_bin)
                bh_b = eng.boot(ct_bin, S153.MET["recall"], cv_bin, "hier")
                lo95_b, hi95_b = [float(x) for x in np.percentile(bh_b, [2.5, 97.5])]
                print(
                    f"[twin_bin - 360p_100_1sl_bin @ C={cap}] "
                    f"diff={pt_b:+.2f} pp [{lo95_b:+.2f}, {hi95_b:+.2f}]"
                )

    return pd.DataFrame(summary_rows), pd.DataFrame(diff_rows)


def verify_invariance(sdf: pd.DataFrame, ddf: pd.DataFrame, orig_csv_dir: Path):
    ref_s = pd.read_csv(orig_csv_dir / "t_cap_summary.csv")
    ref_d = pd.read_csv(orig_csv_dir / "t_cap_diffs.csv")

    cur_s = sdf[sdf.stream.isin(ORIG_STREAMS)].copy()
    cur_d = ddf[ddf.stream.isin(["h264_500", "h265_500", "h264_250", "h265_250"])].copy()

    ms = ref_s.merge(cur_s, on=["cond", "cap_kbps", "stream"], suffixes=("_ref", "_cur"))
    assert len(ms) == len(ref_s), f"Summary row mismatch: {len(ms)} vs {len(ref_s)}"
    max_s_diff = 0.0
    for col in ["recall", "f1", "q_drop_pct", "tot_loss_pct", "mean_dly_ms", "p95_dly_ms", "frozen_pct", "stale_disp_pct"]:
        a = ms[f"{col}_ref"].to_numpy(float)
        b = ms[f"{col}_cur"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch in summary col {col}"
        d = float(np.max(np.abs(a[~both_nan] - b[~both_nan]))) if (~both_nan).any() else 0.0
        max_s_diff = max(max_s_diff, d)
        assert d < 1e-9, f"Invariance failed for summary col {col}: max |d| = {d}"

    md = ref_d.merge(cur_d, on=["cond", "cap_kbps", "stream"], suffixes=("_ref", "_cur"))
    assert len(md) == len(ref_d), f"Diffs row mismatch: {len(md)} vs {len(ref_d)}"
    max_d_diff = 0.0
    for col in ["diff", "lo95", "hi95", "lo90", "hi90", "delta_star"]:
        a = md[f"{col}_ref"].to_numpy(float)
        b = md[f"{col}_cur"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch in diffs col {col}"
        d = float(np.max(np.abs(a[~both_nan] - b[~both_nan]))) if (~both_nan).any() else 0.0
        max_d_diff = max(max_d_diff, d)
        assert d < 1e-9, f"Invariance failed for diffs col {col}: max |d| = {d}"
    assert (md["decision_ref"] == md["decision_cur"]).all(), "Decision mismatch on original streams"

    print(
        f"INVARIANCE PASS: original 6 streams ({len(ms)} summary rows, {len(md)} diff rows) "
        f"max |delta_summary| = {max_s_diff:.3e}, max |delta_diffs| = {max_d_diff:.3e}"
    )


def verify_4sl_invariance(sdf: pd.DataFrame, ddf: pd.DataFrame, prev_csv_dir: Path):
    streams_4sl = ["h265_480p_150", "h265_360p_150", "h265_360p_100"]
    ref_s = pd.read_csv(prev_csv_dir / "t_cap_summary.csv")
    ref_s = ref_s[ref_s.stream.isin(streams_4sl)].copy()
    cur_s = sdf[sdf.stream.isin(streams_4sl)].copy()
    ms = ref_s.merge(cur_s, on=["cond", "cap_kbps", "stream"], suffixes=("_ref", "_cur"))
    assert len(ms) == len(ref_s), f"4-slice summary row mismatch: {len(ms)} vs {len(ref_s)}"
    max_s = 0.0
    for col in ["recall", "f1", "q_drop_pct", "tot_loss_pct", "mean_dly_ms", "p95_dly_ms", "frozen_pct", "stale_disp_pct"]:
        d = float(np.max(np.abs(ms[f"{col}_ref"].to_numpy(float) - ms[f"{col}_cur"].to_numpy(float))))
        max_s = max(max_s, d)
        assert d < 1e-9, f"4-slice invariance failed for {col}: {d}"

    ref_d = pd.read_csv(prev_csv_dir / "t_cap_diffs.csv")
    ref_d = ref_d[ref_d.stream.isin(streams_4sl)].copy()
    cur_d = ddf[ddf.stream.isin(streams_4sl)].copy()
    md = ref_d.merge(cur_d, on=["cond", "cap_kbps", "stream"], suffixes=("_ref", "_cur"))
    assert len(md) == len(ref_d), f"4-slice diffs row mismatch: {len(md)} vs {len(ref_d)}"
    max_d = 0.0
    for col in ["diff", "lo95", "hi95", "lo90", "hi90", "delta_star"]:
        a = md[f"{col}_ref"].to_numpy(float)
        b = md[f"{col}_cur"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        d = float(np.max(np.abs(a[~both_nan] - b[~both_nan]))) if (~both_nan).any() else 0.0
        max_d = max(max_d, d)
        assert d < 1e-9, f"4-slice diffs invariance failed for {col}: {d}"
    assert (md["decision_ref"] == md["decision_cur"]).all()
    print(
        f"4-SLICE INVARIANCE PASS: 3 streams ({len(ms)} summary rows, {len(md)} diff rows) "
        f"max |delta_summary| = {max_s:.3e}, max |delta_diffs| = {max_d:.3e}"
    )


def verify_lossless_freeze_regression(sdf: pd.DataFrame):
    sub = sdf[(sdf.cond == "lossless") & (~np.isfinite(sdf.cap_kbps)) & (~sdf.stream.str.startswith("twin"))]
    assert len(sub) == len(VIDEO_STREAMS), f"Expected {len(VIDEO_STREAMS)} video streams at lossless C=inf, got {len(sub)}"
    bad = sub[sub.frozen_pct >= 2.0]
    assert len(bad) == 0, f"Lookahead-freeze regression detected at lossless C=inf:\n{bad[['stream', 'frozen_pct', 'recall']]}"
    max_frz = float(sub.frozen_pct.max())
    print(f"REGRESSION PASS: all {len(sub)} video streams at (lossless, C=inf) have frozen_pct < 2.0% (max = {max_frz:.3f}%)")


def render_outputs(sdf: pd.DataFrame, ddf: pd.DataFrame, out_tex_dir: Path, out_fig_dir: Path, scripts_dir: Path):
    sys.path.insert(0, str(scripts_dir))
    import s100_paper_style as S

    S.OUT = out_fig_dir
    out_tex_dir.mkdir(parents=True, exist_ok=True)
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    sc = sdf[sdf.cond == "Ccell"]
    dc = ddf[ddf.cond == "Ccell"]

    # Print full R4 summary to stdout
    print("\n=== CAPACITY BOTTLENECK SUMMARY (Ccell, B_max = 0.5 s, 12 clips) ===")
    for cap in CAPS:
        print(f"\n--- C = {cap} kbps ---")
        for _, r in sc[sc.cap_kbps == cap].iterrows():
            frz = f"{r.frozen_pct:5.1f}%" if pd.notna(r.frozen_pct) else "   -- "
            stl = f"{r.stale_disp_pct:5.1f}%" if pd.notna(r.stale_disp_pct) else "   -- "
            print(
                f"  {r.stream:22s} | rec={r.recall:5.2f}% | qdrop={r.q_drop_pct:5.2f}% | "
                f"dly={r.mean_dly_ms:5.1f}ms (p95 {r.p95_dly_ms:5.1f}) | frz={frz} | stale>1s={stl}"
            )
        for _, d in dc[dc.cap_kbps == cap].iterrows():
            ds = f"{d.delta_star:.1f}" if pd.notna(d.delta_star) else "--"
            print(
                f"    twin - {d.stream:22s} = {d['diff']:+5.1f} pp "
                f"95%=[{d.lo95:+5.1f}, {d.hi95:+5.1f}] delta*={ds} -> {d.decision}"
            )

    # --- 3D Prior amortization exact calculations (Table S14 rates)
    S_prior_Mbit = 18.4 * 8.0
    R_twin_json = 45.41
    R_twin_bin = 12.80
    R_h265_500 = 617.0
    R_h265_250 = 357.0
    t_be_500_json = S_prior_Mbit * 1000.0 / (R_h265_500 - R_twin_json) / 60.0

    # --- Write compact main-text LaTeX table: tables/paper_tab_capacity.tex
    def row_val(st, cap):
        return sc[(sc.cap_kbps == cap) & (sc.stream == st)].iloc[0]

    def diff_val(st, cap):
        return dc[(dc.cap_kbps == cap) & (dc.stream == st)].iloc[0]

    def fmt_diff_cell(d):
        b = r"\textbf{" + f"{d['diff']:+.1f}" + "}" if d.decision == "difference detected" else f"{d['diff']:+.1f}"
        return f"${b}$ {{{fmt_ci(d.lo95, d.hi95)}}}"

    lines = [
        "% generated by s162_r4_analysis.py from capacity-limited FIFO bottleneck simulation (12 clips, Ccell DUCC LTE, B_max=0.5 s)",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textit{Panel A: $720$p fixed-rate video vs.\ semantic twin (all seven capacities)}} \\",
        r"\midrule",
        r" & \multicolumn{4}{c}{Matched recall (\%)} & \multicolumn{2}{c}{Twin $-$ video (pp) [95\,\% hier.]} & Mean delay (ms) \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(l){8-8}",
        r"Capacity $C$ & Twin & H.264 & H.265 & H.265 & H.264 & H.265 & Twin / H.265 \\",
        r"(kbps) & (JSON) & $500$ & $500$ & $250$ & $500$~kbps & $500$~kbps & ($500$~kbps) \\",
        r"\midrule",
    ]
    for cap in CAPS:
        lbl = r"$\infty$ (exog.)" if not np.isfinite(cap) else f"${int(cap)}$"
        r_tw = row_val("twin_json", cap)
        r_64 = row_val("h264_500", cap)
        r_65 = row_val("h265_500", cap)
        r_25 = row_val("h265_250", cap)
        d_64 = diff_val("h264_500", cap)
        d_65 = diff_val("h265_500", cap)
        lines.append(
            f"{lbl} & ${r_tw.recall:.1f}$ & ${r_64.recall:.1f}$ & ${r_65.recall:.1f}$ & ${r_25.recall:.1f}$ & "
            f"{fmt_diff_cell(d_64)} & {fmt_diff_cell(d_65)} & "
            f"${r_tw.mean_dly_ms:.1f}$ / ${r_65.mean_dly_ms:.0f}$ \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{Panel B: Low-resolution $360$p/$480$p H.265 baselines (4-slice + JSON pose, and 1-slice + binary pose)}} \\",
        r"\midrule",
        r" & \multicolumn{4}{c}{Matched recall (\%)} & \multicolumn{2}{c}{Twin $-$ video (pp) [95\,\% hier.]} & Mean delay (ms) \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(l){8-8}",
        r"Capacity $C$ & $480$p & $360$p & $360$p & $360$p $100$ & $480$p & $360$p $100$ & $480$p $150$ / \\",
        r"(kbps) & $150$ & $150$ & $100$ & (1-sl, bin.) & $150$~kbps & (1-sl, bin.) & $360$p (1-sl) \\",
        r"\midrule",
    ]
    for cap in [float("inf"), 500.0, 350.0, 200.0, 100.0]:
        lbl = r"$\infty$ (exog.)" if not np.isfinite(cap) else f"${int(cap)}$"
        r_480 = row_val("h265_480p_150", cap)
        r_360_150 = row_val("h265_360p_150", cap)
        r_360_100 = row_val("h265_360p_100", cap)
        r_1sl = row_val("h265_360p_100_1sl_bin", cap)
        d_480 = diff_val("h265_480p_150", cap)
        d_1sl = diff_val("h265_360p_100_1sl_bin", cap)
        lines.append(
            f"{lbl} & ${r_480.recall:.1f}$ & ${r_360_150.recall:.1f}$ & ${r_360_100.recall:.1f}$ & ${r_1sl.recall:.1f}$ & "
            f"{fmt_diff_cell(d_480)} & {fmt_diff_cell(d_1sl)} & "
            f"${r_480.mean_dly_ms:.0f}$ / ${r_1sl.mean_dly_ms:.0f}$ \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_tex_dir / "paper_tab_capacity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Write full supplementary LaTeX table: tables/supp_tab_capacity_full.tex
    slines = [
        "% generated by s162_r4_analysis.py (12 clips, Ccell DUCC LTE, B_max=0.5 s)",
        r"\begin{tabular}{@{}llrrrrrrl@{}}",
        r"\toprule",
        r"Capacity & Stream & Recall & Queue drop & Total loss & Mean / p95 & Frozen / stale & Twin $-$ video (pp) & Decision \\",
        r"(kbps) & & (\%) & (\%) & (\%) & delay (ms) & $>1$~s (\%) & [95\,\% hier.] & \\",
        r"\midrule",
    ]
    nice_name = {
        "twin_json": "Twin (JSON)",
        "twin_bin": "Twin (binary)",
        "h264_500": r"H.264 $720$p, $500$~kbps",
        "h265_500": r"H.265 $720$p, $500$~kbps",
        "h264_250": r"H.264 $720$p, $250$~kbps",
        "h265_250": r"H.265 $720$p, $250$~kbps",
        "h265_480p_150": r"H.265 $480$p, $150$~kbps",
        "h265_360p_150": r"H.265 $360$p, $150$~kbps",
        "h265_360p_100": r"H.265 $360$p, $100$~kbps",
        "h265_360p_100_1sl_bin": r"H.265 $360$p, $100$~kbps (1-sl, bin.)",
    }
    for ci, cap in enumerate(CAPS):
        lbl = r"$\infty$" if not np.isfinite(cap) else f"${int(cap)}$"
        for si, st in enumerate(ALL_STREAMS):
            r = row_val(st, cap)
            frz_s = "--" if pd.isna(r.frozen_pct) else f"${r.frozen_pct:.1f}$ / ${r.stale_disp_pct:.1f}$"
            if st.startswith("twin"):
                diff_s, dec_s = "--", ""
            else:
                d = diff_val(st, cap)
                diff_s = f"${d['diff']:+.1f}$ {{{fmt_ci(d.lo95, d.hi95)}}}"
                dec_s = d.decision
            slines.append(
                f"{lbl if si == 0 else ''} & {nice_name[st]} & ${r.recall:.1f}$ & ${r.q_drop_pct:.1f}$ & "
                f"${r.tot_loss_pct:.1f}$ & ${r.mean_dly_ms:.1f}$ / ${r.p95_dly_ms:.1f}$ & {frz_s} & {diff_s} & {dec_s} \\\\"
            )
        if ci < len(CAPS) - 1:
            slines.append(r"\midrule")
    slines += [r"\bottomrule", r"\end{tabular}"]
    (out_tex_dir / "supp_tab_capacity_full.tex").write_text("\n".join(slines) + "\n", encoding="utf-8")

    # --- Generate publication-grade 3-panel vector figure: fig_capacity_prior.pdf/.png
    plt = S.setup()
    fig, axs = plt.subplots(1, 3, figsize=(S.FULL, 3.15), gridspec_kw={"width_ratios": [1.12, 1.12, 1.06]})

    cap_order = [100.0, 200.0, 350.0, 500.0, 750.0, 1000.0, float("inf")]
    xs = np.arange(len(cap_order))
    xlabels = ["100", "200", "350", "500", "750", "1000", r"$\infty$"]

    styles = {
        "twin_json": dict(color=S.INK, marker="D", ms=4.3, lw=1.6, ls="-", label="Twin (JSON, 45 kbps)"),
        "h265_500": dict(color=S.OI["blue"], marker="s", ms=4.1, lw=1.3, ls="-", label="720p H.265, 500 kbps"),
        "h264_500": dict(color=S.OI["sky"], marker="o", ms=4.1, lw=1.3, ls="-", label="720p H.264, 500 kbps"),
        "h265_250": dict(color=S.OI["vermillion"], marker="^", ms=4.1, lw=1.2, ls="--", label="720p H.265, 250 kbps"),
        "h265_480p_150": dict(color=S.OI["green"], marker="P", ms=4.3, lw=1.2, ls="-.", label="480p H.265, 150 kbps"),
        "h265_360p_100": dict(color=S.OI["purple"], marker="v", ms=4.1, lw=1.2, ls=":", label="360p H.265, 100 kbps"),
    }
    plot_streams = ["twin_json", "h265_500", "h264_500", "h265_250", "h265_480p_150", "h265_360p_100"]

    # Panel (a): Matched recall vs link capacity
    ax = axs[0]
    ax.axvspan(-0.35, 3.35, color="#f2f2f2", zorder=0)
    for st in plot_streams:
        ys = [sc[(sc.cap_kbps == c) & (sc.stream == st)].iloc[0].recall for c in cap_order]
        ax.plot(xs[:-1], ys[:-1], **{k: v for k, v in styles[st].items() if k != "label"}, zorder=3)
        ax.plot(xs[-2:], ys[-2:], color=styles[st]["color"], lw=0.8, ls=":", zorder=2)
        ax.scatter([xs[-1]], [ys[-1]], color=styles[st]["color"], marker=styles[st]["marker"], s=20, zorder=4)
        ax.plot([], [], **styles[st])
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=6.0)
    ax.set_xlabel("Link capacity $C$ (kbps)")
    ax.set_ylabel("Matched recall (% of pairs)")
    ax.set_ylim(-2, 57)
    ax.text(1.5, 52.0, "Video queue-limited", fontsize=6.4, color=S.INK2, ha="center")
    ax.set_title("(a)", loc="left", fontsize=8.5, fontweight="bold", pad=3)

    # Panel (b): Queueing + transmission delay (ms) vs link capacity
    ax = axs[1]
    ax.axvspan(-0.35, 3.35, color="#f2f2f2", zorder=0)
    ax.axhline(500.0, color=S.INK2, lw=0.8, ls="--", zorder=1)
    ax.text(6.1, 512.0, "$B_{\\max} = 500$ ms", fontsize=6.4, color=S.INK2, ha="right", va="bottom")
    for st in plot_streams:
        ys = [sc[(sc.cap_kbps == c) & (sc.stream == st)].iloc[0].mean_dly_ms for c in cap_order]
        ax.plot(xs[:-1], ys[:-1], **{k: v for k, v in styles[st].items() if k != "label"}, zorder=3)
        ax.scatter([xs[-1]], [ys[-1]], color=styles[st]["color"], marker=styles[st]["marker"], s=18, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=6.0)
    ax.set_xlabel("Link capacity $C$ (kbps)")
    ax.set_ylabel("Mean queue + TX delay (ms)")
    ax.set_ylim(-15, 575)
    ax.set_title("(b)", loc="left", fontsize=8.5, fontweight="bold", pad=3)

    # Panel (c): 3D prior amortization (cumulative MB vs mission duration)
    ax = axs[2]
    t_min = np.linspace(0.0, 12.0, 200)
    mb_h265_500 = R_h265_500 * (t_min * 60.0) / 8000.0
    mb_h265_250 = R_h265_250 * (t_min * 60.0) / 8000.0
    mb_tw_json = 18.4 + R_twin_json * (t_min * 60.0) / 8000.0
    mb_tw_bin = 18.4 + R_twin_bin * (t_min * 60.0) / 8000.0
    ax.plot(t_min, mb_h265_500, color=S.OI["blue"], lw=1.3, label="720p H.265, 500 kbps")
    ax.plot(t_min, mb_h265_250, color=S.OI["vermillion"], lw=1.2, ls="--", label="720p H.265, 250 kbps")
    ax.plot(t_min, mb_tw_json, color=S.INK, lw=1.5, label="Twin (JSON) + prior")
    ax.plot(t_min, mb_tw_bin, color=S.OI["green"], lw=1.2, ls="-.", label="Twin (binary) + prior")
    y_be = 18.4 + R_twin_json * (t_be_500_json * 60.0) / 8000.0
    ax.scatter([t_be_500_json], [y_be], color=S.INK, s=26, zorder=5)
    ax.annotate(
        f"Break-even\n{t_be_500_json:.1f} min",
        (t_be_500_json, y_be),
        xytext=(0.45, 28.5),
        fontsize=6.4,
        color=S.INK,
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=S.INK2, lw=0.7),
    )
    ax.axvline(298.4 / 60.0, color=S.INK2, lw=0.7, ls=":")
    ax.axvline(619.1 / 60.0, color=S.INK2, lw=0.7, ls=":")
    ax.text(298.4 / 60.0 + 0.28, 2.0, "Flight B\n(5.0 min)", fontsize=6.0, color=S.INK2, va="bottom", ha="left")
    ax.text(619.1 / 60.0 - 0.35, 9.8, "4 flights\n(10.3 min)", fontsize=6.0, color=S.INK2, ha="right", va="bottom")
    ax.set_xlabel("Mission duration (min)")
    ax.set_ylabel("Cumulative data (MB)")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 58)
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    ax.set_title("(c)", loc="left", fontsize=8.5, fontweight="bold", pad=3)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.37, 1.02),
        ncol=3, fontsize=6.4, columnspacing=0.9, handletextpad=0.35
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=1.2)
    S.save(fig, "fig_capacity_prior")


def main():
    scripts_dir = Path(__file__).resolve().parent
    evid_dir = scripts_dir.parent
    repo_root = evid_dir.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", action="store_true", help="Render tables/figure directly from aggregate CSVs without .pkl files")
    ap.add_argument("--orig-cap-dir", type=Path, default=None)
    ap.add_argument("--r4-cap-dir", type=Path, default=None)
    ap.add_argument("--verify-orig-csv-dir", type=Path, default=None)
    ap.add_argument("--verify-4sl-csv-dir", type=Path, default=None)
    ap.add_argument("--csv-dir", type=Path, default=evid_dir / "tables")
    ap.add_argument("--out-csv-dir", type=Path, default=None)
    ap.add_argument("--out-tex-dir", type=Path, default=repo_root / "tables")
    ap.add_argument("--out-fig-dir", type=Path, default=repo_root / "figures" / "paper")
    ap.add_argument("--scripts-dir", type=Path, default=scripts_dir)
    a = ap.parse_args()

    out_csv_dir = a.out_csv_dir or a.csv_dir
    if a.from_csv or (a.orig_cap_dir is None and not (a.csv_dir / "cap_all_b500.pkl").exists()):
        sdf = pd.read_csv(a.csv_dir / "t_cap_summary.csv")
        ddf = pd.read_csv(a.csv_dir / "t_cap_diffs.csv")
    else:
        r4_dir = a.r4_cap_dir or a.orig_cap_dir
        sdf, ddf = aggregate_pkls(a.orig_cap_dir, r4_dir, a.scripts_dir)
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        sdf.to_csv(out_csv_dir / "t_cap_summary.csv", index=False)
        ddf.to_csv(out_csv_dir / "t_cap_diffs.csv", index=False)

    if a.verify_orig_csv_dir is not None:
        verify_invariance(sdf, ddf, a.verify_orig_csv_dir)
    if a.verify_4sl_csv_dir is not None:
        verify_4sl_invariance(sdf, ddf, a.verify_4sl_csv_dir)
    verify_lossless_freeze_regression(sdf)

    render_outputs(sdf, ddf, a.out_tex_dir, a.out_fig_dir, a.scripts_dir)
    print(f"\nSaved {a.out_tex_dir / 'paper_tab_capacity.tex'}, {a.out_tex_dir / 'supp_tab_capacity_full.tex'}, and {a.out_fig_dir / 'fig_capacity_prior.pdf/.png'}")


if __name__ == "__main__":
    main()
