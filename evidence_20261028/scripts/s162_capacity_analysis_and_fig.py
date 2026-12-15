# -*- coding: utf-8 -*-
"""S162 - Aggregates the 12-clip capacity-limited FIFO bottleneck simulation (s161),
computes exact hierarchical bootstrap CIs (flight -> clip -> replicate, B=2000, s153.Engine),
computes exact 3D-prior amortization & break-even times from Table S14 rates,
and writes:
  - tables/paper_tab_capacity.tex
  - tables/supp_tab_capacity_full.tex
  - figures/paper/fig_capacity_prior.pdf & .png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "evidence_20261028" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import pandas as pd

import s100_paper_style as S
import s131_v4_lib as L
import s153_v5a_tables as S153

S.OUT = REPO_ROOT / "figures" / "paper"

CAP_DIR = REPO_ROOT / "local_data" / "evidence_20261028" / "cap_full"
TABLES_DIR = REPO_ROOT / "evidence_20261028" / "tables"


def make_engine(cids, B=2000):
    clips_meta = {c["clip"]: c for c in L.clips("neutral")}
    flight_of = {cid: clips_meta[cid]["flight"] for cid in cids}
    eng = S153.Engine(cids, flight_of, B=B)
    # Add R=10 bootstrap weights deterministically (same RNG convention as s153)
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


def main():
    cids = S153.NEUTRAL
    eng = make_engine(cids, B=2000)

    dfs = [pd.read_pickle(CAP_DIR / f"cap_{cid}_b500.pkl") for cid in cids]
    df = pd.concat(dfs, ignore_index=True)
    # Deduplicate lossless mc if > 1 rep ran (all identical by construction)
    ll = df[(df.cond == "lossless") & (df.mc == 0)]
    cc = df[df.cond == "Ccell"]
    df = pd.concat([ll, cc], ignore_index=True)

    # Optional B_max = 1.0 s sensitivity if present
    b1000_files = [CAP_DIR / f"cap_{cid}_b1000.pkl" for cid in cids]
    has_b1000 = all(p.exists() for p in b1000_files)
    df_b1000 = None
    if has_b1000:
        d1 = pd.concat([pd.read_pickle(p) for p in b1000_files], ignore_index=True)
        df_b1000 = d1[(d1.cond == "lossless") & (d1.mc == 0)]

    caps = [float("inf"), 1000.0, 750.0, 500.0, 350.0, 200.0, 100.0]
    streams = ["twin_json", "twin_bin", "h264_500", "h265_500", "h264_250", "h265_250"]

    summary_rows = []
    diff_rows = []
    for cond in ["Ccell", "lossless"]:
        sub_c = df[df.cond == cond]
        for cap in caps:
            sub = sub_c[sub_c.cap_kbps == cap]
            cubes = {}
            for st in streams:
                g = sub[sub.stream == st]
                cubes[st] = S153.Cube(g, ["pairs", "tp", "ov", "fa", "n", "inst_fa", "n_inst"], cids)
                rec = eng.point(cubes[st], S153.MET["recall"])
                f1 = eng.point(cubes[st], S153.MET["F1"])
                # clip-weighted mean of packet/delay metrics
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
            for st in ["h264_500", "h265_500", "h264_250", "h265_250"]:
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

    sdf = pd.DataFrame(summary_rows)
    ddf = pd.DataFrame(diff_rows)
    sdf.to_csv(TABLES_DIR / "t_cap_summary.csv", index=False)
    ddf.to_csv(TABLES_DIR / "t_cap_diffs.csv", index=False)

    print("=== CAPACITY BOTTLENECK SUMMARY (Ccell, B_max = 0.5 s, 12 clips) ===")
    sc = sdf[sdf.cond == "Ccell"]
    for cap in caps:
        print(f"\n--- C = {cap} kbps ---")
        for _, r in sc[sc.cap_kbps == cap].iterrows():
            frz = f"{r.frozen_pct:5.1f}%" if pd.notna(r.frozen_pct) else "   -- "
            stl = f"{r.stale_disp_pct:5.1f}%" if pd.notna(r.stale_disp_pct) else "   -- "
            print(
                f"  {r.stream:10s} | rec={r.recall:5.2f}% | qdrop={r.q_drop_pct:5.2f}% | "
                f"dly={r.mean_dly_ms:5.1f}ms (p95 {r.p95_dly_ms:5.1f}) | frz={frz} | stale>1s={stl}"
            )
        for _, d in ddf[(ddf.cond == "Ccell") & (ddf.cap_kbps == cap)].iterrows():
            ds = f"{d.delta_star:.1f}" if pd.notna(d.delta_star) else "--"
            print(
                f"    twin - {d.stream:8s} = {d['diff']:+5.1f} pp "
                f"95%=[{d.lo95:+5.1f}, {d.hi95:+5.1f}] delta*={ds} -> {d.decision}"
            )

    if df_b1000 is not None:
        b1000_rows = []
        print("\n=== B_max = 1.0 s SENSITIVITY (lossless + FIFO, 12 clips) ===")
        for cap in [500.0, 350.0, 200.0, 100.0]:
            sub = df_b1000[df_b1000.cap_kbps == cap]
            for st in ["twin_json", "twin_bin", "h264_500", "h265_500", "h265_250"]:
                g = sub[sub.stream == st]
                if len(g) == 0:
                    continue
                pairs_sum = int(g.pairs.sum())
                tp_sum = int(g.tp.sum())
                rec = 100.0 * tp_sum / pairs_sum
                q_drop = float(g.q_drop_pct.mean())
                mean_dly = float(g.mean_dly_ms.mean())
                p95_dly = float(g.p95_dly_ms.mean())
                b1000_rows.append(
                    dict(
                        cond="lossless",
                        cap_kbps=cap,
                        stream=st,
                        recall=rec,
                        q_drop_pct=q_drop,
                        mean_dly_ms=mean_dly,
                        p95_dly_ms=p95_dly,
                        pairs=pairs_sum,
                        tp=tp_sum,
                    )
                )
                if st != "twin_bin":
                    print(
                        f"  C={cap:4.0f} {st:10s} | rec={rec:5.2f}% | qdrop={q_drop:5.2f}% | "
                        f"dly={mean_dly:5.1f}ms"
                    )
        pd.DataFrame(b1000_rows).to_csv(TABLES_DIR / "t_cap_b1000_summary.csv", index=False)

    # --- 3D Prior amortization exact calculations (Table S14 rates)
    S_prior_Mbit = 18.4 * 8.0  # 147.2 Mbit
    R_twin_json = 45.41  # kbps (mission avg with 40 B IP/UDP/RTP headers)
    R_twin_bin = 12.80   # kbps (24 B binary pose with 28 B UDP headers; Table S14)
    R_h265_500 = 617.0   # kbps (with 40 B RTP + 19.4 Hz JSON pose; Table S14)
    R_h264_500 = 604.0   # kbps
    R_h265_250 = 357.0   # kbps
    R_h264_250 = 338.0   # kbps
    R_h265_500_bin = 586.0
    t_be_500_json = S_prior_Mbit * 1000.0 / (R_h265_500 - R_twin_json) / 60.0
    t_be_500_bin = S_prior_Mbit * 1000.0 / (R_h265_500_bin - R_twin_bin) / 60.0
    t_be_250_json = S_prior_Mbit * 1000.0 / (R_h265_250 - R_twin_json) / 60.0
    t_be_h264_500_json = S_prior_Mbit * 1000.0 / (R_h264_500 - R_twin_json) / 60.0
    print("\n=== 3D PRIOR AMORTIZATION (18.4 MB = 147.2 Mbit) ===")
    print(f"Break-even vs H.265 500k (JSON pose): {t_be_500_json:.2f} min ({t_be_500_json*60:.1f} s)")
    print(f"Break-even vs H.264 500k (JSON pose): {t_be_h264_500_json:.2f} min ({t_be_h264_500_json*60:.1f} s)")
    print(f"Break-even vs H.265 500k (binary pose): {t_be_500_bin:.2f} min ({t_be_500_bin*60:.1f} s)")
    print(f"Break-even vs H.265 250k (JSON pose): {t_be_250_json:.2f} min ({t_be_250_json*60:.1f} s)")
    for c_mbps in [0.5, 1.0, 2.0, 5.0, 10.0]:
        print(f"  Pre-flight download @ {c_mbps:4.1f} Mbps: {S_prior_Mbit / c_mbps:.1f} s ({S_prior_Mbit / c_mbps / 60:.2f} min)")

    # --- Write compact main-text LaTeX table: tables/paper_tab_capacity.tex
    lines = [
        "% generated by s162_capacity_analysis_and_fig.py from s161 capacity-limited FIFO bottleneck simulation (12 clips, Ccell DUCC LTE, B_max=0.5 s)",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Matched recall (\%)} & \multicolumn{2}{c}{Twin $-$ video (pp) [95\,\% hier.]} & Mean delay (ms) \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(l){8-8}",
        r"Capacity $C$ & Twin & H.264 & H.265 & H.265 & H.264 & H.265 & Twin / H.265 \\",
        r"(kbps) & (JSON) & $500$ & $500$ & $250$ & $500$~kbps & $500$~kbps & ($500$~kbps) \\",
        r"\midrule",
    ]
    for cap in caps:
        lbl = r"$\infty$ (exog.)" if not np.isfinite(cap) else f"${int(cap)}$"
        r_tw = sc[(sc.cap_kbps == cap) & (sc.stream == "twin_json")].iloc[0]
        r_64 = sc[(sc.cap_kbps == cap) & (sc.stream == "h264_500")].iloc[0]
        r_65 = sc[(sc.cap_kbps == cap) & (sc.stream == "h265_500")].iloc[0]
        r_25 = sc[(sc.cap_kbps == cap) & (sc.stream == "h265_250")].iloc[0]
        d_64 = ddf[(ddf.cond == "Ccell") & (ddf.cap_kbps == cap) & (ddf.stream == "h264_500")].iloc[0]
        d_65 = ddf[(ddf.cond == "Ccell") & (ddf.cap_kbps == cap) & (ddf.stream == "h265_500")].iloc[0]
        b64 = r"\textbf{" + f"{d_64['diff']:+.1f}" + "}" if d_64.decision == "difference detected" else f"{d_64['diff']:+.1f}"
        b65 = r"\textbf{" + f"{d_65['diff']:+.1f}" + "}" if d_65.decision == "difference detected" else f"{d_65['diff']:+.1f}"
        lines.append(
            f"{lbl} & ${r_tw.recall:.1f}$ & ${r_64.recall:.1f}$ & ${r_65.recall:.1f}$ & ${r_25.recall:.1f}$ & "
            f"${b64}$ {{{fmt_ci(d_64.lo95, d_64.hi95)}}} & "
            f"${b65}$ {{{fmt_ci(d_65.lo95, d_65.hi95)}}} & "
            f"${r_tw.mean_dly_ms:.1f}$ / ${r_65.mean_dly_ms:.0f}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (REPO_ROOT / "tables" / "paper_tab_capacity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Write full supplementary LaTeX table: tables/supp_tab_capacity_full.tex
    slines = [
        "% generated by s162_capacity_analysis_and_fig.py (12 clips, Ccell DUCC LTE, B_max=0.5 s)",
        r"\begin{tabular}{@{}llrrrrrrl@{}}",
        r"\toprule",
        r"Capacity & Stream & Recall & Queue drop & Total loss & Mean / p95 & Frozen / stale & Twin $-$ video (pp) & Decision \\",
        r"(kbps) & & (\%) & (\%) & (\%) & delay (ms) & $>1$~s (\%) & [95\,\% hier.] & \\",
        r"\midrule",
    ]
    nice_name = {
        "twin_json": "Twin (JSON)",
        "twin_bin": "Twin (binary)",
        "h264_500": r"H.264, $500$~kbps",
        "h265_500": r"H.265, $500$~kbps",
        "h264_250": r"H.264, $250$~kbps",
        "h265_250": r"H.265, $250$~kbps",
    }
    for ci, cap in enumerate(caps):
        lbl = r"$\infty$" if not np.isfinite(cap) else f"${int(cap)}$"
        for si, st in enumerate(streams):
            r = sc[(sc.cap_kbps == cap) & (sc.stream == st)].iloc[0]
            frz_s = "--" if pd.isna(r.frozen_pct) else f"${r.frozen_pct:.1f}$ / ${r.stale_disp_pct:.1f}$"
            if st.startswith("twin"):
                diff_s, dec_s = "--", ""
            else:
                d = ddf[(ddf.cond == "Ccell") & (ddf.cap_kbps == cap) & (ddf.stream == st)].iloc[0]
                diff_s = f"${d['diff']:+.1f}$ {{{fmt_ci(d.lo95, d.hi95)}}}"
                dec_s = d.decision
            slines.append(
                f"{lbl if si == 0 else ''} & {nice_name[st]} & ${r.recall:.1f}$ & ${r.q_drop_pct:.1f}$ & "
                f"${r.tot_loss_pct:.1f}$ & ${r.mean_dly_ms:.1f}$ / ${r.p95_dly_ms:.1f}$ & {frz_s} & {diff_s} & {dec_s} \\\\"
            )
        if ci < len(caps) - 1:
            slines.append(r"\midrule")
    slines += [r"\bottomrule", r"\end{tabular}"]
    (REPO_ROOT / "tables" / "supp_tab_capacity_full.tex").write_text("\n".join(slines) + "\n", encoding="utf-8")

    # --- Generate publication-grade 3-panel vector figure: fig_capacity_prior.pdf/.png
    plt = S.setup()
    fig, axs = plt.subplots(1, 3, figsize=(S.FULL, 3.05), gridspec_kw={"width_ratios": [1.12, 1.12, 1.06]})

    # x-axis positions for finite capacities + inf
    cap_order = [100.0, 200.0, 350.0, 500.0, 750.0, 1000.0, float("inf")]
    xs = np.arange(len(cap_order))
    xlabels = ["100", "200", "350", "500", "750", "1000", r"$\infty$"]

    styles = {
        "twin_json": dict(color=S.INK, marker="D", ms=4.5, lw=1.6, ls="-", label="Twin (JSON, 45 kbps)"),
        "h265_500": dict(color=S.OI["blue"], marker="s", ms=4.3, lw=1.3, ls="-", label="H.265, 500 kbps"),
        "h264_500": dict(color=S.OI["sky"], marker="o", ms=4.3, lw=1.3, ls="-", label="H.264, 500 kbps"),
        "h265_250": dict(color=S.OI["vermillion"], marker="^", ms=4.3, lw=1.2, ls="--", label="H.265, 250 kbps"),
        "h264_250": dict(color=S.OI["orange"], marker="v", ms=4.0, lw=1.1, ls=":", label="H.264, 250 kbps"),
    }

    # Panel (a): Matched recall vs link capacity
    ax = axs[0]
    ax.axvspan(-0.35, 3.35, color="#f2f2f2", zorder=0)
    for st in ["twin_json", "h265_500", "h264_500", "h265_250", "h264_250"]:
        ys = [sc[(sc.cap_kbps == c) & (sc.stream == st)].iloc[0].recall for c in cap_order]
        ax.plot(xs[:-1], ys[:-1], **{k: v for k, v in styles[st].items() if k != "label"}, zorder=3)
        ax.plot(xs[-2:], ys[-2:], color=styles[st]["color"], lw=0.8, ls=":", zorder=2)
        ax.scatter([xs[-1]], [ys[-1]], color=styles[st]["color"], marker=styles[st]["marker"], s=20, zorder=4)
        ax.plot([], [], **styles[st])
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=6.1)
    ax.set_xlabel("Link capacity $C$ (kbps)")
    ax.set_ylabel("Matched recall (% of pairs)")
    ax.set_ylim(-2, 57)
    ax.text(1.5, 52.0, "Video queue-limited", fontsize=6.5, color=S.INK2, ha="center")
    ax.set_title("(a)", loc="left", fontsize=8.5, fontweight="bold", pad=3)

    # Panel (b): Queueing + transmission delay (ms) vs link capacity
    ax = axs[1]
    ax.axvspan(-0.35, 3.35, color="#f2f2f2", zorder=0)
    ax.axhline(500.0, color=S.INK2, lw=0.8, ls="--", zorder=1)
    ax.text(6.1, 512.0, "$B_{\\max} = 500$ ms", fontsize=6.4, color=S.INK2, ha="right", va="bottom")
    for st in ["twin_json", "h265_500", "h264_500", "h265_250"]:
        ys = [sc[(sc.cap_kbps == c) & (sc.stream == st)].iloc[0].mean_dly_ms for c in cap_order]
        ax.plot(xs[:-1], ys[:-1], **{k: v for k, v in styles[st].items() if k != "label"}, zorder=3)
        ax.scatter([xs[-1]], [ys[-1]], color=styles[st]["color"], marker=styles[st]["marker"], s=18, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=6.1)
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
    ax.plot(t_min, mb_h265_500, color=S.OI["blue"], lw=1.3, label="H.265, 500 kbps")
    ax.plot(t_min, mb_h265_250, color=S.OI["vermillion"], lw=1.2, ls="--", label="H.265, 250 kbps")
    ax.plot(t_min, mb_tw_json, color=S.INK, lw=1.5, label="Twin (JSON) + prior")
    ax.plot(t_min, mb_tw_bin, color=S.OI["green"], lw=1.2, ls="-.", label="Twin (binary) + prior")
    # Mark break-even vs 500k and recorded flights without any overlap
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
    ax.text(298.4 / 60.0 + 0.18, 2.0, "Flight B\n(5.0 min)", fontsize=6.1, color=S.INK2, va="bottom", ha="left")
    ax.text(619.1 / 60.0 - 0.18, 10.5, "4 flights\n(10.3 min)", fontsize=6.1, color=S.INK2, ha="right", va="bottom")
    ax.set_xlabel("Mission duration (min)")
    ax.set_ylabel("Cumulative data (MB)")
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 58)
    ax.legend(loc="upper left", fontsize=5.9, handlelength=1.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    ax.set_title("(c)", loc="left", fontsize=8.5, fontweight="bold", pad=3)

    # Shared top legend for panels (a)-(b)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.37, 1.02), ncol=3, fontsize=6.7, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.87), w_pad=1.2)
    S.save(fig, "fig_capacity_prior")
    print("\nSaved tables/paper_tab_capacity.tex, tables/supp_tab_capacity_full.tex, and figures/paper/fig_capacity_prior.pdf/.png")


if __name__ == "__main__":
    main()
