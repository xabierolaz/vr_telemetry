# -*- coding: utf-8 -*-
"""S104 (agent F, F-22) - Paper figure: sensitivity to the video-telemetry offset and to the tuning of the filters.

Inputs (read only):
  (a) tables/t_twinB_sync.csv (agent T4, s87), condition Ccal: change of each measure with respect to the baseline
      (pp, with 95 % CI as given in the table) when dt_sync is shifted by -0.5/+0.5 s on every flight or by -1/+1 s on
      the corridor-B flight (M_1_LiDAR+RGB); 'consistent' (whole chain shifted; Welch CI) filled,
      'misspecified' (only on-board geolocation shifted; paired CRN CI) open.
  (b, c) tables/t_twinB_filter_sweep.csv (agent T4, s86): ground margin delta x gamma_warn of the Bernoulli existence
      filter with blind tracks (lines as in fig_policies_pareto), the three-state rule (R = 1) for reference and, in
      (b), the Bernoulli filter with identity by reprojection at gamma_warn = 0.5 (the check of a reviewer's remark).
      (b) warnings on out-of-view supports; (c) false presence after a synthetic retirement.
Output: figures/paper/fig_sensitivity.pdf/.png
Usage: PY s104_fig_sensitivity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s100_paper_style as S  # noqa: E402

ROWS = [("EpiR1", "live_F_post", "live confirmation"), ("EpiR1", "UNW_all", "UNW"), ("EpiR1", "NUIS_F", "NUIS"),
        ("EpiR1", "OOFA", "OOFA"), ("HoldLast", "UNW_all", "UNW"), ("Bernoulli", "OOFA", "OOFA"), ("Bernoulli", "DEL", "DEL")]
VARIANTS = [("all_m0.5", "All flights −0.5 s", "v"), ("all_p0.5", "All flights +0.5 s", "^"),
            ("M1_m1.0", "Corridor-B flight −1 s", "s"), ("M1_p1.0", "Corridor-B flight +1 s", "D")]


def main():
    plt = S.setup()
    from matplotlib.lines import Line2D
    sy = {(r["variant"], r["mode"], r["policy"], r["metric"]): r for r in S.read_csv("t_twinB_sync.csv") if r["condition"] == "Ccal"}
    sw = S.read_csv("t_twinB_filter_sweep.csv")
    fig = plt.figure(figsize=(S.FULL, 7.6))
    gt = fig.add_gridspec(1, 1, left=0.43, right=0.9, top=0.9, bottom=0.53)
    gb = fig.add_gridspec(1, 2, left=0.12, right=0.99, top=0.42, bottom=0.1, wspace=0.42)
    a = fig.add_subplot(gt[0, 0]); b = fig.add_subplot(gb[0, 0]); c = fig.add_subplot(gb[0, 1])
    # ---------------- (a) dt_sync
    y = np.arange(len(ROWS))[::-1]
    offs = np.linspace(-0.33, 0.33, 2 * len(VARIANTS))
    for yi, (pol, met, mlab) in zip(y, ROWS):
        col = S.POLICY_STYLE[pol][0]
        k = 0
        for v, vlab, mk in VARIANTS:
            for mode in ("consistent", "misspecified"):
                r = sy[(v, mode, pol, met)]
                d = S.fnum(r["diff"]); lo, hi = S.parse_interval(r["diff_ci95"])
                yy = yi + offs[k]; k += 1
                a.errorbar(d, yy, xerr=[[d - lo], [hi - d]], fmt="none", ecolor=col, elinewidth=0.7, capsize=1.2)
                a.scatter(d, yy, s=20, marker=mk, facecolors=col if mode == "consistent" else "white", edgecolors=col, linewidths=0.9, zorder=3)
        if yi % 2 == 0:
            a.axhspan(yi - 0.5, yi + 0.5, color="#f4f4f4", zorder=0, lw=0)
        base = S.fnum(sy[("baseline", "-", pol, met)]["value"])
        a.text(1.005, yi, f"{base:.1f} %", transform=a.get_yaxis_transform(), va="center", ha="left", fontsize=7.2, color=S.INK2)
    a.text(1.005, len(ROWS) - 0.45, "baseline", transform=a.get_yaxis_transform(), va="center", ha="left", fontsize=7.2, color=S.INK2)
    a.axvline(0, color=S.INK2, lw=0.7)
    a.set_yticks(y); a.set_yticklabels([f"{S.POLICY_NAME[p]}: {m}" for p, _, m in ROWS], fontsize=7.8)
    for t, (p, _, _) in zip(a.get_yticklabels(), ROWS):
        t.set_color(S.POLICY_STYLE[p][0] if p != "HoldLast" else S.INK)
    a.tick_params(axis="y", length=0); a.grid(axis="y", visible=False)
    a.set_ylim(-0.5, len(ROWS) - 0.5); a.set_xlim(-15.5, 9.5)
    a.set_xlabel("Change from the baseline offset (percentage points, 95 % CI)")
    h = [Line2D([], [], ls="", marker=mk, ms=5.5, mfc=S.INK2, mec=S.INK2, label=vl) for _, vl, mk in VARIANTS]
    h += [Line2D([], [], ls="", marker="o", ms=5.5, mfc=S.INK2, mec=S.INK2, label="whole chain shifted"),
          Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec=S.INK2, label="geolocation only")]
    a.legend(handles=h, loc="lower center", ncol=3, fontsize=7.0, columnspacing=0.8, handletextpad=0.2,
             bbox_to_anchor=(0.45, 1.0))
    S.panel_letter(a, "a", x=-0.85, y=1.1)
    # ---------------- (b, c) filter tuning
    col_b = S.POLICY_STYLE["Bernoulli"][0]; col_r = S.POLICY_STYLE["EpiR1"][0]
    for ax, met, ylab in ((b, "OOFA_mean", "Warnings on out-of-view supports\n(% of out-of-view support–ticks)"),
                          (c, "retire_fp_tot_mean", "False presence after a\nretirement (s per retirement)")):
        for g, ls in (("0.5", "-"), ("0.8", "--"), ("0.95", ":")):
            pts = sorted([r for r in sw if r["identity"] == "blind_tracks" and r["policy"] == "Bernoulli" and r["gamma_warn"] == g],
                         key=lambda r: float(r["margin_deg"]))
            ax.plot([float(r["margin_deg"]) for r in pts], [S.fnum(r[met]) for r in pts], ls=ls, color=col_b, lw=1.1,
                    marker=S.POLICY_STYLE["Bernoulli"][1], ms=5)
        pts = sorted([r for r in sw if r["identity"] == "blind_tracks" and r["policy"] == "EpiR1"], key=lambda r: float(r["margin_deg"]))
        ax.plot([float(r["margin_deg"]) for r in pts], [S.fnum(r[met]) for r in pts], color=col_r, lw=1.1,
                marker=S.POLICY_STYLE["EpiR1"][1], ms=5)
        if met == "OOFA_mean":
            pts = sorted([r for r in sw if r["identity"] == "dense_G_reprojection" and r["policy"] == "Bernoulli" and r["gamma_warn"] == "0.5"],
                         key=lambda r: float(r["margin_deg"]))
            ax.plot([float(r["margin_deg"]) for r in pts], [S.fnum(r[met]) for r in pts], color=S.OI["grey"], lw=1.1, ls="-.",
                    marker=S.POLICY_STYLE["Bernoulli"][1], ms=5, mfc="white")
        ax.set_xticks([0, 4, 8]); ax.set_xlabel("Ground-frustum margin δ (°)"); ax.set_ylabel(ylab)
        ax.set_xlim(-0.6, 8.6)
    b.set_ylim(-0.5, 14); c.set_ylim(-2, 66)
    hb = [Line2D([], [], ls="-", color=col_b, marker="P", ms=5, label="Existence filter, γ$_{warn}$ = 0.5"),
          Line2D([], [], ls="--", color=col_b, label="γ$_{warn}$ = 0.8"),
          Line2D([], [], ls=":", color=col_b, label="γ$_{warn}$ = 0.95"),
          Line2D([], [], ls="-", color=col_r, marker="o", ms=5, label="Three-state rule"),
          Line2D([], [], ls="-.", color=S.OI["grey"], marker="P", mfc="white", ms=5,
                 label="Bernoulli, γ$_{warn}$ = 0.5,\nidentity by reprojection")]
    fig.legend(handles=hb, loc="upper center", ncol=3, fontsize=7.2, bbox_to_anchor=(0.55, 0.035), handlelength=2.4,
               columnspacing=1.2)
    S.panel_letter(b, "b"); S.panel_letter(c, "c", x=0.985); c.texts[-1].set_ha("right")
    S.save(fig, "fig_sensitivity")


if __name__ == "__main__":
    main()
