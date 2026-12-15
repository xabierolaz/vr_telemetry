# -*- coding: utf-8 -*-
"""S101 (agent F, F-22) - Paper figure: presentation trade-offs of the display policies, blind track identity.

Inputs (read only):
  tables/t_twinB_metrics_long.csv   mean and 95 % channel CI (Ccal, 50 CRN) and lossless value (C0) per policy
  tables/t_twinB_pareto.csv         Pareto flags (four objectives) - only to check that no policy is dominated
  tables/t_twinB_filter_sweep.csv   gamma_warn x margin sweep of the existence filters (blind tracks)
  tables/t_twinB_ci_between.csv     two-stage bootstrap over flight-support passes (thin grey bars; all policies
                                    except the 2 s and 10 s timeouts, for which it was not computed)
Round 4 (agent W3): eight policies (R = 2 is a model check; the persistence filter is reported with the Bernoulli
existence filter, equivalent within the tolerance printed below) and between-pass intervals added.
Content: same as figures/fig_twinB_pareto (s89); layout changed so that nothing overlaps: three panels (a)-(c) plus a
legend cell instead of in-plot labels; the sweep is drawn for the Bernoulli filter only (the persistence filter is
within the tolerance printed by this script, see stdout) with the margin delta written next to its points.
Output: figures/paper/fig_policies_pareto.pdf/.png
Usage: PY s101_fig_pareto.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s100_paper_style as S  # noqa: E402

METRICS = [("NUIS_F", "In-view warnings also raised\non a lossless link (% of in-view)"),
           ("DEL", "Deletions of existing supports\n(% of support–ticks within 215 m)"),
           ("OOFA", "Warnings on out-of-view supports\n(% of out-of-view support–ticks)")]
XLAB = "Stale in-view support–ticks shown without\na warning (% of in-view support–ticks)"


def load():
    rows = S.read_csv("t_twinB_metrics_long.csv")
    M = {}
    for r in rows:
        M[(r["condition"], r["policy"], r["metric"])] = (S.fnum(r["mean"]), S.fnum(r["ci95_lo"]), S.fnum(r["ci95_hi"]))
    par = {(r["condition"], r["policy"]): r for r in S.read_csv("t_twinB_pareto.csv")}
    sw = [r for r in S.read_csv("t_twinB_filter_sweep.csv") if r["identity"] == "blind_tracks"]
    B = {}
    for r in S.read_csv("t_twinB_ci_between.csv"):
        if r["condition"] == "Ccal":
            B[(r["policy"], r["metric"])] = S.parse_interval(r["pass_boot_ci95"])
    return M, par, sw, B


def checks(M, par, sw):
    dom = [p for p in S.POLICY_ORDER if par[("Ccal", p)]["pareto_UNW"] != "True"]
    print("Pareto-dominated on Ccal (4 objectives):", dom or "none")
    # the default point of the sweep (delta = 4 deg, gamma_warn = 0.5) must be the main Ccal run
    for pol in ("Bernoulli", "Persistence"):
        d = [r for r in sw if r["policy"] == pol and r["margin_deg"] == "4.0" and r["gamma_warn"] == "0.5"][0]
        for m in ("UNW_all", "NUIS_F", "OOFA", "DEL"):
            a, b = S.fnum(d[m + "_mean"]), M[("Ccal", pol, m)][0]
            if abs(a - b) > 0.01:
                print(f"INCONSISTENCY sweep vs main: {pol} {m}: sweep {a} vs metrics_long {b}")
    dif = 0.0
    for rb in [r for r in sw if r["policy"] == "Bernoulli" and r["gamma_warn"]]:
        rp = [r for r in sw if r["policy"] == "Persistence" and r["margin_deg"] == rb["margin_deg"] and r["gamma_warn"] == rb["gamma_warn"]][0]
        for m in ("UNW_all", "NUIS_F", "OOFA", "DEL"):
            dif = max(dif, abs(S.fnum(rb[m + "_mean"]) - S.fnum(rp[m + "_mean"])))
    print(f"max |Bernoulli - Persistence| over the sweep (UNW, NUIS, OOFA, DEL): {dif:.2f} pp")
    return dif


def main():
    plt = S.setup()
    from matplotlib.lines import Line2D
    M, par, sw, B = load()
    dif = checks(M, par, sw)
    fig, axs = plt.subplots(2, 2, figsize=(S.FULL, 5.6))
    axs = axs.ravel()
    col_b, mk_b = S.POLICY_STYLE["Bernoulli"]
    off_map = {
        0: {0: (5, 3, "left"), 4: (-4, 5, "right"), 8: (-5, 4, "right")},
        1: {0: (-5, -5, "right"), 4: (-6, -4, "right"), 8: (-5, 4, "right")},
        2: {0: (-5, -3, "right"), 4: (4, 5, "left"), 8: (-5, 4, "right")},
    }
    for i, (ax, (ym, ylab)) in enumerate(zip(axs[:3], METRICS)):
        # tuning sweep of the Bernoulli filter: margin 0 -> 4 -> 8 deg at each gamma_warn
        for g, ls in (("0.5", "-"), ("0.8", "--"), ("0.95", ":")):
            pts = sorted([r for r in sw if r["policy"] == "Bernoulli" and r["gamma_warn"] == g], key=lambda r: float(r["margin_deg"]))
            xs = [S.fnum(r["UNW_all_mean"]) for r in pts]; ys = [S.fnum(r[ym + "_mean"]) for r in pts]
            ax.plot(xs, ys, color=col_b, lw=0.8, ls=ls, alpha=0.9, zorder=1)
            ax.scatter(xs, ys, s=10, marker="o", facecolors="white", edgecolors=col_b, linewidths=0.7, zorder=2)
            if g == "0.95":
                for r, x, y in zip(pts, xs, ys):
                    deg = int(round(float(r["margin_deg"])))
                    dx, dy, ha = off_map[i][deg]
                    ax.annotate(f"{deg}°", (x, y), xytext=(dx, dy), textcoords="offset points",
                                fontsize=7, color=col_b, ha=ha, va="bottom" if dy >= 0 else "top",
                                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=5)
        # policies whose points coincide (R = 2 with R = 1, Bernoulli with persistence) are drawn first and larger
        for pol in S.POLICY_ORDER8:
            col, mk = S.POLICY_STYLE[pol]
            sz = 34
            bx, by = B.get((pol, "UNW_all")), B.get((pol, ym))
            if bx is not None and by is not None:
                xm, ymm = M[("Ccal", pol, "UNW_all")][0], M[("Ccal", pol, ym)][0]
                ax.plot([max(0.0, bx[0]), bx[1]], [ymm, ymm], color="#9a9a9a", lw=2.2, alpha=0.45, zorder=0.5,
                        solid_capstyle="butt")
                ax.plot([xm, xm], [max(0.0, by[0]), by[1]], color="#9a9a9a", lw=2.2, alpha=0.45, zorder=0.5,
                        solid_capstyle="butt")
            x0, y0 = M[("C0", pol, "UNW_all")][0], M[("C0", pol, ym)][0]
            ax.scatter(x0, y0, s=sz, marker=mk, facecolors="white", edgecolors=col, linewidths=1.0, zorder=3)
            x, xl, xh = M[("Ccal", pol, "UNW_all")]; y, yl, yh = M[("Ccal", pol, ym)]
            xe = np.array([[x - xl], [xh - x]]) if np.isfinite(xl) else None
            ye = np.array([[y - yl], [yh - y]]) if np.isfinite(yl) else None
            ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="none", ecolor=col, elinewidth=0.8, capsize=1.8, zorder=3)
            ax.scatter(x, y, s=sz, marker=mk, facecolors=col, edgecolors="white", linewidths=0.5, zorder=4)
        ax.set_xlabel(XLAB); ax.set_ylabel(ylab)
        ax.set_xlim(-0.8, 19.5)
        S.panel_letter(ax, "abc"[i], x=0.97 if i == 0 else 0.97, y=0.985)
        ax.texts[-1].set_ha("right")
    # legend cell
    lg = axs[3]; lg.axis("off")
    h = [Line2D([], [], ls="", marker=S.POLICY_STYLE[p][1], ms=6.5, mfc=S.POLICY_STYLE[p][0], mec=S.POLICY_STYLE[p][0],
                label=S.POLICY_NAME[p]) for p in S.POLICY_ORDER8]
    lg.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, 1.0), ncol=1, handletextpad=0.5, labelspacing=0.5,
              title="Policy", alignment="left")
    h2 = [Line2D([], [], ls="", marker="o", ms=6, mfc=S.INK2, mec="white", label="C2 stress link (GE),\nmean and 95 % channel CI"),
          Line2D([], [], ls="-", lw=2.2, color="#9a9a9a", alpha=0.45, label="95 % interval between\nflight–support passes"),
          Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=S.INK2, label="Lossless link"),
          Line2D([], [], ls="-", lw=0.8, color=col_b, label="Existence filter tuning,\nγ$_{warn}$ = 0.5"),
          Line2D([], [], ls="--", lw=0.8, color=col_b, label="γ$_{warn}$ = 0.8"),
          Line2D([], [], ls=":", lw=0.8, color=col_b, label="γ$_{warn}$ = 0.95 (labels:\nmargin δ = 0, 4, 8°)")]
    axs[2].legend(handles=h2, loc="upper right", bbox_to_anchor=(1.0, 0.9), ncol=1, handletextpad=0.5, labelspacing=0.45,
                  fontsize=7.2, alignment="left")
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    S.save(fig, "fig_policies_pareto")
    print(f"note for the caption: persistence filter within {dif:.2f} pp of the Bernoulli filter at every sweep point")


if __name__ == "__main__":
    main()
