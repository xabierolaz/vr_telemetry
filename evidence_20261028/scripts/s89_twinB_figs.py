# -*- coding: utf-8 -*-
"""S89 (agent T4) - Figures of the blind-track twin (reads only T4 intermediates and t_twinB_* tables).

  fig_twinB_pareto        : Pareto panels (NUIS, DEL, OOFA vs UNW) on Ccal with 95 % channel CI, lossless points, and
                            the gamma_warn x margin curves of the Bernoulli and persistence filters (s86).
  fig_twinB_retire        : synthetic retirements (s85, Ccal): false presence after retirement per policy (in / out of
                            the FoV) and the trade-off false presence vs deletion of non-retired supports.
  fig_twinB_video_window  : video windows (s88, Ccal): video stale display vs the twin's no-live share split into the
                            link-caused and detector-caused parts, per clip, all on the 200 query instants.
Colours / markers: the policy families of s31/s36 (FAM, Epistemic-PD #c03f8f), already used in the paper's figures.
Usage: PY s89_twinB_figs.py
"""
from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402
import s36_twin2_cal_main as S36  # noqa: E402

FAM = S36.FAM
SHORT = S36.SHORT
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e6e6"


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
    return plt


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(B.FIGS / f"{name}.{ext}", bbox_inches="tight", **kw)


def fig_pareto(plt):
    from matplotlib.lines import Line2D
    D = pickle.loads((B.T4 / "s84_acc.pkl").read_bytes())
    pr = {lab: {p: B.per_rollout(D[lab]["acc"][p]) for p in C.POLICIES} for lab in ("Ccal", "C0")}
    sw = list(csv.DictReader((B.TABLES / "t_twinB_filter_sweep.csv").open(encoding="utf-8")))
    sw = [r for r in sw if r["identity"] == "blind_tracks" and r["policy"] in ("Bernoulli", "Persistence")]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0))
    panels = [("NUIS_F", "warnings in FoV a perfect link\nwould also raise (% of in-FoV)"),
              ("DEL", "deleted real supports\n(% of support-ticks within 215 m)"),
              ("OOFA", "alarms on out-of-FoV supports\n(% of out-of-FoV support-ticks)")]
    for ax, (ym, ylab) in zip(axs, panels):
        # filter tuning curves: margin 0 -> 4 -> 8 deg at each gamma_warn (thin lines), default point is the big marker
        for pol in ("Bernoulli", "Persistence"):
            col, mk = FAM[pol]
            for g, ls in (("0.5", "-"), ("0.8", "--"), ("0.95", ":")):
                pts = sorted([r for r in sw if r["policy"] == pol and r["gamma_warn"] == g], key=lambda r: float(r["margin_deg"]))
                xs = [float(r["UNW_all_mean"]) for r in pts]; ys = [float(r[ym + "_mean"]) for r in pts]
                ax.plot(xs, ys, color=col, lw=0.6, ls=ls, alpha=0.8, zorder=1)
                ax.scatter(xs, ys, s=9, marker=mk, color=col, alpha=0.6, linewidths=0, zorder=2)
        for pol in ["EpiR2"] + [p for p in C.POLICIES if p != "EpiR2"]:
            col, mk = FAM[pol]
            sz = 46 if pol == "EpiR2" else 28
            ax.scatter(np.nanmean(pr["C0"][pol]["UNW_all"]), np.nanmean(pr["C0"][pol][ym]), s=sz, marker=mk, facecolors="white",
                       edgecolors=col, linewidths=0.9, zorder=3)
            cx = C.ci_mean(pr["Ccal"][pol]["UNW_all"]); cy = C.ci_mean(pr["Ccal"][pol][ym])
            ax.errorbar(cx["mean"], cy["mean"], xerr=cx["hw"], yerr=cy["hw"], fmt="none", ecolor=col, elinewidth=0.6, capsize=1.5, zorder=3)
            ax.scatter(cx["mean"], cy["mean"], s=sz + 2, marker=mk, facecolors=col, edgecolors="white", linewidths=0.5, zorder=4)
        ax.set_xlabel("stale in-FoV support-ticks without warning\n(% of in-FoV; incl. false freshness)")
        ax.set_ylabel(ylab)
    offs = {"HoldLast": (-16, 6), "AoI2": (6, -3), "AoI5": (6, 2), "AoI10": (6, -3), "AoI30": (6, -8), "EpiR1": (6, 4),
            "Bernoulli": (5, 4), "Persistence": (5, -9), "EpiPD": (6, -10)}
    names = dict(SHORT, EpiR1="Contract R=1, R=2")
    for pol in offs:
        axs[0].annotate(names[pol], (np.nanmean(pr["Ccal"][pol]["UNW_all"]), np.nanmean(pr["Ccal"][pol]["NUIS_F"])), xytext=offs[pol],
                        textcoords="offset points", fontsize=5.8, color=INK)
    h = [Line2D([], [], ls="", marker=FAM[p][1], mfc=FAM[p][0], mec=FAM[p][0], label=SHORT[p]) for p in C.POLICIES]
    h += [Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, label="lossless"),
          Line2D([], [], ls="", marker="o", mfc=INK2, mec="white", label="calibrated GE (95 % CI)"),
          Line2D([], [], ls="-", lw=0.6, color=INK2, label=r"filters, $\delta$ 0/4/8$^\circ$, $\gamma_\mathrm{warn}$=0.5"),
          Line2D([], [], ls="--", lw=0.6, color=INK2, label=r"$\gamma_\mathrm{warn}$=0.8"),
          Line2D([], [], ls=":", lw=0.6, color=INK2, label=r"$\gamma_\mathrm{warn}$=0.95")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    save(fig, "fig_twinB_pareto")
    plt.close(fig)


def fig_retire(plt):
    R = pickle.loads((B.T4 / "s85_res.pkl").read_bytes())["Ccal"]
    order = ["HoldLast", "EpiR1", "EpiR2", "EpiPD", "Bernoulli", "Persistence", "AoI30", "AoI10", "AoI5", "AoI2"]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    y = np.arange(len(order))[::-1]
    fin = [np.mean(R["sm"][p]["per"]["fp_in"]) for p in order]; fout = [np.mean(R["sm"][p]["per"]["fp_out"]) for p in order]
    for yi, p, a, b in zip(y, order, fin, fout):
        col = FAM[p][0]
        ax.barh(yi, b, left=a, height=0.62, color=col, alpha=0.35, edgecolor="white", linewidth=1.0)
        ax.barh(yi, a, height=0.62, color=col, edgecolor="white", linewidth=1.0)
        det = R["sm"][p]["pooled"]["detected_pct"]
        ax.annotate(f"{a + b:.1f} s  ({det:.0f} % detected)", (a + b, yi), xytext=(3, -2.5), textcoords="offset points", fontsize=5.8, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[p] for p in order]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("false presence after retirement (s per retirement)\nsolid: support position in FoV; light: out of FoV")
    ax.set_xlim(0, max(np.add(fin, fout)) * 1.55)
    ax = axs[1]
    for p in C.POLICIES:
        col, mk = FAM[p]
        x = R["sm"][p]["per"]["fp_tot"]; yv = R["pr"][p]["DEL"]
        cx, cy = C.ci_mean(x), C.ci_mean(yv)
        ax.errorbar(cx["mean"], cy["mean"], xerr=cx["hw"], yerr=cy["hw"], fmt="none", ecolor=col, elinewidth=0.6, capsize=1.5)
        ax.scatter(cx["mean"], cy["mean"], s=28, marker=mk, facecolors=col, edgecolors="white", linewidths=0.5, zorder=3)
    lbl = {"HoldLast": (-14, 7), "EpiR1": (-70, 8), "Bernoulli": (5, 3), "Persistence": (5, -8), "AoI30": (5, 2),
           "AoI2": (5, -3), "AoI5": (5, -3), "AoI10": (5, -3)}
    names = dict(SHORT, EpiR1="Contract, Epistemic-PD")
    for p, o in lbl.items():
        ax.annotate(names[p], (np.mean(R["sm"][p]["per"]["fp_tot"]), np.nanmean(R["pr"][p]["DEL"])), xytext=o, textcoords="offset points",
                    fontsize=5.8, color=INK)
    ax.set_xlabel("false presence after retirement (s per retirement)")
    ax.set_ylabel("deleted non-retired supports\n(% of support-ticks within 215 m)")
    fig.tight_layout()
    save(fig, "fig_twinB_retire")
    plt.close(fig)


def fig_window(plt):
    rows = list(csv.DictReader((B.TABLES / "t_twinB_video_window.csv").open(encoding="utf-8")))
    rows = [r for r in rows if r["condition"] == "Ccal"]
    clips = [r["clip"] for r in rows]
    x = np.arange(len(clips))
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    w = 0.22
    V264, V265, LINK, DET = "#2a78d6", "#1baf7a", "#eb6834", "#a9a7a1"
    f = lambda r, k: float(r[k]) if r.get(k, "") not in ("", None) else np.nan  # noqa: E731
    ax.bar(x - w, [f(r, "video_h264_stale_pct") for r in rows], w * 0.92, color=V264, label="video H.264, stale (link only)")
    ax.bar(x, [f(r, "video_h265_stale_pct") for r in rows], w * 0.92, color=V265, label="video H.265, stale (link only)")
    lk = [f(r, "inst_none_live_link_all_pct") for r in rows]; dt = [f(r, "inst_none_live_det_all_pct") for r in rows]
    ax.bar(x + w, lk, w * 0.92, color=LINK, label="twin, no live support: link-caused")
    ax.bar(x + w, dt, w * 0.92, bottom=lk, color=DET, edgecolor="white", linewidth=1.0, label="twin, no live support: detector-caused")
    ax.set_xticks(x); ax.set_xticklabels([c.split(" ")[0] for c in clips]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("% of the 200 query instants")
    ax.legend(fontsize=6, frameon=False, loc="upper left", ncol=2)
    ax.set_ylim(0, max(np.nan_to_num(np.add(lk, dt))) * 1.45)
    fig.tight_layout()
    save(fig, "fig_twinB_video_window")
    plt.close(fig)


def main():
    plt = setup()
    fig_pareto(plt)
    fig_retire(plt)
    fig_window(plt)
    print("figures written")


if __name__ == "__main__":
    main()
