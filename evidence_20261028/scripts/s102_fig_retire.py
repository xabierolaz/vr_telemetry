# -*- coding: utf-8 -*-
"""S102 (agent F, F-22) - NOT USED in the manuscript since round 4 (retirements are reported in Table paper_tab_retire, from t_t5_retire.csv); kept for reference. Paper figure: synthetic retirements on the calibrated link (blind track identity).

Input (read only): tables/t_twinB_retire.csv, rows condition == 'Ccal' (200 retirements, 50 replications; s85).
  (a) false presence per retirement, split by whether the former position of the retired support is in the true field
      of view (fp_in_mean) or not (fp_out_mean); text: total and share of retirements detected (all / observable).
  (b) total false presence (fp_tot, mean and 95 % CI) against deletions of the supports that were NOT retired
      (static_DEL, mean and 95 % CI).
Content as figures/fig_twinB_retire (s89, which read the s85 pickle); the numbers here come from the table only.
The policy markers in front of the names of (a) are the legend of (b) (no in-plot labels, nothing overlaps).
Output: figures/paper/fig_retirements.pdf/.png
Usage: PY s102_fig_retire.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s100_paper_style as S  # noqa: E402

ORDER = ["HoldLast", "EpiR1", "EpiR2", "EpiPD", "Bernoulli", "Persistence", "AoI30", "AoI10", "AoI5", "AoI2"]


def main():
    plt = S.setup()
    rows = {r["policy"]: r for r in S.read_csv("t_twinB_retire.csv") if r["condition"] == "Ccal"}
    n_ev = {r["n_events"] for r in rows.values()}; n_obs = {r["n_observable"] for r in rows.values()}
    print("retirements:", n_ev, "observable:", n_obs)
    for p in ORDER:   # consistency: in + out = total (rounding of the means)
        r = rows[p]
        tot = S.parse_ci(r["fp_tot"])[0]
        if abs(S.fnum(r["fp_in_mean"]) + S.fnum(r["fp_out_mean"]) - S.fnum(r["fp_tot_mean"])) > 0.05 or abs(tot - S.fnum(r["fp_tot_mean"])) > 0.051:
            print("INCONSISTENCY fp_in + fp_out != fp_tot:", p, r["fp_in_mean"], r["fp_out_mean"], r["fp_tot_mean"])
    fig, (a, b) = plt.subplots(2, 1, figsize=(S.FULL, 6.4), gridspec_kw={"height_ratios": [1.15, 1]})
    y = np.arange(len(ORDER))[::-1]
    for yi, p in zip(y, ORDER):
        r = rows[p]; col, mk = S.POLICY_STYLE[p]
        fin, fout = S.fnum(r["fp_in_mean"]), S.fnum(r["fp_out_mean"])
        a.barh(yi, fin, height=0.66, color=col, edgecolor="white", linewidth=0.6)
        a.barh(yi, fout, left=fin, height=0.66, color=col, alpha=0.35, edgecolor="white", linewidth=0.6)
        det, deto = S.fnum(r["detected_pct"]), S.fnum(r["detected_obs_pct"])
        a.annotate(f"{fin + fout:.1f} s;  detected {det:.0f} % of all, {deto:.0f} % of re-viewed", (fin + fout, yi), xytext=(4, 0),
                   textcoords="offset points", va="center", fontsize=7.2, color=S.INK2)
        a.scatter(-0.022, yi, marker=mk, s=30, color=col, transform=a.get_yaxis_transform(), clip_on=False, zorder=5)
    a.set_yticks(y); a.set_yticklabels([S.POLICY_NAME[p] for p in ORDER])
    a.tick_params(axis="y", length=0, pad=20)
    a.set_ylim(-0.6, len(ORDER) + 0.25)
    a.grid(axis="y", visible=False)
    a.set_xlim(0, 110)
    a.set_xlabel("False presence after a retirement (s per retirement)")
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=S.INK2, label="former position in view"),
                      Patch(color=S.INK2, alpha=0.35, label="out of view")], loc="lower right", fontsize=7.2)
    S.panel_letter(a, "a")
    for p in S.POLICY_ORDER:
        r = rows[p]; col, mk = S.POLICY_STYLE[p]
        x, xl, xh = S.parse_ci(r["fp_tot"]); yv, yl, yh = S.parse_ci(r["static_DEL"])
        xe = [[x - xl], [xh - x]] if np.isfinite(xl) else None
        ye = [[yv - yl], [yh - yv]] if np.isfinite(yl) else None
        big = p in ("EpiR2", "Bernoulli")
        b.errorbar(x, yv, xerr=xe, yerr=ye, fmt="none", ecolor=col, elinewidth=0.8, capsize=1.8, zorder=2)
        b.scatter(x, yv, s=62 if big else 36, marker=mk, color=col, edgecolors="white", linewidths=0.5, zorder=1 if big else 3)
    b.set_xlabel("False presence after a retirement (s per retirement)")
    b.set_ylabel("Deletions of supports not retired\n(% of support–ticks within 215 m)")
    b.set_xlim(-2, 75)
    S.panel_letter(b, "b", x=0.985); b.texts[-1].set_ha("right")
    fig.tight_layout(h_pad=1.5)
    S.save(fig, "fig_retirements")


if __name__ == "__main__":
    main()
