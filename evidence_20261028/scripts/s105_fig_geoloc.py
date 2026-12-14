# -*- coding: utf-8 -*-
"""S105 (agent F, F-22) - Paper figure: single-frame geolocation error against range and out-of-sample coverage.

Inputs (read only):
  (a) local_data/evidence_20261028/G/geo_obs.csv through s46_r95_conformal.load('dense5hz', 'id_C2', 'err_id') - the
      same selection as s46 (held-out mount, horizon/range gate, primary frame, reprojection identity tau = 3 deg,
      no geofence); envelopes refitted on all data with s46.fit_e1 / fit_e2 (functions imported, s46.main NOT run).
  (b) tables/t_geo_r95_oos.csv, set 'dense5hz/tau3': leave-one-flight-out coverage k/n per held-out flight and pooled;
      Wilson 95 % intervals (s40.wilson) and, for the pooled row, the pass-cluster bootstrap interval of the table.
Content as figures/fig_geo_error_vs_range (s46); changes: no titles inside the figure, panel letters, no 'published',
Okabe-Ito colours, flight names as in the manuscript, pass-bootstrap interval of the pooled coverage added.
Output: figures/paper/fig_geolocation.pdf/.png
Usage: PY s105_fig_geoloc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s100_paper_style as S  # noqa: E402
import s46_r95_conformal as G46  # noqa: E402
from s40_geo_core import wilson  # noqa: E402


def main():
    plt = S.setup()
    df = G46.load("dense5hz", "id_C2", "err_id")
    p1, p2 = G46.fit_e1(df), G46.fit_e2(df)
    print(f"n = {len(df)}, passes = {df['pass'].nunique()}, q_E1 = {p1['q']:.3f}, E2 bins = {p2['q']}")
    cov = [r for r in S.read_csv("t_geo_r95_oos.csv") if r["set"] == "dense5hz/tau3"]
    pooled = [r for r in cov if r["heldout_flight"] == "POOLED (LOFO)"][0]
    if int(pooled["n_test"]) != len(df):
        print("INCONSISTENCY: pooled n in t_geo_r95_oos.csv", pooled["n_test"], "vs points", len(df))
    rows = [r for r in cov if r["heldout_flight"].startswith("M_")] + [pooled]

    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    for corr, col, mk in (("A", S.OI["sky"], "o"), ("B", S.OI["vermillion"], "s")):
        s = df[df.corridor == corr]
        a.scatter(s.d, s.err, s=11, c=col, marker=mk, edgecolors="white", linewidths=0.3, zorder=3,
                  label=f"Corridor {corr} ({len(s)} frames, {s['pass'].nunique()} passes)")
    dd = np.linspace(18, 215, 400)
    a.plot(dd, G46.e0(dd), color=S.OI["grey"], lw=1.4, ls="--", label="In-sample envelope min(42, 15 + 0.13 d)", zorder=2)
    a.plot(dd, G46.env_e1(p1, dd), color=S.INK, lw=1.5, label=f"Scaled split-conformal, {p1['q']:.2f}(15 + 0.13 d)", zorder=2)
    a.plot(dd, G46.env_e2(p2, dd), color=S.INK, lw=1.2, ls=":", label="Range-conditional conformal", zorder=2)
    a.set_xlabel("Horizontal range d to the geolocated base (m)")
    a.set_ylabel("Base-contact error to the\nassociated support (m)")
    a.set_xlim(15, 220); a.set_ylim(0, 120)
    a.legend(loc="upper left", fontsize=7.0, ncol=1, bbox_to_anchor=(0.08, 1.0), labelspacing=0.3)
    S.panel_letter(a, "a")
    x = np.arange(len(rows))
    names = {"M_1_LiDAR+RGB": "M_1_LiDAR\n+RGB", "M_20_1R": "M_20_1R", "M_20_1RR": "M_20_1RR", "POOLED (LOFO)": "All\nflights"}
    for j, (k, mk, col, lab) in enumerate((("E0", "D", S.OI["grey"], "In-sample envelope"),
                                            ("E1", "o", S.INK, "Scaled split-conformal"),
                                            ("E2", "^", S.INK2, "Range-conditional"))):
        xs = x + (j - 1) * 0.22
        v = np.array([S.fnum(r[f"cov_{k}"]) for r in rows]); kk = [int(float(r[f"k_{k}"])) for r in rows]
        nn = [int(r["n_test"]) for r in rows]
        ci = np.array([wilson(k_, n_) for k_, n_ in zip(kk, nn)])
        b.errorbar(xs, 100 * v, yerr=[100 * (v - ci[:, 0]), 100 * (ci[:, 1] - v)], fmt="none", ecolor=col, elinewidth=1.0, capsize=2)
        b.scatter(xs, 100 * v, marker=mk, s=26, facecolors="white" if k == "E0" else col, edgecolors=col, linewidths=1.0, zorder=3, label=lab)
        lo, hi = S.parse_interval(pooled[f"passboot95_{k}"])
        b.plot([xs[-1] + 0.075] * 2, [100 * lo, 100 * hi], color=col, lw=0.8, ls=(0, (1.5, 1.2)))
    b.axhline(95, color=S.OI["grey"], lw=0.8, ls="--")
    b.set_xticks(x); b.set_xticklabels([names[r["heldout_flight"]] + f"\n(n = {r['n_test']})" for r in rows], fontsize=7.2)
    b.grid(axis="x", visible=False)
    b.set_ylabel("Held-out-flight coverage (%)"); b.set_ylim(-3, 108)
    b.legend(loc="lower right", fontsize=7.0, labelspacing=0.3, handletextpad=0.2)
    S.panel_letter(b, "b", x=0.985); b.texts[-1].set_ha("right")
    fig.tight_layout(w_pad=1.2)
    S.save(fig, "fig_geolocation")


if __name__ == "__main__":
    main()
