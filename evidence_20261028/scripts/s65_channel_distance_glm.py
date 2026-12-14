# -*- coding: utf-8 -*-
"""S65 - Loss vs. range / RSSI on the measured uplink (F-14, agent C). Run with venv_stats (statsmodels).

Input : local_data/evidence_20261028/C/link_trace_<slug>.csv (s64), airborne & observable intervals.
Model : logit P(interval in a loss episode) ~ distance_100m + C(flight)   and   ~ rad_rssi + C(flight)
        (binomial GLM; cluster-robust SE with clusters = 30-s blocks within flight, for serial correlation)
Also  : Bad-time share by distance bin (per flight and pooled).
Output: tables/t_channel_distance_glm.csv, tables/t_channel_loss_by_distance.csv, figures/fig_channel_loss_vs_distance.pdf/.png
No randomness.
Usage : local_data/evidence_20261028/venv_stats/Scripts/python.exe s65_channel_distance_glm.py
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.formula.api as smf

PAPER = Path(__file__).resolve().parents[2]
CDIR = PAPER / "local_data" / "evidence_20261028" / "C"
TABLES = PAPER / "evidence_20261028" / "tables"
FIGS = PAPER / "evidence_20261028" / "figures"
FLIGHTS = ["m20_1rr", "m20_1r", "m20_1", "m1_lidar_rgb"]
BINS = [0, 150, 300, 450, 600, 800]


def main():
    dfs = []
    for s in FLIGHTS:
        d = pd.read_csv(CDIR / f"link_trace_{s}.csv")
        d = d[d.in_airborne & d.observable].copy()
        d["flight"] = s
        d["loss"] = (d.state == "loss").astype(int)
        d["dist_100m"] = d.dist_home_2d_m / 100.0
        d["block"] = s + "_" + ((d.t_start_unix - d.t_start_unix.min()) // 30).astype(int).astype(str)
        dfs.append(d)
    d = pd.concat(dfs, ignore_index=True).dropna(subset=["dist_100m", "rad_rssi"])
    rows = []
    for name, f in (("distance", "loss ~ dist_100m + C(flight)"), ("rssi", "loss ~ rad_rssi + C(flight)"),
                    ("distance_pooled_no_flight_FE", "loss ~ dist_100m")):
        m = smf.glm(f, d, family=__import__("statsmodels.api").api.families.Binomial()).fit(cov_type="cluster", cov_kwds=dict(groups=pd.factorize(d.block)[0]))
        term = "dist_100m" if "dist" in name else "rad_rssi"
        b, se = m.params[term], m.bse[term]
        rows.append(dict(model=name, formula=f, term=term, coef=b, se_cluster=se, odds_ratio=np.exp(b),
                         or_ci95_lo=np.exp(b - 1.96 * se), or_ci95_hi=np.exp(b + 1.96 * se), p_value=m.pvalues[term],
                         n_intervals=int(m.nobs), n_loss_intervals=int(d.loss.sum()), n_clusters=int(d.block.nunique())))
    pd.DataFrame(rows).to_csv(TABLES / "t_channel_distance_glm.csv", index=False, float_format="%.6g")
    # bad share by distance bin
    d["bin"] = pd.cut(d.dist_home_2d_m, BINS, right=False)
    tb = []
    for key, g in list(d.groupby(["flight", "bin"], observed=True)) + [(("pooled", b), g) for b, g in d.groupby("bin", observed=True)]:
        tb.append(dict(flight=key[0], dist_bin_m=str(key[1]), T_obs_s=g.dt_s.sum(), bad_time_s=g.bad_time_s.sum(),
                       bad_share=g.bad_time_s.sum() / g.dt_s.sum(), n_loss_intervals=int(g.loss.sum()), median_rssi=g.rad_rssi.median()))
    tb = pd.DataFrame(tb)
    tb.to_csv(TABLES / "t_channel_loss_by_distance.csv", index=False, float_format="%.6g")
    (TABLES / "t_channel_distance_glm.meta.json").write_text(json.dumps(dict(
        generated_by="s65_channel_distance_glm.py", versions=dict(python=platform.python_version(), statsmodels=statsmodels.__version__,
                                                                  pandas=pd.__version__, numpy=np.__version__)), indent=1))
    print(pd.DataFrame(rows).to_string())
    print(tb.to_string())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pooled = tb[tb.flight == "pooled"]
    fig, a = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(len(pooled))
    a.bar(x, pooled.bad_share * 100, color="#2a78d6", width=0.6)
    for i, (_, r) in enumerate(pooled.iterrows()):
        a.text(i, r.bad_share * 100 + 0.5, f"{r.bad_share * 100:.1f} %\n{r.T_obs_s:.0f} s obs.", ha="center", fontsize=7, color="#52514e")
    a.set_xticks(x, [b.replace("[", "").replace(")", "").replace(", ", "-") for b in pooled.dist_bin_m], fontsize=8)
    a.set_xlabel("horizontal distance to Home (m)", fontsize=8)
    a.set_ylabel("uplink Bad-time share (%)", fontsize=8)
    a.set_ylim(0, max(pooled.bad_share * 100) * 1.35 + 1)
    a.grid(axis="y", alpha=0.25, lw=0.5)
    a.set_title("Measured GCS->UAV uplink loss vs. range (4 flights, airborne)", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"fig_channel_loss_vs_distance.{ext}", dpi=200)


if __name__ == "__main__":
    main()
