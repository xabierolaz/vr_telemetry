# -*- coding: utf-8 -*-
"""S108 (agent F, F-22) - Paper figure: validation of the calibrated GE channel against the measured command uplink
(content of fig_channel_validation, agent C) and, optionally, comparison with the cellular calibration of agent C2.

Panels (a)-(d) recompute exactly the data of s63_channel_validate.py's figure with s63's own functions (imported;
s63.main is NOT run, no table is written): pooled airborne SMM parameters from tables/t_channel_calibration.json,
R = 500 replicates of common.TimeGE through the same 1-s observation operator (s62.load_ops('airborne')), seeds
63000 + r as in s63; measured series from the same operators; (d) from tables/t_channel_episodes.csv.
  (a) lost time per outage, (b) loss-free run between outages: measured ECDF vs 95 % simulation band;
  (c) ACF of the per-interval loss fraction; (d) share of outages beyond a distance from the take-off point vs the
      share of observed time (what a stationary GE implies).
Panel (e) (only if tables/t_cell_calibration.json exists; --no-cell to omit): the (T_B, p) plane with the command
  uplink calibration (pooled, 95 % CI), the stress and worst-flight conditions of the paper and the GE calibration of
  the DUCC cellular uplink per site and pooled (agent C2, s98; 95 % CI). PROVISIONAL until agent C2 publishes
  README_C2_cellular.md: re-run this script after C2 finishes.
Changes w.r.t. fig_channel_validation: no title with internal names ('TimeGE', 'R=500 replicates'), panel letters,
labels as in the manuscript ('outage', 'take-off point'), Okabe-Ito colours, 2-row layout at the printed width.
Outputs: figures/paper/fig_channel_validation.pdf/.png (a-d) and, with the cellular panel,
         figures/paper/fig_channel_validation_cell.pdf/.png (a-e)
Usage: PY s108_fig_channel_validation.py [--no-cell]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s100_paper_style as S  # noqa: E402
import s63_channel_validate as V  # noqa: E402
import s69_channel_lib as L  # noqa: E402
from s62_channel_calibrate import load_ops  # noqa: E402

MEAS, SIM = S.OI["vermillion"], S.OI["blue"]
CELL_SITE = {"A": "o", "B": "s", "C": "^", "pooled": "D"}


def compute():
    cal = json.loads((L.TABLES / "t_channel_calibration.json").read_text())
    par = cal[V.SCOPE]["pooled"]["smm"]
    p, TB = par["p_loss"], par["T_B_s"]
    ops = load_ops(V.SCOPE)
    emp = {}
    for slug, o in ops.items():
        df = o["df"]
        det = L.detect(df.n_rx.values, df.dt_s.values, np.nan_to_num(df.rate_hz.values), o["mask"])
        emp[slug] = V.summarize(det, o)
    flights = list(L.FLIGHTS)
    sims = {s: [] for s in flights}
    for r in range(V.R):
        rng = np.random.default_rng(63000 + r)
        for s in flights:
            sims[s].append(V.summarize(V.realize(ops[s]["op"], p, TB, rng), ops[s]))
    R = V.R
    fd = dict(emp_lt=np.concatenate([emp[s]["lost_time"] for s in flights]),
              sim_lt=[np.concatenate([sims[s][r]["lost_time"] for s in flights]) for r in range(R)],
              emp_gr=np.concatenate([emp[s]["good"] for s in flights]),
              sim_gr=[np.concatenate([sims[s][r]["good"] for s in flights]) for r in range(R)])
    lens = np.array([len(emp[s]["f"]) for s in flights], float)
    fd["acf_emp"] = np.nansum([emp[s]["acf"] * len(emp[s]["f"]) for s in flights], 0) / lens.sum()
    fd["acf_sim"] = np.array([np.nansum([np.nan_to_num(sims[s][r]["acf"]) * len(sims[s][r]["f"]) for s in flights], 0) / lens.sum()
                              for r in range(R)])
    allep = pd.read_csv(L.TABLES / "t_channel_episodes.csv")
    allep = allep[allep.scope == V.SCOPE]
    dgrid = np.linspace(0, 800, 161)
    fd["dgrid"] = dgrid
    fd["emp_share"] = np.array([(allep.dist_2d_m >= d).mean() for d in dgrid])
    den = sum(ops[s]["op"].dt[ops[s]["op"].obs].sum() for s in flights)
    fd["time_share"] = np.array([sum(ops[s]["op"].dt[ops[s]["op"].obs & (ops[s]["df"].dist_home_2d_m.values >= d)].sum() for s in flights) / den
                                 for d in dgrid])
    # cross-check against the table written by s63 (pooled_params row)
    tab = pd.read_csv(L.TABLES / "t_channel_validation.csv")
    row = tab[tab.config == "pooled_params"].iloc[0]
    for lag in (1, 2, 3, 5, 10):
        a, b = fd["acf_emp"][lag - 1], row[f"acf{lag}_obs"]
        lo = np.nanquantile(fd["acf_sim"][:, lag - 1], 0.025); hi = np.nanquantile(fd["acf_sim"][:, lag - 1], 0.975)
        if abs(a - b) > 1e-4 or abs(lo - row[f"acf{lag}_sim_q025"]) > 1e-4 or abs(hi - row[f"acf{lag}_sim_q975"]) > 1e-4:
            print(f"INCONSISTENCY acf lag {lag}: recomputed {a:.4f} [{lo:.4f}, {hi:.4f}] vs table {b:.4f} "
                  f"[{row[f'acf{lag}_sim_q025']:.4f}, {row[f'acf{lag}_sim_q975']:.4f}]")
    print(f"n outages measured = {len(fd['emp_lt'])} (table: {row['n_episodes_obs']}); p = {p:.4f}, T_B = {TB:.3f} s")
    return fd, cal, p, TB


def panels_ad(axs, fd):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    for ax, (e, s, lab) in zip(axs[:2], ((fd["emp_lt"], fd["sim_lt"], "Lost time per outage (s)"),
                                          (fd["emp_gr"], fd["sim_gr"], "Loss-free run between outages (s)"))):
        grid = np.geomspace(0.05, max(200, np.max(e) * 1.2 if len(e) else 200), 200)
        lo, hi = V.ecdf_band(s, grid)
        ax.fill_between(grid, lo, hi, step="post", color=SIM, alpha=0.22, lw=0)
        es = np.sort(e)
        ax.step(np.r_[grid[0], es], np.r_[0, np.arange(1, len(es) + 1) / len(es)], where="post", color=MEAS, lw=1.6)
        ax.set_xscale("log"); ax.set_xlabel(lab); ax.set_ylabel("Empirical CDF"); ax.set_ylim(-0.02, 1.05); ax.set_xlim(0.04, 3000)
    lags = np.arange(1, 11)
    axs[2].fill_between(lags, np.nanquantile(fd["acf_sim"], 0.025, 0), np.nanquantile(fd["acf_sim"], 0.975, 0), color=SIM, alpha=0.22, lw=0)
    axs[2].plot(lags, fd["acf_emp"], "o-", color=MEAS, ms=3.5, lw=1.6)
    axs[2].set_xlabel("Lag (1 s intervals)"); axs[2].set_ylabel("Autocorrelation of the\nper-interval loss fraction")
    axs[3].plot(fd["dgrid"], fd["time_share"], color=SIM, lw=1.6)
    axs[3].step(fd["dgrid"], fd["emp_share"], where="post", color=MEAS, lw=1.6)
    axs[3].set_xlabel("Horizontal distance d to the take-off point (m)"); axs[3].set_ylabel("Share at distance ≥ d")
    for ax in axs[:2]:
        ax.set_xlim(0.04, 400)
    return [Line2D([], [], color=MEAS, lw=1.6, label=f"Measured command uplink ({len(fd['emp_lt'])} outages)"),
            Patch(color=SIM, alpha=0.3, label="Calibrated GE, 95 % band of 500 replicates (a–c)"),
            Line2D([], [], color=SIM, lw=1.6, label="Share of observed time, i.e. a stationary GE (d)")]


def panel_cell(ax, cal):
    cell = json.loads((L.TABLES / "t_cell_calibration.json").read_text())["ge"]
    from matplotlib.lines import Line2D
    sm = cal[V.SCOPE]["pooled"]["smm"]
    ax.errorbar(sm["T_B_s"], sm["p_loss"], xerr=[[sm["T_B_s"] - sm["T_B_ci95"][0]], [sm["T_B_ci95"][1] - sm["T_B_s"]]],
                yerr=[[sm["p_loss"] - sm["p_ci95"][0]], [sm["p_ci95"][1] - sm["p_loss"]]], fmt="*", ms=11, color=MEAS, capsize=2, lw=1.0)
    ax.scatter([1.03], [0.15], marker="o", s=34, facecolors="white", edgecolors=MEAS, linewidths=1.1, zorder=3)
    tr = cal["trajectory"]["m20_1"]["smm"]
    ax.scatter([tr["T_B_s"]], [tr["p_loss"]], marker="s", s=30, facecolors="white", edgecolors=MEAS, linewidths=1.1, zorder=3)
    for site, v in cell.items():
        ax.errorbar(v["T_B_s"], v["p_loss"], xerr=[[v["T_B_s"] - v["T_B_s_ci95"][0]], [v["T_B_s_ci95"][1] - v["T_B_s"]]],
                    yerr=[[v["p_loss"] - v["p_loss_ci95"][0]], [v["p_loss_ci95"][1] - v["p_loss"]]], fmt=CELL_SITE[site],
                    ms=5.5 if site != "pooled" else 6.5, color=SIM, mfc=SIM if site == "pooled" else "white", capsize=1.5, lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(3e-3, 20); ax.set_ylim(8e-4, 0.6)
    ax.set_xlabel("Mean bad-state duration T$_B$ (s)"); ax.set_ylabel("Stationary loss probability p")
    h = [Line2D([], [], ls="", marker="*", ms=10, color=MEAS, label="Command uplink, calibrated (95 % CI)"),
         Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec=MEAS, label="Stress: p = 0.15, T$_B$ = 1.03 s"),
         Line2D([], [], ls="", marker="s", ms=5, mfc="white", mec=MEAS, label="Worst measured flight")]
    h += [Line2D([], [], ls="", marker=CELL_SITE[s], ms=5.5, mec=SIM, mfc=SIM if s == "pooled" else "white",
                 label=("Cellular uplink (DUCC), site " + s) if s != "pooled" else "Cellular uplink (DUCC), pooled")
          for s in cell]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.2, labelspacing=0.5)


def main():
    plt = S.setup()
    fd, cal, p, TB = compute()
    fig, axs = plt.subplots(2, 2, figsize=(S.FULL, 5.2))
    axs = axs.ravel()
    hl = panels_ad(axs, fd)
    for i, ax in enumerate(axs):
        S.panel_letter(ax, "abcd"[i])
        ax.texts[-1].set_ha("right"); ax.texts[-1].set_va("bottom"); ax.texts[-1].set_position((-0.01, 1.01))
    fig.tight_layout(h_pad=1.2, w_pad=1.5, rect=(0, 0, 1, 0.93))
    fig.legend(handles=hl, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=7.4, columnspacing=1.2)
    S.save(fig, "fig_channel_validation")
    cell = L.TABLES / "t_cell_calibration.json"
    if "--no-cell" in sys.argv or not cell.exists():
        print("cellular panel not drawn (t_cell_calibration.json missing or --no-cell)")
        return
    if not (S.EVID / "README_C2_cellular.md").exists():
        print("WARNING: README_C2_cellular.md not found - cellular panel is PROVISIONAL (agent C2 still running)")
    fig = plt.figure(figsize=(S.FULL, 7.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.15], hspace=0.62, wspace=0.38, top=0.88)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    hl = panels_ad(axs, fd)
    fig.legend(handles=hl, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.965), fontsize=7.4, columnspacing=1.2)
    e = fig.add_subplot(gs[2, 0])
    panel_cell(e, cal)
    for i, ax in enumerate(axs + [e]):
        S.panel_letter(ax, "abcde"[i])
        ax.texts[-1].set_ha("right"); ax.texts[-1].set_va("bottom"); ax.texts[-1].set_position((-0.01, 1.01))
    S.save(fig, "fig_channel_validation_cell")


if __name__ == "__main__":
    main()
