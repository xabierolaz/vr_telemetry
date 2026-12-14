# -*- coding: utf-8 -*-
"""S61 - Per-interval uplink series and empirical characterization of the measured C2 link (F-14, agent C).

Input : local_data/evidence_20261028/C/{mav,rad,gps,events}_<slug>.csv/json   (from s60)
Output: local_data/evidence_20261028/C/series_<slug>.csv  (one row per ~1 s MAV interval of chan 1)
        tables/t_channel_characterization.csv / .json
        tables/t_channel_detector_sensitivity.csv
        figures/fig_channel_timeseries.pdf/.png
No randomness.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s69_channel_lib as L  # noqa: E402

SCOPES = ("full", "airborne", "trajectory")
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"


def build_series(slug, gap_merge=L.GAP_MERGE, high_min=None):
    ev = json.loads((L.CDIR / f"events_{slug}.json").read_text())
    mav = pd.read_csv(L.CDIR / f"mav_{slug}.csv")
    rad = pd.read_csv(L.CDIR / f"rad_{slug}.csv")
    gps = pd.read_csv(L.CDIR / f"gps_{slug}.csv")
    c1 = mav[mav.chan == 1].sort_values("TimeUS").reset_index(drop=True)
    t = c1.t_unix.values
    n = (np.diff(c1.rxp.values.astype(int)) % 65536).astype(float)
    rxdp_inc = (np.diff(c1.rxdp.values.astype(int)) % 65536).astype(float)
    dt = np.diff(t)
    K = len(n)
    first = int(np.argmax(n > 0)) if (n > 0).any() else K
    connected = np.arange(K) >= first
    if high_min is not None:
        old = L.HIGH_MIN
        L.HIGH_MIN = high_min
    reg = np.array(["N"] * K, dtype=object)
    reg[connected] = L.regimes(n[connected], gap_merge=gap_merge)
    if high_min is not None:
        L.HIGH_MIN = old
    rates = L.regime_rates(n, dt, reg)
    rate = np.array([rates.get(r, np.nan) if r in ("H", "L") else np.nan for r in reg], float)
    m = rate * dt
    burst = n > L.BURST_MASK_FACTOR * np.nan_to_num(m) + 1
    observable = connected & np.isin(reg, ["H", "L"]) & np.isfinite(rate) & ~burst
    tmid = 0.5 * (t[:-1] + t[1:])
    # RAD: last record in (t_start, t_end]; RxErrors increments summed
    rad = rad.sort_values("t_unix")
    ri = np.searchsorted(rad.t_unix.values, t[1:], side="right") - 1
    ok = ri >= 0
    rssi = np.where(ok, rad.RSSI.values[np.clip(ri, 0, None)], np.nan)
    remrssi = np.where(ok, rad.RemRSSI.values[np.clip(ri, 0, None)], np.nan)
    noise = np.where(ok, rad.Noise.values[np.clip(ri, 0, None)], np.nan)
    remnoise = np.where(ok, rad.RemNoise.values[np.clip(ri, 0, None)], np.nan)
    cum_err = np.interp(t, rad.t_unix.values, rad.RxErrors.values.astype(float), left=np.nan)
    d_err = np.diff(cum_err)
    d2 = np.interp(tmid, gps.t_unix.values, gps.dist_home_2d_m.values, left=np.nan, right=np.nan)
    d3 = np.interp(tmid, gps.t_unix.values, gps.dist_home_3d_m.values, left=np.nan, right=np.nan)
    alt = np.interp(tmid, gps.t_unix.values, gps.alt_rel_home_m.values, left=np.nan, right=np.nan)
    tw = ev["trajectory_window_unix"]
    aw = ev["airborne_window_unix"]
    in_traj = (tmid >= tw[0]) & (tmid <= tw[1])
    in_air = (tmid >= aw[0]) & (tmid <= aw[1])
    df = pd.DataFrame(dict(t_start_unix=t[:-1], t_end_unix=t[1:], dt_s=dt, t_rel_traj_s=tmid - tw[0],
                           n_rx=n, rxdp_increment=rxdp_inc, regime=reg, rate_hz=rate, m_expected=m,
                           gcs_connected=connected, burst_masked=burst, observable=observable,
                           in_airborne=in_air, in_trajectory=in_traj,
                           rad_rssi=rssi, rad_remrssi=remrssi, rad_noise=noise, rad_remnoise=remnoise,
                           rad_rxerrors_increment=d_err, dist_home_2d_m=d2, dist_home_3d_m=d3, alt_rel_home_m=alt))
    return df, rates, ev


def scope_mask(df, scope):
    base = df.observable.values.copy()
    if scope == "airborne":
        base &= df.in_airborne.values
    elif scope == "trajectory":
        base &= df.in_trajectory.values
    return base


def run_detector(df, mask):
    return L.detect(df.n_rx.values, df.dt_s.values, np.nan_to_num(df.rate_hz.values), mask)


def characterize(df, scope, slug):
    mask = scope_mask(df, scope)
    det = run_detector(df, mask)
    mo = L.moments(det, df.dt_s.values, mask)
    eps = det["episodes"]
    gr_c, gr_cens = L.good_runs(det, df.dt_s.values, mask)
    f = det["f"][mask]
    ac = L.acf(f, 5)
    flag = det["flag"][mask]
    dist = df.dist_home_2d_m.values[mask]
    rssi = df.rad_rssi.values[mask]
    row = dict(flight=slug, scope=scope, T_scope_s=float(df.dt_s.values[scope_mask_any(df, scope)].sum()),
               T_obs_s=mo["T_obs_s"], frac_obs=mo["T_obs_s"] / max(1e-9, float(df.dt_s.values[scope_mask_any(df, scope)].sum())),
               share_high_regime=float(df.dt_s.values[mask & (df.regime.values == "H")].sum() / max(1e-9, mo["T_obs_s"])),
               rate_H_hz=float(np.nanmean(df.rate_hz.values[mask & (df.regime.values == "H")])) if (mask & (df.regime.values == "H")).any() else np.nan,
               rate_L_hz=float(np.nanmean(df.rate_hz.values[mask & (df.regime.values == "L")])) if (mask & (df.regime.values == "L")).any() else np.nan,
               n_episodes=mo["n_episodes"], lost_pkts=mo["lost_pkts"], expected_pkts=mo["M_expected"],
               p_obs=mo["p_obs"], p_pkts=mo["p_pkts"], lost_time_total_s=mo["lost_time_total_s"], ep_rate_per_100s=mo["ep_rate_per_100s"],
               lost_time_mean_s=mo["mean_lost_time_s"],
               lost_time_median_s=float(np.median([e["lost_time_s"] for e in eps])) if eps else np.nan,
               lost_time_max_s=float(max([e["lost_time_s"] for e in eps])) if eps else np.nan,
               span_mean_s=mo["mean_span_s"], span_max_s=float(max([e["span_s"] for e in eps])) if eps else np.nan,
               good_run_n_complete=int(len(gr_c)), good_run_mean_s=float(gr_c.mean()) if len(gr_c) else np.nan,
               good_run_median_s=float(np.median(gr_c)) if len(gr_c) else np.nan,
               good_run_censored_total_s=float(gr_cens.sum()),
               acf1=ac[0], acf2=ac[1], acf3=ac[2],
               rxdp_increments=int(df.rxdp_increment.values[mask].sum()),
               rad_rxerrors_in_scope=float(np.nansum(df.rad_rxerrors_increment.values[mask])),
               dist_2d_median_m=float(np.nanmedian(dist)), dist_2d_max_m=float(np.nanmax(dist)),
               dist_2d_median_flagged_m=float(np.nanmedian(dist[flag])) if flag.any() else np.nan,
               rssi_median=float(np.nanmedian(rssi)), rssi_median_flagged=float(np.nanmedian(rssi[flag])) if flag.any() else np.nan)
    ok = np.isfinite(dist) & np.isfinite(f)
    if flag.any() and (~flag).any() and ok.sum() > 10:
        row["spearman_f_dist"], row["spearman_f_dist_p"] = stats.spearmanr(f[ok], dist[ok])
        okr = np.isfinite(rssi)
        row["spearman_f_rssi"], row["spearman_f_rssi_p"] = stats.spearmanr(f[okr], rssi[okr])
        row["mwu_dist_flagged_vs_clean_p"] = stats.mannwhitneyu(dist[flag & ok], dist[~flag & ok]).pvalue
    else:
        for k in ("spearman_f_dist", "spearman_f_dist_p", "spearman_f_rssi", "spearman_f_rssi_p", "mwu_dist_flagged_vs_clean_p"):
            row[k] = np.nan
    return row, det, eps


def scope_mask_any(df, scope):
    base = df.gcs_connected.values.copy()
    if scope == "airborne":
        base &= df.in_airborne.values
    elif scope == "trajectory":
        base &= df.in_trajectory.values
    return base


def main():
    rows, ep_rows, all_series = [], [], {}
    rates_all = {}
    for slug in L.FLIGHTS:
        df, rates, ev = build_series(slug)
        rates_all[slug] = rates
        for scope in SCOPES:
            row, det, eps = characterize(df, scope, slug)
            rows.append(row)
            if scope == "full":
                df["flag_full"] = det["flag"]
                df["episode_full"] = det["episode_id"]
                df["loss_frac_full"] = det["f"]
            for i, e in enumerate(eps):
                ep_rows.append(dict(flight=slug, scope=scope, episode=i, t_start_unix=float(df.t_start_unix.values[e["k0"]]),
                                    t_rel_traj_s=float(df.t_rel_traj_s.values[e["k0"]]), regime=df.regime.values[e["k0"]],
                                    lost_pkts=e["lost_pkts"], lost_time_s=e["lost_time_s"], span_s=e["span_s"], n_intervals=e["n_intervals"],
                                    dist_2d_m=float(np.nanmean(df.dist_home_2d_m.values[e["k0"]:e["k1"] + 1])),
                                    rssi=float(np.nanmean(df.rad_rssi.values[e["k0"]:e["k1"] + 1])),
                                    in_airborne=bool(df.in_airborne.values[e["k0"]]), in_trajectory=bool(df.in_trajectory.values[e["k0"]])))
        df.to_csv(L.CDIR / f"series_{slug}.csv", index=False)
        all_series[slug] = df
    # pooled rows (sum over flights, same detector per flight)
    tab = pd.DataFrame(rows)
    for scope in SCOPES:
        s = tab[tab.scope == scope]
        pooled = dict(flight="pooled", scope=scope, T_scope_s=s.T_scope_s.sum(), T_obs_s=s.T_obs_s.sum(),
                      frac_obs=s.T_obs_s.sum() / s.T_scope_s.sum(), n_episodes=int(s.n_episodes.sum()),
                      lost_pkts=s.lost_pkts.sum(), expected_pkts=s.expected_pkts.sum(),
                      p_obs=s.lost_time_total_s.sum() / s.T_obs_s.sum(), p_pkts=s.lost_pkts.sum() / s.expected_pkts.sum(), ep_rate_per_100s=100 * s.n_episodes.sum() / s.T_obs_s.sum())
        e = pd.DataFrame([r for r in ep_rows if r["scope"] == scope])
        if len(e):
            pooled.update(lost_time_mean_s=e.lost_time_s.mean(), lost_time_median_s=e.lost_time_s.median(), lost_time_max_s=e.lost_time_s.max(),
                          span_mean_s=e.span_s.mean(), span_max_s=e.span_s.max())
        rows.append(pooled)
    tab = pd.DataFrame(rows)
    tab.to_csv(L.TABLES / "t_channel_characterization.csv", index=False, float_format="%.6g")
    pd.DataFrame(ep_rows).to_csv(L.TABLES / "t_channel_episodes.csv", index=False, float_format="%.6g")
    (L.TABLES / "t_channel_characterization.json").write_text(json.dumps(dict(
        generated_by="s61_channel_characterize.py",
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=__import__("scipy").__version__),
        detector=dict(HIGH_MIN=L.HIGH_MIN, GAP_MERGE=L.GAP_MERGE, BLOCK_RATE=L.BLOCK_RATE, CAP_LOW=L.CAP_LOW, CAP_HIGH=L.CAP_HIGH,
                      BURST_MASK_FACTOR=L.BURST_MASK_FACTOR, L_MIN=L.L_MIN, L_MIN_H=L.L_MIN_H, theta="min(1.5, 0.5*m_expected)", neighbours=1),
        regime_rates_hz=rates_all,
        inputs_sha256={p.name: L.sha256(p) for p in sorted(L.CDIR.glob("*_*.csv")) if p.name.split("_")[0] in ("mav", "rad", "gps")},
        rows=tab.to_dict(orient="records")), indent=1, default=float))

    # detector sensitivity (airborne scope)
    sens = []
    for gm in (3, 5, 10):
        for hm in (5, 6, 8):
            for lmin in (0.5, 1.0, 2.5, 4.0):
                old = L.L_MIN_H
                L.L_MIN_H = lmin
                tot_L = tot_M = n_ep = 0  # tot_L: lost time (s), tot_M: observed time (s)
                for slug in L.FLIGHTS:
                    df, _, _ = build_series(slug, gap_merge=gm, high_min=hm)
                    mask = scope_mask(df, "airborne")
                    det = run_detector(df, mask)
                    mo = L.moments(det, df.dt_s.values, mask)
                    tot_L += mo["lost_time_total_s"]; tot_M += mo["T_obs_s"]; n_ep += mo["n_episodes"]
                L.L_MIN_H = old
                sens.append(dict(GAP_MERGE=gm, HIGH_MIN=hm, L_MIN_H=lmin, pooled_airborne_p_obs=tot_L / tot_M, n_episodes=n_ep))
    pd.DataFrame(sens).to_csv(L.TABLES / "t_channel_detector_sensitivity.csv", index=False, float_format="%.6g")

    # figure: per flight, two stacked panels (uplink count; distance) - no dual axes
    fig, axes = plt.subplots(4, 2, figsize=(11, 9.5), sharex="col", gridspec_kw=dict(width_ratios=[2.2, 1]))
    for i, slug in enumerate(L.FLIGHTS):
        df = all_series[slug]
        aw = df.in_airborne.values
        t0 = df.t_start_unix.values[aw][0]
        x = df.t_start_unix.values - t0
        sel = aw
        ax = axes[i, 0]
        ax.step(x[sel], df.n_rx.values[sel], where="post", color=BLUE, lw=1.0, label="uplink msgs / interval")
        ax.step(x[sel], df.m_expected.values[sel], where="post", color=GREY, lw=0.8, ls="--", label="expected (regime rate)")
        fl = df.flag_full.values & sel
        for k in np.where(fl)[0]:
            ax.axvspan(x[k], x[k] + df.dt_s.values[k], color=ORANGE, alpha=0.35, lw=0)
        tr = df.in_trajectory.values
        ax.axvspan(x[tr][0], x[tr][-1], color=GREY, alpha=0.10, lw=0)
        ax.set_ylabel(f"{L.FLIGHTS[slug]}\nmsgs/interval", fontsize=8)
        ax.set_ylim(-0.5, 25)
        ax.grid(alpha=0.25, lw=0.5)
        ax2 = axes[i, 1]
        ax2.plot(df.dist_home_2d_m.values[sel], df.rad_rssi.values[sel], ".", ms=3, color=GREY, label="clean interval")
        ax2.plot(df.dist_home_2d_m.values[fl], df.rad_rssi.values[fl], "o", ms=5, color=ORANGE, label="loss interval (chan 1)")
        ax2.set_ylabel("RAD RSSI (0-255)", fontsize=8)
        ax2.grid(alpha=0.25, lw=0.5)
        if i == 0:
            ax.legend(fontsize=7, loc="upper right", ncol=2, frameon=False)
            ax2.legend(fontsize=7, loc="lower left", frameon=False)
    axes[-1, 0].set_xlabel("time since take-off (s); grey band = trajectory/video window; orange = detected uplink loss interval")
    axes[-1, 1].set_xlabel("horizontal distance to Home (m)")
    fig.suptitle("Measured GCS->UAV uplink (ArduPilot MAV chan 1, ~1 s counters) during the four flights", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(L.FIGS / f"fig_channel_timeseries.{ext}", dpi=200)
    print(tab[["flight", "scope", "T_obs_s", "frac_obs", "share_high_regime", "n_episodes", "p_obs", "lost_time_mean_s", "span_mean_s",
               "good_run_mean_s", "acf1", "dist_2d_max_m", "dist_2d_median_flagged_m", "spearman_f_dist", "spearman_f_dist_p"]].to_string())
    print(pd.DataFrame(sens).to_string())


if __name__ == "__main__":
    main()
