# -*- coding: utf-8 -*-
"""S64 - Write per-flight link traces for trace-driven simulation (F-14, agent C), plus a drop-in replacement
for common.TimeGE that replays them (TraceChannel).

Output: local_data/evidence_20261028/C/link_trace_<slug>.csv  (one row per ~1 s ArduPilot MAV interval)
        tables/t_channel_trace_summary.csv
No randomness when writing; TraceChannel uses the caller's rng only to place isolated sub-second losses.

Columns of link_trace_<slug>.csv
  t_start_unix, t_end_unix  interval edges, UTC Unix s (GPS time, same clock as trajectory_*.csv t_unix)
  t_rel_traj_start_s/_end_s same edges relative to the trajectory/video start (trajectory_*.csv t_rel_s = 0)
  in_trajectory, in_airborne, observable
  regime                    H (~11.5 Hz GCS stream), L (~1.1 Hz GCS heartbeat), T (switch), N (GCS not connected)
  probe_rate_hz, n_rx, m_expected   probe packets counted by the autopilot vs expected
  state                     ok | loss | unobservable
  loss_frac                 fraction of the interval estimated in the Bad (lost) state, 0..1
  bad_time_s                loss_frac * dt_s
  episode_id                -1 or loss-episode index (episodes = runs of loss intervals)
  dist_home_2d_m, alt_rel_home_m, rad_rssi, rad_remrssi   context (RAD = the other, SiK-type radio)

Usage of TraceChannel (same interface as common.TimeGE: .lost(times), .bursts(), .p):
    from s64_channel_traces import TraceChannel
    ch = TraceChannel("m20_1rr", rng, clock="unix")            # times in trajectory t_unix
    lost = ch.lost(send_times)                                  # bool mask
    ch = TraceChannel("m20_1rr", rng, clock="traj_rel", shift_s=37.0, wrap=(t0, t1))  # circular shift for MC variety
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s69_channel_lib as L  # noqa: E402


def write_traces():
    summ = []
    for slug in L.FLIGHTS:
        df = pd.read_csv(L.CDIR / f"series_{slug}.csv")
        mask = df.observable.values
        det = L.detect(df.n_rx.values, df.dt_s.values, np.nan_to_num(df.rate_hz.values), mask)
        tw0 = L.meta(slug)["video_window_unix"][0]
        state = np.where(~mask, "unobservable", np.where(det["episode_id"] >= 0, "loss", "ok"))
        out = pd.DataFrame(dict(
            t_start_unix=df.t_start_unix, t_end_unix=df.t_end_unix, dt_s=df.dt_s,
            t_rel_traj_start_s=df.t_start_unix - tw0, t_rel_traj_end_s=df.t_end_unix - tw0,
            in_trajectory=df.in_trajectory, in_airborne=df.in_airborne, observable=mask,
            regime=df.regime, probe_rate_hz=df.rate_hz, n_rx=df.n_rx.astype(int), m_expected=df.m_expected,
            state=state, loss_frac=det["f"], bad_time_s=det["f"] * df.dt_s.values, episode_id=det["episode_id"],
            dist_home_2d_m=df.dist_home_2d_m, alt_rel_home_m=df.alt_rel_home_m, rad_rssi=df.rad_rssi, rad_remrssi=df.rad_remrssi))
        out.to_csv(L.CDIR / f"link_trace_{slug}.csv", index=False, float_format="%.6f")
        for scope, m in (("trajectory", out.in_trajectory.values), ("airborne", out.in_airborne.values)):
            o = out[m]
            ob = o.observable.values
            summ.append(dict(flight=slug, scope=scope, T_s=o.dt_s.sum(), T_observable_s=o.dt_s[ob].sum(),
                             bad_time_s=o.bad_time_s[ob].sum(), bad_share=o.bad_time_s[ob].sum() / o.dt_s[ob].sum(),
                             n_loss_intervals=int((o.state == "loss").sum()), n_episodes=int(o.episode_id[o.episode_id >= 0].nunique()),
                             longest_loss_run_s=float(max([o.dt_s[o.episode_id == e].sum() for e in o.episode_id[o.episode_id >= 0].unique()] or [0]))))
    pd.DataFrame(summ).to_csv(L.TABLES / "t_channel_trace_summary.csv", index=False, float_format="%.6g")
    print(pd.DataFrame(summ).to_string())


class TraceChannel:
    """Replays a measured link trace as a Bad/Good timeline (drop-in for common.TimeGE).

    Within each 'loss' interval a single contiguous Bad sub-interval of length loss_frac*dt is placed:
    glued to the previous/next loss interval of the same episode when there is one (so multi-second
    outages stay contiguous), otherwise at a uniformly random offset drawn from `rng`.
    unobservable: 'ok' (default, treated as loss-free) or a float p -> each unobservable interval is Bad
    with probability p (whole interval). shift_s + wrap=(t0, t1): circular time shift of the trace inside
    [t0, t1] (same clock) to obtain different alignments of the measured losses with the flight.
    """

    def __init__(self, slug, rng, clock="unix", scope="trajectory", shift_s=0.0, wrap=None, unobservable="ok"):
        tr = pd.read_csv(L.CDIR / f"link_trace_{slug}.csv")
        if scope == "trajectory":
            tr = tr[tr.in_trajectory]
        elif scope == "airborne":
            tr = tr[tr.in_airborne]
        a = tr.t_start_unix.values if clock == "unix" else tr.t_rel_traj_start_s.values
        b = tr.t_end_unix.values if clock == "unix" else tr.t_rel_traj_end_s.values
        f = tr.loss_frac.values
        ep = tr.episode_id.values
        st = tr.state.values
        bad = []
        for k in range(len(tr)):
            if st[k] == "unobservable" and unobservable != "ok":
                if rng.random() < float(unobservable):
                    bad.append((a[k], b[k]))
                continue
            if f[k] <= 0:
                continue
            w = f[k] * (b[k] - a[k])
            prev_same = k > 0 and ep[k - 1] == ep[k] and ep[k] >= 0
            next_same = k + 1 < len(tr) and ep[k + 1] == ep[k] and ep[k] >= 0
            if prev_same:
                s = a[k]
            elif next_same:
                s = b[k] - w
            else:
                s = a[k] + rng.random() * (b[k] - a[k] - w)
            bad.append((s, s + w))
        bad = np.array(bad, float).reshape(-1, 2)
        if shift_s and wrap is not None:
            t0, t1 = wrap
            span = t1 - t0
            sh = []
            for s, e in bad:
                s2, e2 = (s - t0 + shift_s) % span + t0, (e - t0 + shift_s) % span + t0
                if e2 >= s2:
                    sh.append((s2, e2))
                else:
                    sh += [(s2, t1), (t0, e2)]
            bad = np.array(sorted(sh), float).reshape(-1, 2)
        self._bad = bad
        T = (b - a).sum()
        self.p = float((bad[:, 1] - bad[:, 0]).sum() / T) if len(bad) else 0.0

    def lost(self, times):
        times = np.asarray(times, float)
        if len(self._bad) == 0:
            return np.zeros(times.shape, bool)
        i = np.searchsorted(self._bad[:, 0], times, side="right") - 1
        ok = i >= 0
        out = np.zeros(times.shape, bool)
        out[ok] = times[ok] < self._bad[i[ok], 1]
        return out

    def bursts(self):
        return [tuple(x) for x in self._bad]


if __name__ == "__main__":
    write_traces()
    # self-check: replaying the trace on a 20 Hz stream gives the trace's Bad-time share
    rng = np.random.default_rng(64064)
    for slug in L.FLIGHTS:
        m = L.meta(slug)["video_window_unix"]
        ch = TraceChannel(slug, rng, clock="unix")
        t = np.arange(m[0], m[1], 0.05)
        print(f"{slug}: trace Bad share {ch.p:.4f}; 20 Hz pose stream loss {ch.lost(t).mean():.4f}; bursts {len(ch.bursts())}")
