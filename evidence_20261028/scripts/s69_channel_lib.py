# -*- coding: utf-8 -*-
"""S69 - shared library for the channel V&V scripts s60-s65 (finding F-14, agent C).

Read-only with respect to the paper package. Defines:
  * flight <-> DataFlash log mapping (taken from reproducibility/flights/trajectory_*.meta.json),
  * GPS-week -> Unix time conversion,
  * the OBSERVATION OPERATOR that turns the 1-Hz ArduPilot MAV counters of the GCS uplink
    (chan 1) into loss episodes. The same operator is applied to the real counters and to the
    simulated counters (TimeGE / fast GE generator), so that the 1-s grain biases cancel.
  * a fast vectorised continuous-time GE generator (same law as common.TimeGE) used only for the
    SMM grid search; validation uses common.TimeGE itself.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[2]
EVID = PAPER / "evidence_20261028"
TABLES = EVID / "tables"
FIGS = EVID / "figures"
FLIGHTS_DIR = PAPER / "reproducibility" / "flights"
CDIR = PAPER / "local_data" / "evidence_20261028" / "C"
CDIR.mkdir(parents=True, exist_ok=True)

# slug -> (paper flight id, trajectory meta)
FLIGHTS = {
    "m20_1rr": "M_20_1RR",
    "m20_1r": "M_20_1R",
    "m20_1": "M_20_1",
    "m1_lidar_rgb": "M_1_LiDAR+RGB",
}
GPS_EPOCH_UNIX = 315964800.0
LEAP_S = 18.0          # GPS-UTC offset valid since 2017-01-01 (no leap second announced up to 2026)
T_SLOT_AUTHORS = 0.2057  # s per "packet" in the authors' L_B -> T_B conversion (T_B = L_B * 0.2057 s)

# Observation-operator constants (fixed BEFORE looking at loss episodes; sensitivity in s61)
HIGH_MIN = 6           # an interval with n >= HIGH_MIN uplink messages belongs to the ~11.5 Hz regime
GAP_MERGE = 5          # runs of <= GAP_MERGE low-count intervals inside the high regime stay "high" (outage)
BLOCK_RATE = 20        # block length (intervals) for the robust per-regime rate estimate
CAP_LOW, CAP_HIGH = 3, 16
BURST_MASK_FACTOR = 1.6  # n > 1.6*m + 1 -> GCS command burst, interval unobservable
L_MIN = 0.5            # minimum net deficit (packets) for a flagged run to count as a loss episode (~1 Hz regime)
L_MIN_H = 2.5          # same in the ~11.5 Hz regime: above the largest 1-interval jitter deficit seen ON THE GROUND
                       # (GCS connected, <5 m from Home, RSSI 206: 2.04 packets); see README_C_channel.md


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def meta(slug: str) -> dict:
    return json.loads((FLIGHTS_DIR / f"trajectory_{slug}.meta.json").read_text())


def gps_to_unix(gwk, gms):
    return GPS_EPOCH_UNIX + np.asarray(gwk, float) * 604800.0 + np.asarray(gms, float) / 1000.0 - LEAP_S


# ----------------------------------------------------------------------------------------------
# Observation operator
# ----------------------------------------------------------------------------------------------
def regimes(n: np.ndarray, gap_merge: int = GAP_MERGE) -> np.ndarray:
    """Return array of 'H' (high ~11.5 Hz stream), 'L' (low ~1 Hz stream), 'T' (transition)."""
    hi = n >= HIGH_MIN
    reg = np.where(hi, "H", "L").astype(object)
    idx = np.where(hi)[0]
    # merge short low gaps between high intervals
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap_merge + 1:
            reg[a + 1:b] = "H"
    # first/last interval of each high segment = transition (stream switched on/off mid-interval)
    isH = reg == "H"
    starts = np.where(isH & ~np.r_[False, isH[:-1]])[0]
    ends = np.where(isH & ~np.r_[isH[1:], False])[0]
    reg[starts] = "T"
    reg[ends] = "T"
    return reg


def regime_rates(n, dt, reg):
    """Robust long-run rate per regime: median over BLOCK_RATE-interval blocks of sum(min(n,cap))/sum(dt)."""
    out = {}
    for r, cap in (("H", CAP_HIGH), ("L", CAP_LOW)):
        m = reg == r
        if m.sum() < 5:
            out[r] = np.nan
            continue
        nn = np.minimum(n[m], cap).astype(float)
        dd = dt[m]
        k = len(nn) // BLOCK_RATE
        if k >= 3:
            rates = [nn[i * BLOCK_RATE:(i + 1) * BLOCK_RATE].sum() / dd[i * BLOCK_RATE:(i + 1) * BLOCK_RATE].sum() for i in range(k)]
            out[r] = float(np.median(rates))
        else:
            out[r] = float(nn.sum() / dd.sum())
    return out


def detect(n, dt, rate, observable):
    """Apply the episode detector.

    n: received counts per interval; dt: interval lengths (s); rate: expected rate per interval (Hz);
    observable: bool mask (False -> excluded). Contiguous observable stretches are processed
    independently. Returns dict with per-interval arrays and an episode list.
    """
    n = np.asarray(n, float); dt = np.asarray(dt, float); rate = np.asarray(rate, float)
    m = rate * dt
    d = m - n
    theta = np.minimum(1.5, 0.5 * m)
    flag = observable & (d >= theta)
    K = len(n)
    episode_id = np.full(K, -1)
    f = np.zeros(K)
    eps = []
    k = 0
    while k < K:
        if not flag[k]:
            k += 1
            continue
        s = k
        while k + 1 < K and flag[k + 1]:
            k += 1
        e = k
        lo = s - 1 if s - 1 >= 0 and observable[s - 1] else s
        hi = e + 1 if e + 1 < K and observable[e + 1] else e
        L = float(max(0.0, d[lo:hi + 1].sum()))
        r_ep = float(np.mean(rate[s:e + 1]))
        if L >= (L_MIN_H if r_ep >= HIGH_MIN else L_MIN):
            eid = len(eps)
            episode_id[s:e + 1] = eid
            f[s:e + 1] = np.clip(d[s:e + 1] / m[s:e + 1], 0, 1)
            eps.append(dict(k0=s, k1=e, lost_pkts=L, lost_time_s=L / r_ep, span_s=float(dt[s:e + 1].sum()),
                            n_intervals=e - s + 1, rate=r_ep))
        else:
            flag[s:e + 1] = False
        k = e + 1
    return dict(m=m, d=d, flag=flag & (episode_id >= 0), episode_id=episode_id, f=f, episodes=eps)


def good_runs(det, dt, observable):
    """Durations (s) of loss-free stretches between consecutive episodes inside contiguous observable
    stretches. Returns (complete, censored)."""
    K = len(dt)
    complete, censored = [], []
    k = 0
    while k < K:
        if not observable[k]:
            k += 1
            continue
        s = k
        while k + 1 < K and observable[k + 1]:
            k += 1
        e = k
        # inside [s, e]
        run, started_after_episode = 0.0, False
        for j in range(s, e + 1):
            if det["episode_id"][j] >= 0:
                if run > 0:
                    (complete if started_after_episode else censored).append(run)
                run = 0.0
                started_after_episode = True
            else:
                run += dt[j]
        if run > 0:
            censored.append(run)
        k = e + 1
    return np.array(complete), np.array(censored)


def moments(det, dt, observable):
    obs = observable
    T = float(dt[obs].sum())
    M = float(det["m"][obs].sum())
    eps = det["episodes"]
    L = float(sum(e["lost_pkts"] for e in eps))
    LT = float(sum(e["lost_time_s"] for e in eps))
    # p_obs is TIME-weighted (lost time / observed time): the GE p is the fraction of time in Bad, and the
    # probe rate differs between regimes (~11.5 Hz vs ~1.1 Hz), so a packet-weighted ratio would over-weight
    # the high-rate flights when pooling. p_pkts is kept for reference.
    return dict(p_obs=LT / T if T > 0 else np.nan, p_pkts=L / M if M > 0 else np.nan, lost_time_total_s=LT,
                ep_rate_per_100s=100.0 * len(eps) / T if T > 0 else np.nan,
                mean_lost_time_s=float(np.mean([e["lost_time_s"] for e in eps])) if eps else 0.0,
                mean_span_s=float(np.mean([e["span_s"] for e in eps])) if eps else 0.0,
                n_episodes=len(eps), T_obs_s=T, M_expected=M, lost_pkts=L)


def acf(x, nlags=10):
    x = np.asarray(x, float)
    x = x - x.mean()
    v = (x * x).sum()
    if v <= 0:
        return np.full(nlags, np.nan)
    return np.array([(x[:-k] * x[k:]).sum() / v for k in range(1, nlags + 1)])


# ----------------------------------------------------------------------------------------------
# Simulation of the observation operator
# ----------------------------------------------------------------------------------------------
def fast_ge(t0, t1, p, TB, rng):
    """Same law as common.TimeGE (stationary start, Exp sojourns, Bad mean TB, Good mean TB(1-p)/p).
    Returns (edges, bad) arrays."""
    if p <= 0:
        return np.array([t0, t1]), np.array([False])
    TG = TB * (1 - p) / p
    state = rng.random() < p
    span = t1 - t0
    n_est = int(2 * span / (TB + TG) + 50)
    while True:
        k = np.arange(n_est)
        st = (k % 2 == 0) == state  # alternating starting at `state`
        means = np.where(st, TB, TG)
        dur = rng.exponential(means)
        cum = np.cumsum(dur)
        if cum[-1] >= span:
            break
        n_est *= 2
    last = int(np.searchsorted(cum, span)) + 1
    edges = np.r_[t0, t0 + np.minimum(cum[:last], span)]
    return edges, st[:last]


def lost_at(edges, bad, times):
    idx = np.searchsorted(edges, times, side="right") - 1
    idx = np.clip(idx, 0, len(bad) - 1)
    return bad[idx]


class GridOperator:
    """Pre-computes the interval grid / regime segments of one flight-scope so that a GE realization can
    be pushed through the observation operator quickly."""

    def __init__(self, t_edges, rate, observable):
        self.t_edges = np.asarray(t_edges, float)   # K+1 edges
        self.dt = np.diff(self.t_edges)
        self.rate = np.asarray(rate, float)
        self.obs = np.asarray(observable, bool)
        K = len(self.dt)
        # contiguous segments with constant finite rate
        segs = []
        k = 0
        while k < K:
            r = self.rate[k]
            s = k
            while k + 1 < K and (self.rate[k + 1] == r or (np.isnan(r) and np.isnan(self.rate[k + 1]))):
                k += 1
            if np.isfinite(r) and r > 0:
                segs.append((s, k, r))
            k += 1
        self.segs = segs

    def simulate_counts(self, edges, bad, rng):
        n = np.zeros(len(self.dt))
        for s, e, r in self.segs:
            a, b = self.t_edges[s], self.t_edges[e + 1]
            ph = rng.random() / r
            times = np.arange(a + ph, b, 1.0 / r)
            ok = ~lost_at(edges, bad, times)
            k = np.searchsorted(self.t_edges, times[ok], side="right") - 1
            n += np.bincount(k, minlength=len(self.dt))[:len(self.dt)]
        return n

    def simulate(self, p, TB, rng, ge=None):
        if ge is None:
            edges, bad = fast_ge(self.t_edges[0], self.t_edges[-1], p, TB, rng)
        else:
            edges, bad = ge
        n = self.simulate_counts(edges, bad, rng)
        det = detect(n, self.dt, np.nan_to_num(self.rate), self.obs)
        return det, n
