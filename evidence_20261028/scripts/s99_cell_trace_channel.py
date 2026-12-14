# -*- coding: utf-8 -*-
"""S99 - "Cellular trace" channel condition from DUCC (agent C2): CellTraceChannel, pre-drawn realizations, figures.

CellTraceChannel is a drop-in replacement for common.TimeGE (same interface: .lost(times) -> bool array,
.bursts() -> list of (start, end) Bad intervals, .p = Bad-time share of the window). It replays a randomly chosen
window of a measured DUCC LTE uplink trace (airborne, observable rows, one flight x link, one contiguous stretch),
of the same duration as the simulated flight window, mapped onto [t0, t1) of the caller's clock.

Within a dataset row (~0.5 s, sent_r datagrams, lost_r lost) the measured losses are turned into Bad intervals:
  placement="slots" (default): the row is divided into sent_r equal slots (one per probe datagram, ~11.6 ms) and
      lost_r distinct slots, drawn uniformly with `rng`, are Bad; adjacent Bad slots merge. A 86 Hz stream sent
      through the channel reproduces the row loss counts exactly; any slower stream sees loss probability
      lost_r / sent_r inside the row. Sub-row ordering is not observed in the data (0.5-s grain) and is random.
  placement="contiguous": one Bad block of lost_r slots per row at a random offset; glued to the row start/end
      when the previous/next row is completely lost (so multi-row outages stay contiguous).
  owl_deadline_s (default None): optionally also mark as Bad every row whose mean one-way delay exceeds the
      deadline (late = lost for a real-time consumer). Off by default; the calibration uses datagram loss only.

Two ways to obtain a channel (both reproducible):
  1) CellTraceChannel(t0, t1, rng, source="pooled"|"A"|"B"|"C")    -> draws the window with rng
  2) CellTraceChannel.from_realization(flight, replicate, t0, source="pooled"|"C")
         -> loads the pre-drawn realization written by this script (bursts relative to the window start), so the
            twin (T4) and video (V3) agents use IDENTICAL channels without touching the DUCC data.
     seed_of(flight, replicate, source) = 99000 + 10000*source_index + 1000*flight_index + replicate
     (flight index in common.FLIGHT_ORDER; source index: pooled 0, A 1, B 2, C 3); window duration =
     video_window_unix of reproducibility/flights/trajectory_<slug>.meta.json.

Outputs: local_data/evidence_20261028/C2/cell_trace_bank.npz (stretches), cell_realizations_index.csv,
         cell_realizations_bursts.csv.gz; tables/t_cell_trace_realizations_summary.csv;
         figures/fig_cell_plane.pdf/.png, figures/fig_cell_validation.pdf/.png
Usage: PY s99_cell_trace_channel.py [bank] [realize] [figs]   (default: all; no multiprocessing)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s69_channel_lib as L  # noqa: E402

C2DIR = L.PAPER / "local_data" / "evidence_20261028" / "C2"
BANK = C2DIR / "cell_trace_bank.npz"
REAL_IDX = C2DIR / "cell_realizations_index.csv"
REAL_BURSTS = C2DIR / "cell_realizations_bursts.csv.gz"
SOURCES = ("pooled", "A", "B", "C")
FLIGHT_ORDER = ["M_20_1RR", "M_20_1R", "M_20_1", "M_1_LiDAR+RGB"]
SLUG = {v: k for k, v in L.FLIGHTS.items()}
R_REAL = {"pooled": 500, "C": 200}
MIN_STRETCH_S = 30.0


def seed_of(flight: str, replicate: int, source: str = "pooled") -> int:
    return 99000 + 10000 * SOURCES.index(source) + 1000 * FLIGHT_ORDER.index(flight) + int(replicate)


def flight_window(flight: str):
    w = L.meta(SLUG[flight])["video_window_unix"]
    return float(w[0]), float(w[1])


# ----------------------------------------------------------------------------------------------
# Trace bank
# ----------------------------------------------------------------------------------------------
def build_bank():
    from s97_cell_characterize import load_index, load_series
    idx = load_index()
    st = []
    arrs = dict(t=[], dt=[], sent=[], lost=[], owl=[])
    for _, r in idx.iterrows():
        s, m = load_series(r.flight, r.link)
        mm = np.r_[False, m, False].astype(int)
        d = np.diff(mm)
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            dur = float(s.dt_s.values[a:b].sum())
            if dur < MIN_STRETCH_S:
                continue
            st.append(dict(flight=r.flight, link=r.link, site=r.site, row0=int(a), n_rows=int(b - a), dur_s=dur,
                           off=int(sum(len(x) for x in arrs["t"]))))
            arrs["t"].append(s.t_unix.values[a:b] - s.t_unix.values[a])
            arrs["dt"].append(s.dt_s.values[a:b]); arrs["sent"].append(s.sent.values[a:b])
            arrs["lost"].append(s.lost.values[a:b]); arrs["owl"].append(s.owl_s.values[a:b])
    meta = pd.DataFrame(st)
    np.savez_compressed(BANK, **{k: np.concatenate(v) for k, v in arrs.items()},
                        meta=meta.to_json(orient="records"))
    print(f"bank: {len(meta)} stretches, {meta.dur_s.sum():.0f} s, sites {meta.groupby('site').dur_s.sum().round(0).to_dict()}")


_BANK = None


def _bank():
    global _BANK
    if _BANK is None:
        z = np.load(BANK, allow_pickle=False)
        _BANK = dict(t=z["t"], dt=z["dt"], sent=z["sent"].astype(int), lost=z["lost"].astype(int), owl=z["owl"],
                     meta=pd.DataFrame(json.loads(str(z["meta"]))))
    return _BANK


# ----------------------------------------------------------------------------------------------
# Channel
# ----------------------------------------------------------------------------------------------
class CellTraceChannel:
    """Replays a window of a measured DUCC LTE uplink trace (drop-in for common.TimeGE)."""

    def __init__(self, t0, t1, rng, source="pooled", placement="slots", owl_deadline_s=None, _bad=None, _info=None):
        self.t0, self.t1 = float(t0), float(t1)
        if _bad is not None:
            self._bad = np.asarray(_bad, float).reshape(-1, 2)
            self.info = _info or {}
        else:
            self._bad, self.info = self._draw(rng, source, placement, owl_deadline_s)
        span = self.t1 - self.t0
        self.p = float((self._bad[:, 1] - self._bad[:, 0]).sum() / span) if len(self._bad) and span > 0 else 0.0

    def _draw(self, rng, source, placement, owl_deadline_s):
        B = _bank()
        meta = B["meta"]
        D = self.t1 - self.t0
        cand = meta if source == "pooled" else meta[meta.site == source]
        room = (cand.dur_s - D).clip(lower=0).values
        if room.sum() <= 0:
            raise ValueError(f"no DUCC stretch of source {source} is longer than {D:.1f} s")
        k = int(rng.choice(len(cand), p=room / room.sum()))
        st = cand.iloc[k]
        a = int(st.off); b = a + int(st.n_rows)
        t, dt, n, lo, owl = B["t"][a:b], B["dt"][a:b], B["sent"][a:b], B["lost"][a:b], B["owl"][a:b]
        u0 = float(rng.random() * (st.dur_s - D))
        sel = np.where((t + dt > u0) & (t < u0 + D))[0]
        bad = []
        full = (lo >= n) & (n > 0)
        for i in sel:
            ts = self.t0 + (t[i] - u0)
            if owl_deadline_s is not None and np.isfinite(owl[i]) and owl[i] > owl_deadline_s:
                bad.append((ts, ts + dt[i]))
                continue
            if lo[i] <= 0 or n[i] <= 0:
                continue
            w = dt[i] / n[i]
            kk = int(min(lo[i], n[i]))
            if placement == "slots":
                js = np.sort(rng.choice(n[i], kk, replace=False))
                bad += [(ts + j * w, ts + (j + 1) * w) for j in js]
            else:
                if i > 0 and full[i - 1]:
                    s0 = ts
                elif i + 1 < len(t) and full[i + 1]:
                    s0 = ts + dt[i] - kk * w
                else:
                    s0 = ts + rng.integers(0, n[i] - kk + 1) * w
                bad.append((s0, s0 + kk * w))
        bad = np.array(sorted(bad), float).reshape(-1, 2)
        bad[:, 0] = np.clip(bad[:, 0], self.t0, self.t1); bad[:, 1] = np.clip(bad[:, 1], self.t0, self.t1)
        bad = bad[bad[:, 1] > bad[:, 0]]
        # merge touching intervals
        if len(bad):
            out = [list(bad[0])]
            for s, e in bad[1:]:
                if s <= out[-1][1] + 1e-9:
                    out[-1][1] = max(out[-1][1], e)
                else:
                    out.append([s, e])
            bad = np.array(out)
        info = dict(source=source, src_flight=st.flight, src_link=st.link, src_site=st.site,
                    src_offset_s=u0, duration_s=D, placement=placement, owl_deadline_s=owl_deadline_s,
                    src_rows=int(len(sel)), src_sent=int(n[sel].sum()), src_lost=int(lo[sel].sum()))
        return bad, info

    @classmethod
    def from_realization(cls, flight, replicate, t0, source="pooled"):
        idx = _real_index()
        r = idx[(idx.flight == flight) & (idx.replicate == replicate) & (idx.source == source)]
        if len(r) != 1:
            raise KeyError((flight, replicate, source))
        r = r.iloc[0]
        b = _real_bursts()
        g = b[(b.flight == flight) & (b.replicate == replicate) & (b.source == source)]
        bad = np.c_[g.bad_start_rel_s.values + t0, g.bad_end_rel_s.values + t0]
        return cls(t0, t0 + r.duration_s, None, _bad=bad, _info=r.to_dict())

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


_RI, _RB = None, None


def _real_index():
    global _RI
    if _RI is None:
        _RI = pd.read_csv(REAL_IDX)
    return _RI


def _real_bursts():
    global _RB
    if _RB is None:
        _RB = pd.read_csv(REAL_BURSTS)
    return _RB


# ----------------------------------------------------------------------------------------------
# Realizations
# ----------------------------------------------------------------------------------------------
def realize():
    rows, bursts = [], []
    for source, R in R_REAL.items():
        for fl in FLIGHT_ORDER:
            w0, w1 = flight_window(fl)
            for r in range(R):
                sd = seed_of(fl, r, source)
                ch = CellTraceChannel(0.0, w1 - w0, np.random.default_rng(sd), source=source)
                bl = np.array(ch.bursts()).reshape(-1, 2)
                rows.append(dict(flight=fl, replicate=r, source=source, seed=sd, duration_s=w1 - w0, p_bad_time=ch.p,
                                 n_bursts=len(bl), max_burst_s=float((bl[:, 1] - bl[:, 0]).max()) if len(bl) else 0.0,
                                 **{k: v for k, v in ch.info.items() if k not in ("source", "duration_s")}))
                for s, e in bl:
                    bursts.append((fl, r, source, s, e))
    idx = pd.DataFrame(rows)
    idx.to_csv(REAL_IDX, index=False, float_format="%.9g")
    pd.DataFrame(bursts, columns=["flight", "replicate", "source", "bad_start_rel_s", "bad_end_rel_s"]).to_csv(
        REAL_BURSTS, index=False, float_format="%.6f")
    summ = idx.groupby(["source", "flight"]).agg(R=("replicate", "size"), duration_s=("duration_s", "first"),
                                                 p_mean=("p_bad_time", "mean"), p_median=("p_bad_time", "median"),
                                                 p_q95=("p_bad_time", lambda x: np.quantile(x, .95)), p_max=("p_bad_time", "max"),
                                                 share_windows_lossfree=("n_bursts", lambda x: float((x == 0).mean())),
                                                 bursts_mean=("n_bursts", "mean"), max_burst_s=("max_burst_s", "max"),
                                                 distinct_src_flight_links=("src_flight", "nunique")).reset_index()
    summ.to_csv(L.TABLES / "t_cell_trace_realizations_summary.csv", index=False, float_format="%.6g")
    print(summ.to_string())
    # self-check: 86 Hz probe through a re-loaded realization reproduces the source row loss; 20 Hz pose ~ p
    global _RI, _RB
    _RI, _RB = None, None
    chk = []
    for fl in FLIGHT_ORDER:
        w0, w1 = flight_window(fl)
        for r in range(50):
            ch = CellTraceChannel.from_realization(fl, r, w0, "pooled")
            info = ch.info
            pose = ch.lost(np.arange(w0, w1, 0.05)).mean()
            chk.append((info["src_lost"] / max(1, info["src_sent"]), ch.p, pose))
    c = np.array(chk)
    print(f"self-check (200 windows): mean source datagram loss {c[:, 0].mean():.5f}; mean Bad-time share {c[:, 1].mean():.5f}; "
          f"mean 20 Hz pose loss {c[:, 2].mean():.5f}")


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
BLUE, ORANGE, GREY, AQUA, PURPLE = "#2a78d6", "#eb6834", "#8a8984", "#1baf7a", "#8b5cf6"


def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cal = json.loads((L.TABLES / "t_cell_calibration.json").read_text())
    ccal = json.loads((L.TABLES / "t_channel_calibration.json").read_text())["airborne"]
    # ---------------- plane (p, T_B) ----------------
    fig, a = plt.subplots(figsize=(6.4, 4.6))
    for p in (0.05, 0.15, 0.30):
        for lb in (1, 5, 15):
            a.plot(lb * L.T_SLOT_AUTHORS, p, "s", color=GREY, ms=7, mfc="none", mew=1.4)
    a.plot([], [], "s", color=GREY, mfc="none", mew=1.4, label="stress grid (p, T_B = L_B x 0.206 s)")
    a.plot(3.96, 0.246, "D", color=GREY, ms=6, label="worst C2 flight (M_20_1, trajectory)")
    sm = ccal["pooled"]["smm"]
    a.errorbar(sm["T_B_s"], sm["p_loss"], xerr=[[sm["T_B_s"] - sm["T_B_ci95"][0]], [sm["T_B_ci95"][1] - sm["T_B_s"]]],
               yerr=[[sm["p_loss"] - sm["p_ci95"][0]], [sm["p_ci95"][1] - sm["p_loss"]]], fmt="*", color=ORANGE, ms=13,
               capsize=3, lw=1.4, label="Ccal: C2 uplink, own flights (p=0.058, T_B=2.39 s)")
    g = cal["ge"]["pooled"]
    a.errorbar(g["T_B_s"], g["p_loss"], xerr=[[g["T_B_s"] - g["T_B_s_ci95"][0]], [g["T_B_s_ci95"][1] - g["T_B_s"]]],
               yerr=[[g["p_loss"] - g["p_loss_ci95"][0]], [g["p_loss_ci95"][1] - g["p_loss"]]], fmt="*", color=BLUE, ms=13,
               capsize=3, lw=1.4, label=f"DUCC LTE uplink, pooled GE (p={100 * g['p_loss']:.2f} %, T_B={1e3 * g['T_B_s']:.0f} ms)")
    for sc, mk in (("A", "o"), ("B", "^"), ("C", "v")):
        d = cal["ge"][sc]
        a.plot(d["T_B_s"], d["p_loss"], mk, color=BLUE, ms=6, mfc="white", mew=1.4, label=f"DUCC site {sc} (GE)")
    q = cal["ge_pg"]["pooled"]
    a.plot(q["T_B_s"], q["pi_B"], "P", color=PURPLE, ms=8,
           label=f"DUCC GE+p_G: Bad part (pi_B={100 * q['pi_B']:.2f} %, T_B={1e3 * q['T_B_s']:.0f} ms) + p_G={100 * q['p_G']:.3f} %")
    for val, ls, lab in ((0.0056, "--", "Chintareddy et al.: LTE 0.56 % (T_B not reported)"),
                         (0.0069, ":", "Chintareddy et al.: Starlink 0.69 % (T_B not reported)")):
        a.axhline(val, color=AQUA, ls=ls, lw=1.3, label=lab)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(3e-3, 60); a.set_ylim(5e-4, 0.6)
    a.set_xlabel("mean Bad-state duration T_B (s)"); a.set_ylabel("stationary loss probability p")
    a.grid(alpha=0.25, lw=0.5, which="both")
    a.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(L.FIGS / f"fig_cell_plane.{ext}", dpi=200)
    plt.close(fig)

    # ---------------- validation (pooled DUCC, GE and GE+p_G bands) ----------------
    f = C2DIR / "validation_figdata.npz"
    if not f.exists():
        print("validation_figdata.npz missing: run s98 validate first")
        return
    from s63_channel_validate import ecdf_band
    z = np.load(f, allow_pickle=True)  # written by s98 (own intermediate)
    val = pd.read_csv(L.TABLES / "t_cell_validation.csv")
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.4))
    specs = (("per", "loss-period length (rows of 0.5 s)", np.arange(1.0, 120.0, 1.0)),
             ("good", "loss-free run between loss periods (s)", np.geomspace(0.4, 2000, 200)),
             ("lpr", "lost datagrams per lossy row", np.arange(1.0, 47.0, 1.0)))
    for a, (k, lab, grid) in zip(ax[:3], specs):
        for model, col, nm in (("ge", BLUE, "GE"), ("ge_pg", PURPLE, "GE+p_G")):
            sims = list(z[f"{model}__s_{k}"])
            lo, hi = ecdf_band(sims[:200], grid)
            a.fill_between(grid, lo, hi, step="post", color=col, alpha=0.30, lw=0)
            med = np.median([np.searchsorted(np.sort(np.asarray(x, float)), grid, side="right") / len(x) for x in sims[:200] if len(x)], 0)
            a.step(grid, med, where="post", color=col, lw=1.2, ls="--", label=f"{nm}: median and 95 % band (TimeGE)")
        e = np.sort(np.asarray(z[f"ge__e_{k}"], float))
        a.step(np.r_[grid[0], e], np.r_[0, np.arange(1, len(e) + 1) / len(e)], where="post", color=ORANGE, lw=2, label=f"measured (n={len(e)})")
        a.set_xscale("log"); a.set_xlabel(lab, fontsize=8); a.set_ylabel("ECDF", fontsize=8); a.grid(alpha=0.25, lw=0.5)
    ax[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    lags = [1, 2, 3, 5, 10, 60]
    for model, col, nm in (("ge", BLUE, "GE"), ("ge_pg", PURPLE, "GE+p_G")):
        S = np.asarray(z[f"{model}__s_acf"], float)
        ax[3].fill_between(range(len(lags)), np.nanquantile(S, .025, 0), np.nanquantile(S, .975, 0), color=col, alpha=0.22, lw=0, label=f"{nm} 95 % band")
    ax[3].plot(range(len(lags)), np.asarray(z["ge__e_acf"], float), "o-", color=ORANGE, ms=4, lw=2, label="measured")
    ax[3].set_xticks(range(len(lags))); ax[3].set_xticklabels([str(x) for x in lags])
    ax[3].set_xlabel("lag (rows of 0.5 s)", fontsize=8); ax[3].set_ylabel("ACF of per-row loss fraction", fontsize=8)
    ax[3].grid(alpha=0.25, lw=0.5); ax[3].legend(fontsize=6.5, frameon=False)
    r = val[(val.model == "ge") & (val.params_from == "pooled") & (val.scope == "pooled")].iloc[0]
    fig.suptitle(f"DUCC LTE uplink (69 flight-links, {82291 / 3600:.1f} h airborne) vs calibrated GE "
                 f"(p={100 * r.pi_or_p:.2f} %, T_B={1e3 * r.T_B_s:.0f} ms) and GE+p_G; R=500 TimeGE replicates, 0.5-s observation operator", fontsize=8.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(L.FIGS / f"fig_cell_validation.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["bank", "realize", "figs"]
    if "bank" in steps:
        build_bank()
    if "realize" in steps:
        realize()
    if "figs" in steps:
        figs()
