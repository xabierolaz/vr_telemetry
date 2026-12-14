# -*- coding: utf-8 -*-
"""S97 - Characterise the DUCC cellular uplink loss series (agent C2, 28-10-2026).

Input: local_data/evidence_20261028/C2/series_<flight>__<link>.csv.gz (s96). Scope: rows that are airborne
(flightStatus == 2 and relative altitude > 2 m) and observable (Server counters present). Unit of observation:
one dataset row (~0.5 s, k ~ 5 iperf reports of 0.1 s, ~43 datagrams of 1448 B at ~86 datagrams/s).

Per flight x link, per site and pooled:
  * p = lost / sent datagrams; share of rows with >= 1 loss;
  * loss periods = maximal runs of consecutive rows with >= 1 loss: duration (s), datagrams lost, peak row loss;
  * loss-free (good) runs between loss periods (complete runs only; censored at both ends excluded), s;
  * ACF of the per-row loss fraction, lags 1..10 rows (0.5..5 s) and 20, 60, 120 rows (10, 30, 60 s);
  * loss vs LTE RSRP, LTE SNR (the LteParams.sinr field is a constant 9 and is not used), RSRQ, altitude
    and handovers (change of LTE serving cellId): p per bin, Spearman rho, share of loss within +/-1 s of a handover;
  * isolated vs burst loss (operational, model-free):
      isolated = lost datagrams in single-row loss periods with 1 lost datagram (<= 1/43 of the row);
      sparse   = lost datagrams in rows with 1-2 lost; dense = rows with >= 5 lost (>= ~12 % of the row);
    the model-based split (Good-state residual vs Bad state) is produced by s98 from the GE+p_G fit;
  * latency stalls (context): share of rows with mean one-way delay (owl) > 0.15 / 0.3 / 0.5 s.
Outputs: tables/t_cell_characterization.csv/.json, tables/t_cell_loss_periods.csv, tables/t_cell_loss_vs_radio.csv,
         figures/fig_cell_characterization.pdf/.png
Usage: PY s97_cell_characterize.py     (no randomness)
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

C2DIR = L.PAPER / "local_data" / "evidence_20261028" / "C2"
LAGS = list(range(1, 11)) + [20, 60, 120]
BLUE, ORANGE, GREY, AQUA, PURPLE = "#2a78d6", "#eb6834", "#8a8984", "#1baf7a", "#8b5cf6"
SITE_COL = {"A": BLUE, "B": AQUA, "C": ORANGE}


def load_index():
    idx = pd.read_csv(C2DIR / "flights_index.csv")
    return idx[idx.airborne_obs_s > 0].reset_index(drop=True)


def load_series(flight, link, scope="airborne"):
    s = pd.read_csv(C2DIR / f"series_{flight}__{link}.csv.gz", low_memory=False)
    m = s.observable.astype(bool)
    if scope == "airborne":
        m &= s.airborne.astype(bool)
    return s, m.values


def segments(mask):
    """Contiguous True stretches -> list of (start, end_inclusive)."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def acf_lags(x, lags):
    x = np.asarray(x, float)
    x = x - x.mean()
    v = (x * x).sum()
    if v <= 0:
        return np.full(len(lags), np.nan)
    return np.array([(x[:-k] * x[k:]).sum() / v if k < len(x) else np.nan for k in lags])


def periods(lost, dt, mask, t):
    """Loss periods and complete good runs inside contiguous observable stretches."""
    per, good = [], []
    for a, b in segments(mask):
        l = lost[a:b + 1] > 0
        d = dt[a:b + 1]
        k = 0
        n = len(l)
        last_end = None
        while k < n:
            if l[k]:
                s = k
                while k + 1 < n and l[k + 1]:
                    k += 1
                per.append(dict(i0=a + s, i1=a + k, t0=t[a + s], n_rows=k - s + 1, dur_s=float(d[s:k + 1].sum()),
                                lost=float(lost[a + s:a + k + 1].sum())))
                if last_end is not None:
                    good.append(float(d[last_end + 1:s].sum()))
                last_end = k
            k += 1
    return per, good


def summarize(s, m):
    lost, sent, dt, t = s.lost.values, s.sent.values, s.dt_s.values, s.t_unix.values
    f = np.where(sent > 0, lost / np.maximum(sent, 1), 0.0)
    per, good = periods(np.where(m, lost, 0), dt, m, t)
    lm, sm = lost[m], sent[m]
    rows_lossy = lm > 0
    # isolated / sparse / dense
    iso = sum(p["lost"] for p in per if p["n_rows"] == 1 and p["lost"] == 1)
    sparse = lm[(lm >= 1) & (lm <= 2)].sum()
    dense = lm[lm >= 5].sum()
    ho = s.handover.astype(bool).values
    ho_t = t[ho & m]
    near_ho = np.zeros(len(t), bool)
    for x in ho_t:
        near_ho |= np.abs(t - x) <= 1.0
    fa = []
    for a, b in segments(m):
        fa.append(f[a:b + 1])
    owl = s.owl_s.values[m]
    return dict(T_obs_s=float(dt[m].sum()), rows=int(m.sum()), sent=float(sm.sum()), lost=float(lm.sum()),
                p=float(lm.sum() / sm.sum()) if sm.sum() else np.nan, share_rows_lossy=float(rows_lossy.mean()),
                mean_lost_per_lossy_row=float(lm[rows_lossy].mean()) if rows_lossy.any() else 0.0,
                max_lost_row=float(lm.max()), max_lossfrac_row=float(f[m].max()),
                n_periods=len(per), mean_period_s=float(np.mean([p["dur_s"] for p in per])) if per else 0.0,
                max_period_s=float(np.max([p["dur_s"] for p in per])) if per else 0.0,
                mean_period_rows=float(np.mean([p["n_rows"] for p in per])) if per else 0.0,
                n_good=len(good), mean_good_s=float(np.mean(good)) if good else np.nan,
                median_good_s=float(np.median(good)) if good else np.nan,
                lost_isolated=float(iso), lost_sparse_1_2=float(sparse), lost_dense_ge5=float(dense),
                n_handover=int((ho & m).sum()), lost_near_ho=float(lm[near_ho[m]].sum()),
                time_near_ho_s=float(dt[m & near_ho].sum()),
                owl_gt_150ms=float((owl > 0.15).mean()), owl_gt_300ms=float((owl > 0.3).mean()),
                owl_gt_500ms=float((owl > 0.5).mean()), owl_median_ms=float(1e3 * np.nanmedian(owl)),
                _f=fa, _periods=per, _good=good)


def pool_rows(rows):
    T = sum(r["T_obs_s"] for r in rows)
    sent = sum(r["sent"] for r in rows); lost = sum(r["lost"] for r in rows)
    per = [p for r in rows for p in r["_periods"]]
    good = [g for r in rows for g in r["_good"]]
    rr = sum(r["rows"] for r in rows)
    lossy = sum(r["share_rows_lossy"] * r["rows"] for r in rows)
    out = dict(T_obs_s=T, rows=rr, sent=sent, lost=lost, p=lost / sent, share_rows_lossy=lossy / rr,
               mean_lost_per_lossy_row=lost / lossy if lossy else 0.0,
               max_lost_row=max(r["max_lost_row"] for r in rows), max_lossfrac_row=max(r["max_lossfrac_row"] for r in rows),
               n_periods=len(per), mean_period_s=float(np.mean([p["dur_s"] for p in per])) if per else 0.0,
               max_period_s=float(np.max([p["dur_s"] for p in per])) if per else 0.0,
               mean_period_rows=float(np.mean([p["n_rows"] for p in per])) if per else 0.0,
               n_good=len(good), mean_good_s=float(np.mean(good)) if good else np.nan,
               median_good_s=float(np.median(good)) if good else np.nan)
    for k in ("lost_isolated", "lost_sparse_1_2", "lost_dense_ge5", "lost_near_ho", "time_near_ho_s", "n_handover"):
        out[k] = sum(r[k] for r in rows)
    for k in ("owl_gt_150ms", "owl_gt_300ms", "owl_gt_500ms"):
        out[k] = sum(r[k] * r["rows"] for r in rows) / rr
    out["owl_median_ms"] = float(np.median([r["owl_median_ms"] for r in rows]))
    fs = [x for r in rows for x in r["_f"] if len(x) > 130]
    lens = np.array([len(x) for x in fs], float)
    out["_acf"] = np.nansum([acf_lags(x, LAGS) * len(x) for x in fs], 0) / lens.sum()
    out["_periods"], out["_good"] = per, good
    return out


def finish(d):
    d = {k: v for k, v in d.items() if not k.startswith("_")} | {f"acf_lag{l}": float(a) for l, a in zip(LAGS, d.get("_acf", []))}
    d["share_isolated"] = d["lost_isolated"] / d["lost"] if d["lost"] else np.nan
    d["share_sparse_1_2"] = d["lost_sparse_1_2"] / d["lost"] if d["lost"] else np.nan
    d["share_dense_ge5"] = d["lost_dense_ge5"] / d["lost"] if d["lost"] else np.nan
    d["share_lost_near_ho"] = d["lost_near_ho"] / d["lost"] if d["lost"] else np.nan
    d["share_time_near_ho"] = d["time_near_ho_s"] / d["T_obs_s"]
    return d


def radio_bins(frames):
    df = pd.concat(frames, ignore_index=True)
    out = []
    specs = [("lte_rsrp_dBm", "lte_rsrp", [-140, -110, -100, -90, -80, -40]),
             ("lte_snr_dB", "lte_snr", [-30, 0, 5, 10, 15, 20, 40]),
             ("lte_rsrq_dB", "lte_rsrq", [-30, -15, -12, -10, -8, 0]),
             ("rel_alt_m", "rel_alt_m", [2, 30, 60, 90, 120, 200])]
    for name, c, edges in specs:
        x = df[c].values
        ok = np.isfinite(x) & (x != 0 if c.startswith("lte") else True)
        for site in ["all"] + sorted(df.site.unique()):
            sel = ok & ((df.site.values == site) if site != "all" else True)
            for lo, hi in zip(edges[:-1], edges[1:]):
                b = sel & (x >= lo) & (x < hi)
                if b.sum() == 0:
                    continue
                out.append(dict(variable=name, site=site, lo=lo, hi=hi, rows=int(b.sum()), time_s=float(df.dt_s.values[b].sum()),
                                sent=float(df.sent.values[b].sum()), lost=float(df.lost.values[b].sum()),
                                p=float(df.lost.values[b].sum() / df.sent.values[b].sum())))
        rho = stats.spearmanr(x[ok], df.f.values[ok])
        out.append(dict(variable=name, site="all", lo=np.nan, hi=np.nan, rows=int(ok.sum()), spearman_rho_rowloss=float(rho.statistic),
                        spearman_p=float(rho.pvalue)))
    # handover window
    for site in ["all"] + sorted(df.site.unique()):
        sel = (df.site.values == site) if site != "all" else np.ones(len(df), bool)
        for flag, lab in ((True, "within_1s_of_handover"), (False, "elsewhere")):
            b = sel & (df.near_ho.values == flag)
            out.append(dict(variable="handover", site=site, lo=lab, hi=np.nan, rows=int(b.sum()), time_s=float(df.dt_s.values[b].sum()),
                            sent=float(df.sent.values[b].sum()), lost=float(df.lost.values[b].sum()),
                            p=float(df.lost.values[b].sum() / max(1, df.sent.values[b].sum()))))
    return pd.DataFrame(out)


def main():
    idx = load_index()
    rows, frames, per_rows = [], [], []
    by_site = {}
    for _, r in idx.iterrows():
        s, m = load_series(r.flight, r.link)
        d = summarize(s, m)
        d.update(flight=r.flight, link=r.link, site=r.site, route=r.route, speed_mps=r.speed_mps, level="flight_link")
        rows.append(d)
        by_site.setdefault(r.site, []).append(d)
        t = s.t_unix.values
        ho_t = t[s.handover.astype(bool).values & m]
        near = np.zeros(len(t), bool)
        for x in ho_t:
            near |= np.abs(t - x) <= 1.0
        fr = s.loc[m, ["dt_s", "sent", "lost", "lte_rsrp", "lte_snr", "lte_rsrq", "rel_alt_m"]].copy()
        fr["f"] = fr.lost / fr.sent.clip(lower=1)
        fr["site"] = r.site
        fr["near_ho"] = near[m]
        frames.append(fr)
        for p in d["_periods"]:
            per_rows.append(dict(flight=r.flight, link=r.link, site=r.site, t0_unix=p["t0"], n_rows=p["n_rows"], dur_s=p["dur_s"], lost=p["lost"]))
    pooled = {site: pool_rows(v) for site, v in by_site.items()}
    pooled["all"] = pool_rows(rows)
    out = [finish(d) for d in rows]
    for site, d in pooled.items():
        out.append(finish(d) | dict(flight="pooled", link="both", site=site, level="site" if site != "all" else "pooled",
                                    n_flight_links=len(by_site.get(site, rows))))
    # per-flight-link acf (lag 1, 2) for completeness
    for o, d in zip(out, rows):
        fs = [x for x in d["_f"] if len(x) > 130]
        if fs:
            lens = np.array([len(x) for x in fs], float)
            a = np.nansum([acf_lags(x, LAGS) * len(x) for x in fs], 0) / lens.sum()
            o.update({f"acf_lag{l}": float(v) for l, v in zip(LAGS, a)})
    tab = pd.DataFrame(out)
    tab.to_csv(L.TABLES / "t_cell_characterization.csv", index=False, float_format="%.6g")
    pd.DataFrame(per_rows).to_csv(L.TABLES / "t_cell_loss_periods.csv", index=False, float_format="%.6f")
    rb = radio_bins(frames)
    rb.to_csv(L.TABLES / "t_cell_loss_vs_radio.csv", index=False, float_format="%.6g")
    (L.TABLES / "t_cell_characterization.json").write_text(json.dumps(dict(
        generated_by="s97_cell_characterize.py", scope="airborne & observable rows",
        unit="dataset row ~0.5 s (k~5 iperf reports of 0.1 s, ~43 datagrams)",
        pooled={k: finish(v) for k, v in pooled.items()}, lags_rows=LAGS,
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)), indent=1, default=float))
    cols = ["site", "T_obs_s", "p", "share_rows_lossy", "mean_lost_per_lossy_row", "max_lost_row", "n_periods", "mean_period_s",
            "max_period_s", "mean_good_s", "median_good_s", "share_isolated", "share_sparse_1_2", "share_dense_ge5",
            "share_lost_near_ho", "share_time_near_ho", "acf_lag1", "acf_lag2", "acf_lag10", "acf_lag60", "owl_gt_300ms"]
    print(tab[tab.level != "flight_link"][cols].T.to_string())
    print(rb.to_string())

    # ---------------- figure ----------------
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.3))
    for site in ["A", "B", "C", "all"]:
        d = pooled[site]
        col = SITE_COL.get(site, "k")
        lab = f"site {site}" if site != "all" else "pooled"
        for a, key, xl in ((ax[0], "_periods", "loss-period duration (s)"), (ax[1], "_good", "loss-free run (s)")):
            v = np.sort([p["dur_s"] for p in d[key]] if key == "_periods" else d[key])
            if len(v):
                a.step(v, 1 - np.arange(len(v)) / len(v), where="post", color=col, lw=2 if site == "all" else 1.2, label=f"{lab} (n={len(v)})")
            a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(xl, fontsize=8); a.set_ylabel("CCDF", fontsize=8); a.grid(alpha=.25, lw=.5)
        ax[2].plot(LAGS[:10], d["_acf"][:10], "o-", color=col, ms=3, lw=2 if site == "all" else 1.2, label=lab)
    ax[0].legend(fontsize=6.5, frameon=False)
    ax[2].set_xlabel("lag (rows of 0.5 s)", fontsize=8); ax[2].set_ylabel("ACF of per-row loss fraction", fontsize=8); ax[2].grid(alpha=.25, lw=.5)
    ax[2].legend(fontsize=6.5, frameon=False)
    r = rb[(rb.variable == "lte_rsrp_dBm") & (rb.site == "all") & rb.lo.notna()]
    xs = [f"[{int(a)},{int(b)})" for a, b in zip(r.lo, r.hi)]
    ax[3].bar(range(len(r)), 100 * r.p.values, color=BLUE)
    ax[3].set_xticks(range(len(r))); ax[3].set_xticklabels(xs, fontsize=6.5, rotation=30)
    ax[3].set_xlabel("LTE RSRP (dBm)", fontsize=8); ax[3].set_ylabel("uplink datagram loss (%)", fontsize=8); ax[3].grid(alpha=.25, lw=.5, axis="y")
    for i, (pp, tt) in enumerate(zip(r.p.values, r.time_s.values)):
        ax[3].text(i, 100 * pp, f"{tt / 3600:.1f} h", ha="center", va="bottom", fontsize=6)
    fig.suptitle("DUCC cellular (LTE) uplink, airborne: loss periods, loss-free runs, ACF and RSRP dependence (0.5-s rows)", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(L.FIGS / f"fig_cell_characterization.{ext}", dpi=200)


if __name__ == "__main__":
    main()
