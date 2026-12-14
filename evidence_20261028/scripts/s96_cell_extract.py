# -*- coding: utf-8 -*-
"""S96 - Extract per-flight, per-link loss series from the DUCC cellular UAS dataset (agent C2, 28-10-2026).

Source (EXTERNAL, untrusted, CC BY-NC-SA 4.0, academic use): Purucker, Reil, Hoess, "DUCC - Dataset for UAS
Cellular Communications", OTH Amberg-Weiden, Zenodo, doi:10.5281/zenodo.10148422, v1.0.0 (2023-11-17).
Only the CSV conversion in local_data/external/ducc_csv/*.csv.gz is read (header=[0,1,2], index_col=0).
Nothing from local_data/external/ducc_10148422/ (load.py, pickles) is executed or unpickled.

What this script establishes from the data themselves (written to tables/t_cell_counters_evidence.json):
  * row grid: uavParams.timestamp advances ~0.50 s per row;
  * iperf report interval: Server.bandwidth / (8 * Server.bytes_transferred) = 10.0 Hz -> 0.1-s reports;
  * each 0.5-s row holds the MEAN of k ~ 5 interval reports (counts are multiples of 1/k): k is recovered per row
    as the multiple of the smallest integerising denominator closest to dt_row / 0.1 s; integer packets/losses
    per row = k * mean; consistency check against udp_param_id increments;
  * direction: the Server block is the iperf3 server-side receiver (UAV -> server, i.e. cellular UPLINK, the
    same sense as the paper's video and twin streams). Evidence: Server.owl + transferMetrics.latency = RTT
    (rttMean) to within a median of < 0.1 ms, so owl and latency are the two one-way delays of the
    bidirectional exchange described on the Zenodo record; owl is measured at the server (receiver) side;
  * interval_packet_count counts sequence-number advance (includes the lost datagrams): it does not drop when
    interval_cnt_error rises (corr ~ 0), so the per-row loss fraction is err / packet_count.

Outputs (intermediates, local_data/evidence_20261028/C2/):
  series_<flight_id>__<link>.csv.gz   one row per 0.5-s dataset row (see COLUMNS below)
  flights_index.csv                   one row per flight x link (site, route, speed, coverage, airborne span)
Tables: tables/t_cell_counters_evidence.json, tables/t_cell_flights.csv
Usage: PY s96_cell_extract.py      (4 worker processes; no randomness)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import platform
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s69_channel_lib as L  # noqa: E402  (paths, sha256)

DUCC = L.PAPER / "local_data" / "external" / "ducc_csv"
C2DIR = L.PAPER / "local_data" / "evidence_20261028" / "C2"
C2DIR.mkdir(parents=True, exist_ok=True)
DUCC_DOI = "10.5281/zenodo.10148422"
IPERF_DT = 0.1
NPROC = 4


def flight_id(name: str) -> str:
    return name.replace(".csv.gz", "")


def parse_name(name: str) -> dict:
    parts = name.replace(".csv.gz", "").split("__")
    site = parts[0].replace("Location", "")
    route = parts[1] if parts[1].startswith("Route") or parts[1] == "Validation" else "-"
    m = re.search(r"Speed(\d+)MeterPerSecond", name)
    return dict(site=site, route=route, speed_mps=int(m.group(1)) if m else np.nan,
                validation=("Validation" in name))


def k_per_row(pkts, err, dt_row):
    """Number of 0.1-s iperf reports averaged into each row."""
    k = np.full(len(pkts), np.nan)
    target = np.clip(np.round(dt_row / IPERF_DT), 1, 12)
    for i, (a, b, t) in enumerate(zip(pkts, err, target)):
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        kmin = None
        for kk in range(1, 13):
            if abs(kk * a - round(kk * a)) < 1e-3 and abs(kk * b - round(kk * b)) < 1e-3:
                kmin = kk
                break
        if kmin is None:
            k[i] = t
            continue
        mult = np.arange(kmin, 13, kmin)
        k[i] = mult[np.argmin(np.abs(mult - t) + 1e-6 * mult)]
    return k


def col(df, *c):
    return df[c].values if c in df.columns else np.full(len(df), np.nan)


def extract(path: Path):
    name = path.name
    fid = flight_id(name)
    df = pd.read_csv(path, header=[0, 1, 2], index_col=0, low_memory=False)
    t = pd.to_datetime(df[("uavParams", "timestamp", "timestamp")]).astype("int64").values / 1e9
    dt = np.r_[np.diff(t), np.median(np.diff(t))]
    base = dict(
        t_unix=t, dt_s=dt,
        flight_status=col(df, "uavParams", "StatusParams", "flightStatus"),
        lat=col(df, "uavParams", "LocationParams", "latitude"),
        lon=col(df, "uavParams", "LocationParams", "longitude"),
        rel_alt_m=col(df, "uavParams", "LocationParams", "rel_altitude"),
        vx=col(df, "uavParams", "LocationParams", "velocityX"), vy=col(df, "uavParams", "LocationParams", "velocityY"),
    )
    out_rows, ev = [], {}
    for link in ("link0", "link1"):
        S = lambda c: col(df, link, "Server", c)  # noqa: E731
        T = lambda c: col(df, link, "transferMetrics", c)  # noqa: E731
        pk, er = S("interval_packet_count"), S("interval_cnt_error")
        k = k_per_row(pk, er, dt)
        sent = np.round(k * pk)
        lost_raw = np.round(k * er)
        lost = np.clip(lost_raw, 0, None)
        nt = np.array([str(x) for x in df[(link, "RfParams", "networkType")].values], dtype=object)
        cell = col(df, link, "LteParams", "cellId")
        pci = col(df, link, "LteParams", "phyCellId")
        ho = np.r_[False, (cell[1:] != cell[:-1]) & (cell[1:] > 0) & (cell[:-1] > 0)]
        s = pd.DataFrame(dict(base, k_reports=k, sent=sent, lost=lost, lost_raw=lost_raw,
                              pkts_mean=pk, err_mean=er, lost_percent=S("lost_percent"),
                              owl_s=S("owl"), jitter_s=S("jitter"), bytes_mean=S("bytes_transferred"),
                              bandwidth_bps=S("bandwidth"), udp_param_id=S("udp_param_id"),
                              dl_pkts_mean=T("intervalPacketCount"), dl_err_mean=T("intervalCntError"),
                              dl_latency_s=T("latency"), rtt_mean_s=T("rttMean"),
                              network_type=nt, lte_rsrp=col(df, link, "LteParams", "rsrp"),
                              lte_rsrq=col(df, link, "LteParams", "rsrq"), lte_snr=col(df, link, "LteParams", "snr"),
                              lte_sinr_field=col(df, link, "LteParams", "sinr"),
                              nr_rsrp=col(df, link, "V5gParams", "rsrp"), nr_snr=col(df, link, "V5gParams", "snr"),
                              lte_cell_id=cell, lte_pci=pci, handover=ho))
        s["observable"] = np.isfinite(pk) & np.isfinite(er) & (pk > 0)
        s["airborne"] = (s.flight_status == 2) & (s.rel_alt_m > 2.0)
        s.to_csv(C2DIR / f"series_{fid}__{link}.csv.gz", index=False, float_format="%.6f")
        ob = s.observable.values
        air = s.airborne.values & ob
        # evidence numbers
        ratio = (S("bandwidth") / (8 * S("bytes_transferred")))[ob]
        owl_plus = (S("owl") + T("latency") - T("rttMean"))[ob]
        idd = np.diff(S("udp_param_id"))
        ksum = (k[1:] + k[:-1])
        okid = np.isfinite(idd) & np.isfinite(ksum)
        e = dict(n_rows=len(s), n_observable=int(ob.sum()),
                 iperf_rate_hz_median=float(np.nanmedian(ratio)) if ob.any() else np.nan,
                 row_dt_median_s=float(np.median(dt)),
                 k_reports_counts={str(int(a)): int(b) for a, b in zip(*np.unique(k[ob], return_counts=True))} if ob.any() else {},
                 udp_id_step_equals_k_sum_share=float((np.abs(idd[okid] - ksum[okid]) < 0.51).mean()) if okid.any() else np.nan,
                 udp_id_step_median=float(np.nanmedian(idd)) if okid.any() else np.nan,
                 corr_pkts_err=float(np.corrcoef(pk[ob], er[ob])[0, 1]) if ob.sum() > 10 and np.std(er[ob]) > 0 else np.nan,
                 owl_plus_latency_minus_rtt_median_ms=float(1e3 * np.nanmedian(owl_plus)) if ob.any() else np.nan,
                 owl_plus_latency_minus_rtt_iqr_ms=[float(1e3 * np.nanquantile(owl_plus, .25)), float(1e3 * np.nanquantile(owl_plus, .75))] if ob.any() else None,
                 owl_median_ms=float(1e3 * np.nanmedian(S("owl")[ob])) if ob.any() else np.nan,
                 dl_latency_median_ms=float(1e3 * np.nanmedian(T("latency")[ob])) if ob.any() else np.nan,
                 rows_negative_err=int((lost_raw[ob] < 0).sum()),
                 lte_sinr_field_unique=[float(x) for x in np.unique(col(df, link, "LteParams", "sinr")[np.isfinite(col(df, link, "LteParams", "sinr"))])[:5]])
        ev[link] = e
        meta = parse_name(name)
        out_rows.append(dict(flight=fid, link=link, **meta, n_rows=len(s), observable_share=float(ob.mean()),
                             airborne_obs_s=float(s.dt_s[air].sum()), airborne_sent=float(s.sent[air].sum()),
                             airborne_lost=float(s.lost[air].sum()),
                             network_types=";".join(f"{a}:{b}" for a, b in zip(*np.unique(nt[s.airborne.values], return_counts=True))),
                             t0_unix=float(t[0]), t1_unix=float(t[-1]), sha256_csv=L.sha256(path)))
    return out_rows, {fid: ev}


def main():
    files = sorted(DUCC.glob("*.csv.gz"))
    print(len(files), "DUCC flights", flush=True)
    with mp.Pool(NPROC) as pool:
        res = pool.map(extract, files)
    rows = [r for a, _ in res for r in a]
    ev = {}
    for _, e in res:
        ev.update(e)
    idx = pd.DataFrame(rows)
    idx.to_csv(C2DIR / "flights_index.csv", index=False)
    idx.drop(columns=["sha256_csv"]).to_csv(L.TABLES / "t_cell_flights.csv", index=False, float_format="%.6g")
    allv = [v for f in ev.values() for v in f.values() if v["n_observable"] > 0]
    kc = {}
    for v in allv:
        for a, b in v["k_reports_counts"].items():
            kc[a] = kc.get(a, 0) + b
    summary = dict(
        generated_by="s96_cell_extract.py", source=dict(doi=DUCC_DOI, version="1.0.0", license="CC BY-NC-SA 4.0",
                                                         files=len(files), read="CSV conversion only"),
        iperf_rate_hz_median_over_links=float(np.median([v["iperf_rate_hz_median"] for v in allv])),
        row_dt_median_s=float(np.median([v["row_dt_median_s"] for v in allv])),
        k_reports_per_row_pooled=kc,
        udp_id_step_equals_k_sum_share_median=float(np.nanmedian([v["udp_id_step_equals_k_sum_share"] for v in allv])),
        corr_pkts_err_median=float(np.nanmedian([v["corr_pkts_err"] for v in allv])),
        owl_plus_latency_minus_rtt_median_ms=float(np.nanmedian([v["owl_plus_latency_minus_rtt_median_ms"] for v in allv])),
        owl_median_ms=float(np.nanmedian([v["owl_median_ms"] for v in allv])),
        dl_latency_median_ms=float(np.nanmedian([v["dl_latency_median_ms"] for v in allv])),
        links_with_server_counters=int(len(allv)), links_total=2 * len(files),
        interpretation=dict(
            resolution="iperf3 reports every 0.1 s; the published table is on a ~0.5-s row grid, each row = mean of k~5 reports",
            direction="Server.* = iperf3 server-side receiver = UAV -> server (cellular uplink); transferMetrics.* = UAV-side "
                      "metrics (latency = server -> UAV one-way delay; its *Ul loss columns duplicate the non-Ul ones)",
            loss_fraction="err / interval_packet_count (packet count = sequence advance, includes lost datagrams)",
            lte_sinr_field="LteParams.sinr is constant (9) -> unusable; LteParams.snr used as SINR proxy"),
        per_flight=ev, versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__))
    (L.TABLES / "t_cell_counters_evidence.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_flight"}, indent=1, default=float))
    print(idx.groupby(["site", "link"]).agg(n=("flight", "size"), obs=("observable_share", "mean"),
                                           air_s=("airborne_obs_s", "sum"), lost=("airborne_lost", "sum"),
                                           sent=("airborne_sent", "sum")).to_string())


if __name__ == "__main__":
    main()
