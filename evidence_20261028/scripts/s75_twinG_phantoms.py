# -*- coding: utf-8 -*-
"""S75 (agent T3) - Phantom entities: what the twin would display from the UNASSOCIATED detections of dense_G.

Without a geofence the onboard system also sends every primary detection that passes the authors' horizon/range gate
but is associated with no surveyed support by reprojection (tau = 3 deg): 387 of the 611 primary detection ticks of
dense_G (G counts 388 of 612; the one-tick difference is M_20_1 frame 10824, whose synced pose row falls beyond the
end of the trajectory and is dropped from the twin clock - see s73). The per-support metrics of s74 ignore them (they
are referred to the 13 surveyed supports and are NOT changed here). This script quantifies them as a separate metric.

Definitions (fixed before running):
  * Blind consolidation: the authors' online 35 m clustering copied by agent G (s40_geo_core.consolidate_tracks:
    each observation joins the nearest existing track - median position - if within 35 m, otherwise opens a new one;
    weighted medoid as position), applied to the unassociated primary stream of each flight in time order
    (one twin session per flight). min_obs = 1 for the live display (an entity is drawn from its first delivered
    detection); counts with min_obs = 3 (G's offline rule) are also given. The clustering is done once on the
    lossless stream and its labels are reused in every rollout (under loss an entity appears at its first DELIVERED
    detection; re-clustering per rollout is not done - declared simplification). Entity position = final medoid.
  * Phantom entity = consolidated entity built only from unassociated detections. Entities whose medoid lies within
    35 m (G's Hungarian gate) of a surveyed support of the corridor are reported separately ('near a support':
    possibly a real support whose identity failed by reprojection, displayed twice); the others are 'far'.
  * Each phantom entity is simulated as a pseudo-support (mid-height h_top/2 of the corridor, same G mount and synced
    pose, ground frustum from the last received pose) with the SAME policy simulator (s30.simulate), the SAME P_D model
    (LOFO logistic and global P_D fitted on the dense_G support feed: the ground side cannot tell phantoms apart) and
    the SAME channel realisations as the support run of s74 (common random numbers: identical seeds and clock).
  * Metrics per policy and link (mean and t-95 % CI over 50 rollouts; lossless deterministic):
      n_shown         phantom entities displayed at least once (>= 1 delivered detection);
      proxy_s         proxy-seconds displayed (state LIVE, OUT_OF_FOV_RETAINED, IN_FRUSTUM_UNCONFIRMED or pending; not
                      deleted), all ranges, and proxy_s_215 within the 215 m display horizon (2D distance);
      share_LIVE / share_WARN / share_RET / share_PEND: shares of proxy_s (all ranges);
      del_s           proxy-seconds after deletion (filters / AoI-timeout);
      phantom_share   phantom proxy-seconds / (phantom + real-support proxy-seconds), both within 215 m, same policy.
Also an offline, corridor-level count exactly as G (s45): blind 35 m consolidation (min_obs = 3) of ALL gated primary
detections (associated + unassociated), Hungarian assignment to supports with a 35 m gate; unassigned tracks = phantoms.
Usage: PY s75_twinG_phantoms.py   (from evidence_20261028/scripts/; needs s73's cache)
Outputs: tables/t_twin2_phantoms_G.csv/.tex, t_twin2_phantom_entities_G.csv, t_twin2_meta_phantoms_G.json, T3/s75.log
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s31_twin2_main as S31  # noqa: E402
import s40_geo_core as G40  # noqa: E402
import s73_twinG_feed as T3F  # noqa: E402
from common import FLIGHTS_CFG, dist_2d_m, load_gt, load_traj, sha256  # noqa: E402

GATE = 35.0
POLS = ["EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence", "AoI5", "AoI30", "EpiR2", "AoI2", "AoI10"]


def phantom_entities(tl):
    """Blind 35 m consolidation of the unassociated primary stream of one flight (s40.consolidate_tracks, min_obs=1)."""
    obs = [{"corridor": tl["corridor"], "flight_id": tl["fid"], "frame": int(tl["frames"][si]), "si": int(si), "detector": det,
            "lat": lat, "lon": lon, "r95": G40.r95_authors(dh), "d_h": dh} for (si, lat, lon, dh, det, conf) in tl["unassoc"]]
    tracks = G40.consolidate_tracks(obs, gate_radius_m=GATE, min_obs=1)
    sup = G40.GT_BY_CORR[tl["corridor"]]
    ents = []
    for k, trk in enumerate(tracks):
        dn = [(dist_2d_m(trk["lat"], trk["lon"], s["lat"], s["lon"])[0], s["id"]) for s in sup]
        dmin, sid = min(dn)
        ents.append({"flight_id": tl["fid"], "entity": f"PH_{tl['fid']}_{k + 1:02d}", "lat": trk["lat"], "lon": trk["lon"],
                     "n_obs": trk["n_obs"], "ticks": sorted({m["si"] for m in trk["members"]}),
                     "t_first_s": float(tl["t"][min(m["si"] for m in trk["members"])]),
                     "t_last_s": float(tl["t"][max(m["si"] for m in trk["members"])]),
                     "d_h_median_m": float(np.median([m["d_h"] for m in trk["members"]])),
                     "nearest_support": sid, "nearest_support_m": dmin, "near_support_35m": dmin <= GATE})
    return ents


def phantom_timelines(TL):
    out, ents_all = [], []
    for tl in TL:
        ents = phantom_entities(tl)
        ents_all += ents
        fcfg = dict(FLIGHTS_CFG[tl["fid"]], mount=(tl["mount_G"][0], tl["mount_G"][1], 0.0))
        traj = load_traj(tl["fid"])
        pseudo = [{"id": e["entity"], "lat": e["lat"], "lon": e["lon"], "h_top_m": tl["h_top_m"]} for e in ents]
        n = len(tl["t"])
        F = np.zeros((n, len(ents)), bool)
        for j, e in enumerate(ents):
            F[e["ticks"], j] = True
        geom = C.cam_geometry(traj, tl["rows"], pseudo, fcfg)
        out.append(dict(fid=tl["fid"], pids=[e["entity"] for e in ents], t=tl["t"], pose_t=tl["pose_t"],
                        V=C.vis_from_geom(geom, 4.0), D=geom["D2"], geom={"synced": geom, "unsync": geom}, D_unsync=geom["D2"],
                        feeds={"dense": F}))
    return out, ents_all


def display_metrics(sim_ph, sim_sup, pols):
    R = sim_ph[0]["S"]["EpiR1"].shape[0]
    res = {}
    for p in pols:
        acc = {k: np.zeros(R) for k in ("n_shown", "proxy_s", "proxy_s_215", "LIVE", "WARN", "RET", "PEND", "del_s", "real_s_215")}
        for f, fs in zip(sim_ph, sim_sup):
            S = f["S"][p]; dt = np.diff(f["t"], append=f["t"][-1] + C.DT)[None, :, None]
            shown = (S != C.ABSENT) & (S != C.DROP)
            near = (f["Dref"] <= C.D_NEAR)[None]
            acc["n_shown"] += (S != C.ABSENT).any(axis=1).sum(1)
            acc["proxy_s"] += (shown * dt).sum(axis=(1, 2)); acc["proxy_s_215"] += ((shown & near) * dt).sum(axis=(1, 2))
            for nm, code in (("LIVE", C.LIVE), ("WARN", C.WARN), ("RET", C.RET), ("PEND", C.PEND)):
                acc[nm] += ((S == code) * dt).sum(axis=(1, 2))
            acc["del_s"] += ((S == C.DROP) * dt).sum(axis=(1, 2))
            Ss = fs["S"][p]
            acc["real_s_215"] += ((((Ss != C.ABSENT) & (Ss != C.DROP)) & (fs["Dref"] <= C.D_NEAR)[None]) * dt).sum(axis=(1, 2))
        tot = np.maximum(acc["proxy_s"], 1e-9)
        res[p] = {"n_shown": acc["n_shown"], "proxy_s": acc["proxy_s"], "proxy_s_215": acc["proxy_s_215"],
                  "share_LIVE": 100 * acc["LIVE"] / tot, "share_WARN": 100 * acc["WARN"] / tot, "share_RET": 100 * acc["RET"] / tot,
                  "share_PEND": 100 * acc["PEND"] / tot, "del_s": acc["del_s"], "real_s_215": acc["real_s_215"],
                  "phantom_share_215": 100 * acc["proxy_s_215"] / np.maximum(acc["proxy_s_215"] + acc["real_s_215"], 1e-9)}
    return res


def offline_corridor_count(TL):
    """G-style count (s45): blind 35 m consolidation (min_obs = 3) of ALL gated primary detections per corridor,
    Hungarian 35 m to supports; unassigned tracks = phantoms."""
    import pandas as pd
    det = pd.read_csv(T3F.T3 / "dense_G_detections.csv")
    out = {}
    for label, sub in (("primary", det[det.is_primary]), ("all_boxes", det)):
        obs = [{"corridor": FLIGHTS_CFG[r.flight_id]["corridor"], "flight_id": r.flight_id, "frame": int(r.frame), "detector": r.detector,
                "lat": r.lat, "lon": r.lon, "r95": r.r95_authors} for r in sub.itertuples()]
        tr = G40.consolidate_tracks(obs, gate_radius_m=GATE, min_obs=3)
        hg = G40.hungarian_tracks(tr)
        out[label] = {"tracks": len(hg), "assigned": sum(1 for h in hg if h["hungarian_support"]),
                      "unassigned_phantoms": sum(1 for h in hg if not h["hungarian_support"]),
                      "assigned_ids": sorted(h["hungarian_support"] for h in hg if h["hungarian_support"])}
    gt = pd.read_csv(G40.G / "tracks.csv")
    g = gt[(gt.frameset == "dense5hz") & (gt.config == "C2_heldout") & (gt.geom == "A4_full") & (gt.gate == "none")]
    out["G_tracks_csv_all_boxes"] = {"tracks": int(len(g)), "assigned": int(g.hungarian_support.notna().sum()),
                                     "unassigned_phantoms": int(g.hungarian_support.isna().sum())}
    return out


def main():
    t0 = time.time()
    T3F.T3.mkdir(parents=True, exist_ok=True)
    logf = (T3F.T3 / "s75.log").open("w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); logf.write(s + "\n"); logf.flush()
    TL = T3F.build_timelines_G(log=log)
    TLp, ents = phantom_timelines(TL)
    pdp = C.pd_params(TL, "dense"); PDg = C.pd_global(TL, "dense")
    cal = S31.load_calibration(SimpleNamespace(calib=None), log)
    n_unas = sum(len(tl["unassoc"]) for tl in TL)
    log(f"unassociated primary ticks {n_unas}; phantom entities (min_obs=1) {len(ents)}; "
        f"min_obs>=3 {sum(e['n_obs'] >= 3 for e in ents)}; near a support (<=35 m) {sum(e['near_support_35m'] for e in ents)}")
    for tl in TL:
        e = [x for x in ents if x["flight_id"] == tl["fid"]]
        log(f"  {tl['fid']}: unassoc {len(tl['unassoc'])}, entities {len(e)} (>=3 obs {sum(x['n_obs'] >= 3 for x in e)}, "
            f"near support {sum(x['near_support_35m'] for x in e)})")
    with (C.TABLES / "t_twin2_phantom_entities_G.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in ents[0] if k != "ticks"] + ["n_ticks"])
        w.writeheader()
        for e in ents:
            w.writerow({**{k: (round(v, 7) if k in ("lat", "lon") else (round(v, 2) if isinstance(v, float) else v))
                           for k, v in e.items() if k != "ticks"}, "n_ticks": len(e["ticks"])})
    off = offline_corridor_count(TL)
    log("offline corridor-level count (G rule):", off)
    conds = [("C0", None), ("Ccal", C.channel_T(TL, cal["p"], cal["TB"], C.N_MC)),
             ("Ctrace_shift", C.channel_trace(TL, C.N_MC, "shifted")),
             ("C1", C.channel_T(TL, 0.15, C.TB_L5, C.N_MC)),
             ("Cstress", C.channel_T(TL, cal["stress"]["p"], cal["stress"]["TB"], C.N_MC))]
    cfg = dict(C.BASE_CFG)
    rows, store = [], {}
    for lab, masks in conds:
        if masks is None:
            masks = C.channel_T(TL, 0.0, 1.0, 1)
        sim_ph = C.simulate(TLp, masks, cfg, pdp, PDg, alphas=(0.05,))
        sim_sup = C.simulate(TL, masks, cfg, pdp, PDg, alphas=(0.05,))
        for f, tlp in zip(sim_ph, TLp):          # Dref of the pseudo-supports (simulate stores the support-side arrays)
            f["Dref"] = tlp["D"]
        res = display_metrics(sim_ph, sim_sup, POLS)
        store[lab] = res
        for p in POLS:
            row = {"condition": lab, "policy": p, "label": C.POL_LABEL[p]}
            for k, v in res[p].items():
                ci = C.ci_mean(v)
                row[k] = round(ci["mean"], 3)
                row[k + "_ci95"] = f"[{ci['lo']:.3f}, {ci['hi']:.3f}]" if ci["n"] > 1 and ci["hw"] > 0 else ""
            rows.append(row)
        log(f"{lab} done ({time.time() - t0:.0f} s): contract proxy_s {rows[-len(POLS)]['proxy_s']}, "
            f"LIVE {rows[-len(POLS)]['share_LIVE']} %, WARN {rows[-len(POLS)]['share_WARN']} %")
    with (C.TABLES / "t_twin2_phantoms_G.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # compact tex: Ccal (and lossless) for the main policies
    L = [r"% generated by evidence_20261028/scripts/s75_twinG_phantoms.py (dense_G feed; unassociated detections, blind 35 m consolidation)",
         r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
         r"Link & Policy & Entities shown & Proxy-s shown & LIVE (\%) & Warning (\%) & Retained/pending (\%) & Share of displayed proxies, $\le$215 m (\%) \\",
         r"\midrule"]
    for lab in ("Ccal", "Ctrace_shift", "C0"):
        first = True
        for p in ("EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence", "AoI5"):
            r = store[lab][p]
            f = (lambda x, nd=1: C.fmt_ci(x, nd)) if lab != "C0" else (lambda x, nd=1: f"{np.mean(x):.{nd}f}")
            retp = r["share_RET"] + r["share_PEND"]
            L.append(f"{(lab.replace('_', chr(92) + '_') if lab != 'C0' else 'Lossless') if first else ''} & {C.POL_LABEL[p]} & "
                     f"{f(r['n_shown'])} & {f(r['proxy_s'], 0)} & {f(r['share_LIVE'])} & {f(r['share_WARN'])} & {f(retp)} & "
                     f"{f(r['phantom_share_215'])} \\\\")
            first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (C.TABLES / "t_twin2_phantoms_G.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = {"script": "s75_twinG_phantoms.py", "agent": "T3", "gate_m": GATE, "n_unassociated_primary_ticks": n_unas,
            "n_phantom_entities_min_obs1": len(ents), "n_phantom_entities_min_obs3": int(sum(e["n_obs"] >= 3 for e in ents)),
            "n_near_support_35m": int(sum(e["near_support_35m"] for e in ents)),
            "per_flight": {tl["fid"]: {"unassoc": len(tl["unassoc"]), "entities": sum(e["flight_id"] == tl["fid"] for e in ents),
                                        "entities_min3": sum(e["flight_id"] == tl["fid"] and e["n_obs"] >= 3 for e in ents),
                                        "near_support": sum(e["flight_id"] == tl["fid"] and e["near_support_35m"] for e in ents)} for tl in TL},
            "offline_corridor_count_G_rule": off, "calibration": cal, "cfg": cfg, "P_D_params": pdp, "P_D_global": PDg,
            "seeds": {"GE": "77001 + 100*int(1000 p) + round(1000 T_B) (as s36/s74)", "trace_shift": C.TRACE_SEEDS["shifted"]},
            "inputs_sha256": {"T3/timelines_G.pkl": sha256(T3F.CACHE), "T3/dense_G_detections.csv": sha256(T3F.T3 / "dense_G_detections.csv"),
                              "G/tracks.csv": sha256(G40.G / "tracks.csv")},
            "versions": C.env_versions(), "runtime_s": round(time.time() - t0, 1)}
    (C.TABLES / "t_twin2_meta_phantoms_G.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", meta["runtime_s"], "s")
    logf.close()


if __name__ == "__main__":
    main()
