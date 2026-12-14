# -*- coding: utf-8 -*-
"""S2 - Twin reconciliation recalculation (F-02, F-04, F-05, F-13, F-14, F-15).

Re-implements tools/run_matched_degradation_benchmark.py:656-975 (vectorised over Monte Carlo
rollouts; latency sampling is NOT re-implemented) and checks that the authors' configuration
(variant V0) reproduces their CSV (reproducibility/epistemic_twin_reconciliation_benchmark.csv)
before any change is made. Then changes, one at a time, only what the Agent-5 findings require:

  feed     oracle  : authors' 'channel-isolated' stream (GT support in true frustum == update)
           sparse  : authors' detections (619 hand-picked scan frames, multiflight_detections_lofo.jsonl)
           dense   : REAL detectors run on every 5 Hz tick (S1), geolocated with the authors' A4 ray +
                     ROW gate, associated to the nearest GT support (authors' rule)
           dense_g : as dense, but the association is only accepted if error <= r95(d)
  channel  A  : authors (3 independent GE chains per 5 Hz slot; R=2 copy on an independent chain)
           S  : shared slot chain: pose packets of a 5 Hz cycle and the R=2 copy travel on the SAME
                link slot as the copy-1 obstacle datagram (Agent-5 V1+V2 together)
           T  : physical-time GE (common.TimeGE): one continuous-time realisation per rollout, each
                packet lost iff the link is Bad at its send time (pose at the real 20 Hz pose times,
                obstacle datagram at the tick time, R=2 copy at the tick time = paper's design).
                T_B is given in seconds.
  policies HoldLast, AoI-timeout(tau in {2,5,10,30} s), Epistemic R1, Epistemic R2,
           Bernoulli existence filter with visibility-gated P_D (IPDA-style, Musicki 1994),
           Persistence filter (Rosen, Mason & Leonard, ICRA 2016), both fed with the same R=1
           stream and using the 20 Hz pose packets as heartbeat: a 5 Hz cycle is an observation
           only if a pose packet of that cycle arrived AND the ground frustum (last pose) contains
           the support; then y=1 if an obstacle datagram for it arrived, y=0 otherwise.

Outputs: tables/t_twin_*.csv/.tex and local_data/evidence_20261028/twin_all_results.csv
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (EVID, FLIGHTS_CFG, FLIGHT_ORDER, HEAVY, REPRO, TimeGE, dist_2d_m, frustum,  # noqa: E402
                    ge_mask_authors, geolocate_a4, load_gt, load_traj, sha256)

STEP = 12
DT_STEP = STEP / 58.33
TAU_S = 1.0
K_INT = 3
RET_S = 600.0
N_MC = 50
P_FA = 0.01
LAMBDA_SURV = 1.0 / 600.0


# ----------------------------------------------------------------------------------------------
# Timelines
# ----------------------------------------------------------------------------------------------
def build_timelines():
    gts = load_gt()
    sparse = [json.loads(l) for l in (REPRO / "multiflight_detections_lofo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sparse = [d for d in sparse if d.get("is_primary_frame_obs", True)]
    sp_by = {}
    for d in sparse:
        sp_by.setdefault((d["flight_id"], int(d["frame_idx"])), []).append(d)
    dense_path = HEAVY / "dense_candidates_5hz.json"
    dense = json.loads(dense_path.read_text(encoding="utf-8")) if dense_path.exists() else {}
    dense_rows = []
    TL = []
    for fid in FLIGHT_ORDER:
        cfg = FLIGHTS_CFG[fid]
        traj = load_traj(fid)
        g = [x for x in gts if x["corridor"] == cfg["corridor"]]
        pids = [x["id"] for x in g]
        idxs = list(range(0, len(traj), STEP))
        n = len(idxs)
        V = np.zeros((n, len(g)), bool); D = np.zeros((n, len(g)))
        H_sparse = np.zeros((n, len(g)), bool); H_dense = np.zeros((n, len(g)), bool); H_dense_g = np.zeros((n, len(g)), bool)
        t = np.zeros(n)
        dframe = dense.get(fid, {})
        # dense frames keyed by video frame; pose_idx recorded
        dense_by_pose = {v["pose_idx"]: (int(k), v) for k, v in dframe.items()}
        for si, idx in enumerate(idxs):
            r = traj[idx]
            t[si] = r["t_rel_s"]
            for j, gg in enumerate(g):
                V[si, j] = frustum(r, cfg["terrain_msl"], (cfg["mount"][0], cfg["mount"][1], 0.0), gg["lat"], gg["lon"], gg["h_top_m"] * 0.5)
                D[si, j] = dist_2d_m(r["lat"], r["lon"], gg["lat"], gg["lon"])[0]
            # authors' sparse det window (run_matched_degradation_benchmark.py:714-716)
            for f_win in range(max(0, idx - 6), min(len(traj), idx + 6)):
                for d in sp_by.get((fid, f_win), []):
                    H_sparse[si, pids.index(d["pole_id"])] = True
            # dense: real detectors at this tick, A4 + ROW gate, primary obs = YOLOE if accepted else LOFO
            if idx in dense_by_pose:
                f, rec = dense_by_pose[idx]
                acc = []
                for c in rec["candidates"]:
                    res = geolocate_a4(tuple(c), rec["H"], rec["W"], r, cfg)
                    dense_rows.append({"flight_id": fid, "frame": f, "pose_idx": idx, "t_rel_s": r["t_rel_s"],
                                       "detector": c[0].split(" (")[0], "conf": round(c[1], 4), "box_type": c[6],
                                       "rejected": res.get("rejected"), "lat": res.get("lat"), "lon": res.get("lon"),
                                       "slant": res.get("slant"), "r95": res.get("r95")})
                    if res["rejected"] == "":
                        errs = [dist_2d_m(res["lat"], res["lon"], gg["lat"], gg["lon"])[0] for gg in g]
                        j = int(np.argmin(errs))
                        res["pid"] = pids[j]; res["err"] = errs[j]
                        dense_rows[-1].update({"pole_id": pids[j], "err_m": round(errs[j], 2)})
                        acc.append(res)
                if acc:
                    ye = [a for a in acc if a["detector"] == "YOLOE-26s-seg"]
                    prim = ye[0] if ye else acc[0]
                    H_dense[si, pids.index(prim["pid"])] = True
                    if prim["err"] <= prim["r95"]:
                        H_dense_g[si, pids.index(prim["pid"])] = True
        # 20 Hz pose send times for the physical-time channel: rows idx, idx+3, idx+6, idx+9
        pose_t = np.array([[traj[min(len(traj) - 1, idx + 3 * k)]["t_rel_s"] for k in range(4)] for idx in idxs])
        TL.append(dict(fid=fid, pids=pids, t=t, V=V, D=D, feeds={"oracle": V.copy(), "sparse": H_sparse,
                                                                 "dense": H_dense, "dense_g": H_dense_g}, pose_t=pose_t))
    return TL, dense_rows


# ----------------------------------------------------------------------------------------------
# Channel realisations (per rollout, per flight): copy1 (n,), copy2 (n,), pose (n,4)
# ----------------------------------------------------------------------------------------------
def channel_masks(TL, kind, p_loss, burst, n_mc, seed_extra=0):
    out = []
    if kind in ("A", "S"):
        rng = np.random.default_rng(20261027 + int(p_loss * 1000) * 100 + int(burst))  # :761
        for _ in range(n_mc):
            fm = {}
            for tl in TL:
                n = len(tl["t"])
                c1 = ge_mask_authors(n, p_loss, float(burst), rng)
                c2 = ge_mask_authors(n, p_loss, float(burst), rng)
                pb = (4.0 * burst) if burst > 1 else 1.0
                ps = ge_mask_authors(n * 4, p_loss, pb, rng).reshape(n, 4)
                if kind == "S":
                    c2 = c1.copy()                       # copy 2 of n-k sent in slot n on the same link
                    ps = np.repeat(c1[:, None], 4, 1)     # pose packets share the slot fate
                fm[tl["fid"]] = (c1, c2, ps)
            out.append(fm)
    else:  # physical time, burst = T_B seconds
        rng = np.random.default_rng(77001 + int(p_loss * 1000) * 100 + int(round(burst * 1000)) + seed_extra)
        for _ in range(n_mc):
            fm = {}
            for tl in TL:
                ch = TimeGE(tl["t"][0] - 1.0, tl["t"][-1] + 1.0, p_loss, burst, rng)
                c1 = ch.lost(tl["t"])
                fm[tl["fid"]] = (c1, c1.copy(), ch.lost(tl["pose_t"]))
            out.append(fm)
    return out


POLICIES = ["HoldLast", "AoI2", "AoI5", "AoI10", "AoI30", "EpiR1", "EpiR2", "Bernoulli", "Persistence"]
LIVE, RET, WARN, DROP = 0, 1, 2, 3


def simulate(TL, masks, feed, gamma_warn=0.5, gamma_drop=0.05, lam_surv=LAMBDA_SURV, pd_override=None):
    """Returns dict policy -> dict of per-rollout numerators/denominators."""
    R = len(masks)
    acc = {p: {k: np.zeros(R) for k in ("cont_n", "cont_d", "live_n", "fov_d", "ffr_n", "unw_n", "stale_fov_d",
                                         "oofd_n", "oofa_n", "stale_oof_d", "warn_fov_n", "ttw_sum", "ttw_n", "ep_n")}
           for p in POLICIES}
    # empirical P_D of this feed at p=0 (fraction of post-discovery in-frustum ticks with a hit)
    if pd_override is None:
        hit = den = 0
        for tl in TL:
            F = tl["feeds"][feed]; V = tl["V"]
            disc = np.cumsum(F, 0) > 0
            m = V & disc & (tl["D"] <= 215.0)
            hit += int((F & m).sum()); den += int(m.sum())
        P_D = float(np.clip(hit / max(1, den), 0.05, 0.95))
    else:
        P_D = pd_override
    timing = {p: 0.0 for p in ("Bernoulli", "Persistence", "EpiR1")}
    for tl in TL:
        F = tl["feeds"][feed]; V = tl["V"]; D = tl["D"]; t = tl["t"]
        n, P = V.shape
        C1 = np.stack([m[tl["fid"]][0] for m in masks]); C2 = np.stack([m[tl["fid"]][1] for m in masks])
        PS = np.stack([m[tl["fid"]][2] for m in masks])            # (R, n, 4)
        last_pose_tick = np.zeros(R, int)
        ls1 = np.full((R, P), -np.inf); ls2 = np.full((R, P), -np.inf)   # last seen (R1 feed / R2 feed)
        ev1 = np.zeros((R, P), bool); ev2 = np.zeros((R, P), bool)
        r_b = np.zeros((R, P))                                       # Bernoulli existence prob
        # persistence filter state (log domain): logL (all-exist likelihood), A (sum of earlier-death terms),
        # t_last obs time; posterior = L*S(t) / (A + L*S(t_last))
        pf_logL = np.zeros((R, P)); pf_A = np.zeros((R, P)); pf_tlast = np.zeros((R, P)); pf_on = np.zeros((R, P), bool)
        ep_on = {p: np.zeros((R, P), bool) for p in POLICIES}; ep_t0 = {p: np.zeros((R, P)) for p in POLICIES}
        ep_warned = {p: np.zeros((R, P), bool) for p in POLICIES}
        for si in range(n):
            ts = t[si]
            pose_ok = ~np.all(PS[:, si, :], axis=1)                  # (R,)
            last_pose_tick = np.where(pose_ok, si, last_pose_tick)
            vis_gs = V[last_pose_tick]                                # (R,P) frustum with last received pose
            vis = V[si][None, :].repeat(R, 0)
            c1 = C1[:, si][:, None]
            hit1 = F[si][None, :] & ~c1
            ls1 = np.where(hit1, ts, ls1); ev1 |= hit1
            ls2 = np.where(hit1, ts, ls2); ev2 |= hit1
            if si >= K_INT:
                rec = (C1[:, si - K_INT] & ~C2[:, si])[:, None] & F[si - K_INT][None, :]
                tp = t[si - K_INT]
                ls2 = np.where(rec & (tp > ls2), tp, ls2); ev2 |= rec
            # --- filters (R1 stream + pose heartbeat) ---
            t0c = time.perf_counter()
            obs = pose_ok[:, None] & vis_gs & ev1                      # observation opportunity
            new = hit1 & (r_b == 0)
            r_b = np.where(new, 0.5, r_b)
            r_b = r_b * math.exp(-DT_STEP * lam_surv)
            up_hit = obs & hit1; up_miss = obs & ~hit1
            r_b = np.where(up_hit, r_b * P_D / (r_b * P_D + (1 - r_b) * P_FA + 1e-300), r_b)
            r_b = np.where(up_miss, r_b * (1 - P_D) / (r_b * (1 - P_D) + (1 - r_b) * (1 - P_FA) + 1e-300), r_b)
            timing["Bernoulli"] += time.perf_counter() - t0c
            t0c = time.perf_counter()
            # persistence filter (Rosen 2016) with exponential survival, birth at first detection
            born = hit1 & ~pf_on
            pf_on |= born
            pf_tlast = np.where(born, ts, pf_tlast); pf_logL = np.where(born, 0.0, pf_logL); pf_A = np.where(born, 0.0, pf_A)
            o = (obs & pf_on) & ~born
            if o.any():
                y = hit1
                lp1 = np.where(y, np.log(P_D), np.log(1 - P_D)); lp0 = np.where(y, np.log(P_FA), np.log(1 - P_FA))
                # death in [t_last, ts): mass S(t_last)-S(ts) under the current all-exist likelihood
                S_last = np.exp(-lam_surv * (pf_tlast)); S_now = np.exp(-lam_surv * ts)
                # work relative to birth: use absolute times consistently (common factor cancels)
                newA = (pf_A + np.exp(pf_logL) * (S_last - S_now)) * np.exp(lp0)
                newL = pf_logL + lp1
                pf_A = np.where(o, newA, pf_A); pf_logL = np.where(o, newL, pf_logL); pf_tlast = np.where(o, ts, pf_tlast)
                # renormalise to avoid underflow
                sc = np.maximum(pf_A, np.exp(pf_logL))
                sc = np.where(o & (sc > 0), sc, 1.0)
                pf_A = pf_A / sc; pf_logL = pf_logL - np.log(sc)
            S_t = np.exp(-lam_surv * ts); S_tl = np.exp(-lam_surv * pf_tlast)
            post = np.where(pf_on, np.exp(pf_logL) * S_t / (pf_A + np.exp(pf_logL) * S_tl + 1e-300), 0.0)
            timing["Persistence"] += time.perf_counter() - t0c
            # --- metrics ---
            near = (D[si] <= 215.0)[None, :]
            for pol in POLICIES:
                if pol == "EpiR2":
                    ever, age = ev2, ts - ls2
                else:
                    ever, age = ev1, ts - ls1
                m = ever & near
                if pol == "HoldLast":
                    st = np.full((R, P), LIVE); ret = np.ones((R, P), bool)
                elif pol.startswith("AoI"):
                    tau = float(pol[3:])
                    st = np.where(age > tau, DROP, np.where(age > TAU_S, WARN, LIVE)); ret = age <= tau
                elif pol in ("EpiR1", "EpiR2"):
                    st = np.where(age <= TAU_S, LIVE, np.where(~vis_gs, RET, WARN)); ret = age <= RET_S
                else:
                    pr = r_b if pol == "Bernoulli" else post
                    st = np.where(age <= TAU_S, LIVE, np.where(pr < gamma_drop, DROP, np.where(pr < gamma_warn, WARN, RET)))
                    ret = st != DROP
                a = acc[pol]
                a["cont_n"] += (m & ret).sum(1); a["cont_d"] += m.sum(1)
                mf = m & vis
                a["fov_d"] += mf.sum(1); a["live_n"] += (mf & (age <= TAU_S)).sum(1)
                a["warn_fov_n"] += (mf & (st == WARN)).sum(1)
                sf = mf & (age > TAU_S)
                a["stale_fov_d"] += sf.sum(1); a["ffr_n"] += (sf & (st == LIVE)).sum(1); a["unw_n"] += (sf & (st != WARN)).sum(1)
                so = m & ~vis & (age > TAU_S)
                a["stale_oof_d"] += so.sum(1); a["oofd_n"] += (so & (st == DROP)).sum(1)
                a["oofa_n"] += (so & ((st == DROP) | (st == WARN))).sum(1)
                # time-to-warning inside stale in-frustum episodes
                on = ep_on[pol]
                start = sf & ~on
                ep_t0[pol] = np.where(start, ts, ep_t0[pol]); ep_warned[pol] = np.where(start, False, ep_warned[pol])
                a["ep_n"] += start.sum(1)
                on = sf
                w = on & (st == WARN) & ~ep_warned[pol]
                a["ttw_sum"] += np.where(w, ts - ep_t0[pol], 0).sum(1); a["ttw_n"] += w.sum(1)
                ep_warned[pol] = ep_warned[pol] | w
                ep_on[pol] = on
    return acc, P_D, timing


def summarise(acc):
    out = {}
    for pol, a in acc.items():
        def pct(nk, dk):
            num, den = a[nk], a[dk]
            tot = 100.0 * num.sum() / max(1, den.sum())
            per = 100.0 * num / np.maximum(1, den)
            lo, hi = np.percentile(per, [2.5, 97.5]) if len(per) > 1 else (tot, tot)
            return tot, lo, hi, int(den.sum())
        out[pol] = {
            "continuity": pct("cont_n", "cont_d"), "live_in_fov": pct("live_n", "fov_d"),
            "false_fresh": pct("ffr_n", "stale_fov_d"), "unwarned_stale_fov": pct("unw_n", "stale_fov_d"),
            "oof_drop": pct("oofd_n", "stale_oof_d"), "oof_alarm": pct("oofa_n", "stale_oof_d"),
            "warn_in_fov": pct("warn_fov_n", "fov_d"),
            "episodes": int(a["ep_n"].sum()),
            "warned_episodes_pct": 100.0 * a["ttw_n"].sum() / max(1, a["ep_n"].sum()),
            "mean_time_to_warning_s": float(a["ttw_sum"].sum() / max(1, a["ttw_n"].sum())) if a["ttw_n"].sum() else float("nan"),
        }
    return out


def main():
    t_start = time.time()
    TL, dense_rows = build_timelines()
    print("timelines built", round(time.time() - t_start, 1), "s; N_ticks =", sum(len(x["t"]) for x in TL))
    HEAVY.mkdir(parents=True, exist_ok=True)
    if dense_rows:
        with (HEAVY / "dense_detections_geolocated.csv").open("w", newline="", encoding="utf-8") as f:
            keys = sorted({k for r in dense_rows for k in r})
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(dense_rows)
    # discovery / exposure per support and feed (F-13)
    disc_rows = []
    for tl in TL:
        for j, pid in enumerate(tl["pids"]):
            row = {"flight_id": tl["fid"], "support": pid, "s_in_true_frustum": round(tl["V"][:, j].sum() * DT_STEP, 1)}
            for fd in ("sparse", "dense", "dense_g"):
                H = tl["feeds"][fd][:, j]
                row[f"ticks_hit_{fd}"] = int(H.sum())
                row[f"first_hit_s_{fd}"] = round(float(tl["t"][np.argmax(H)]), 1) if H.any() else ""
                fv = np.argmax(tl["V"][:, j]) if tl["V"][:, j].any() else None
                row[f"delay_first_in_fov_to_first_hit_s_{fd}"] = (round(float(tl["t"][np.argmax(H)] - tl["t"][fv]), 1)
                                                                  if (H.any() and fv is not None) else "")
            if row["s_in_true_frustum"] > 0 or row["ticks_hit_dense"] > 0:
                disc_rows.append(row)
    tdir = EVID / "tables"
    with (tdir / "t_support_discovery_by_feed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(disc_rows[0].keys())); w.writeheader(); w.writerows(disc_rows)

    conds_slot = [(0.0, 1), (0.15, 5), (0.15, 15), (0.30, 15)]
    all_rows = []

    def record(channel, p, burst, feed, summ, P_D, extra=None):
        for pol, s in summ.items():
            row = {"channel": channel, "p_loss": p, "burst": burst, "feed": feed, "policy": pol, "P_D_feed": round(P_D, 3)}
            for k, v in s.items():
                if isinstance(v, tuple):
                    row[k] = round(v[0], 2); row[k + "_ci95"] = f"[{v[1]:.2f}, {v[2]:.2f}]"; row[k + "_den"] = v[3]
                else:
                    row[k] = round(v, 3) if isinstance(v, float) else v
            if extra:
                row.update(extra)
            all_rows.append(row)

    # 1) authors' channel, oracle feed: must reproduce their CSV
    for kind in ("A", "S"):
        for (p, L) in conds_slot:
            masks = channel_masks(TL, kind, p, L, N_MC)
            for feed in ("oracle", "sparse", "dense", "dense_g"):
                if kind == "S" and feed == "sparse":
                    continue
                acc, P_D, timing = simulate(TL, masks, feed)
                record(kind, p, L, feed, summarise(acc), P_D)
            print(f"channel {kind} p={p} L={L} done ({time.time() - t_start:.0f} s)")
    # 2) physical-time channel: T_B matched to the twin's slot bursts and to the video's packet bursts
    for (p, TB) in [(0.0, 1.0), (0.15, 5 / 136.0), (0.15, 5 * DT_STEP), (0.15, 15 * DT_STEP), (0.30, 15 * DT_STEP)]:
        masks = channel_masks(TL, "T", p, TB, N_MC)
        for feed in ("oracle", "dense", "dense_g"):
            acc, P_D, timing = simulate(TL, masks, feed)
            record("T", p, round(TB, 4), feed, summarise(acc), P_D)
        print(f"channel T p={p} T_B={TB:.3f}s done ({time.time() - t_start:.0f} s)")
    # 3) filter threshold / survival sensitivity on the dense feed, shared physical channel p=0.15, T_B=1.03 s
    masks = channel_masks(TL, "T", 0.15, 5 * DT_STEP, N_MC)
    for gw in (0.5, 0.8, 0.95):
        for lam in (1 / 600.0, 1 / 60.0):
            acc, P_D, timing = simulate(TL, masks, "dense", gamma_warn=gw, lam_surv=lam)
            s = summarise(acc)
            record("T_sens", 0.15, round(5 * DT_STEP, 4), "dense", {k: v for k, v in s.items() if k in ("Bernoulli", "Persistence")},
                   P_D, {"gamma_warn": gw, "lambda_surv": round(lam, 5)})
    # timing (cost per tick-entity update, Python/numpy, vectorised over 50 rollouts)
    n_upd = sum(len(x["t"]) * len(x["pids"]) for x in TL) * N_MC
    cost = {k: 1e6 * v / n_upd for k, v in timing.items()}
    keys = []
    for r in all_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (HEAVY / "twin_all_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(all_rows)
    with (tdir / "t_twin_all_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(all_rows)
    meta = {"n_ticks": sum(len(x["t"]) for x in TL), "n_mc": N_MC, "cost_us_per_entity_tick": cost,
            "inputs": {str(p): sha256(p) for p in [REPRO / "multiflight_detections_lofo.jsonl",
                                                    REPRO / "flights" / "corridor_ground_truth.csv",
                                                    HEAVY / "dense_candidates_5hz.json"] + [FLIGHTS_CFG[f]["traj"] for f in FLIGHT_ORDER]},
            "numpy": np.__version__, "runtime_s": round(time.time() - t_start, 1)}
    (tdir / "t_twin_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
