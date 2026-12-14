# -*- coding: utf-8 -*-
"""S155 (agent V5b) - Design of experiments over the uncertain geometric and tuning inputs (REVD-06, REVB-14, REVC-06).

Replaces the one-factor-at-a-time sensitivity of Table 5. Fixed in this docstring before any design point was run.

FACTORS (11; coded x in [-1, 1] <-> physical range; every input is changed EVERYWHERE the model uses it):
  dtA    Delta t_sync of the three Corridor-A flights, at the same relative position u = (x + 1) / 2 inside each flight's
         bootstrap 95 % interval (tables/t_geo_sync.csv, dt_frames_boot95): M_20_1RR [37, 43], M_20_1R [30, 32],
         M_20_1 [36.95, 49.1] trajectory rows (estimates 38 / 31 / 40); rounded to whole rows.
  dtB    Delta t_sync of M_1_LiDAR+RGB inside its bootstrap interval [-62, 70] rows (estimate 35, i.e. -1.67 .. +0.60 s).
         Both offsets act on the pose of every frame (geolocation, tracks, reference and ground frustum, reprojection)
         and on the twin's tick clock (s73 drop rules unchanged).
  hB     Corridor-B tower height h_top in [26, 45] m (nominal 26; the boxes give ~38 m, s146): reference and ground
         frustum (support at mid-height), reprojection.
  dz     terrain elevation of both corridors relative to the take-off reference, [-5, +5] m (no DEM): support base in
         the reference/ground frustum and in reprojection, and the terrain plane of the base-contact geolocation.
  dref   margin delta of the REFERENCE (true) frustum that defines the denominators, [0, 4] deg (nominal: 4 deg in the
         whole-flight twin, 0 deg in the matched task).
  dgs    margin delta of the GROUND-side frustum of the display policies, [0, 8] deg (nominal 4; policy tuning).
  fov    vertical field of view, 77 deg x [0.95, 1.05] (no intrinsics): geolocation rays, reprojection, both frusta.
  pitch  camera mount pitch offset added to every flight's held-out pitch, [-2, +2] deg (horizon estimate).
  rid    ON-BOARD identity radius, [25, 75] m (nominal 35): gate of the blind track consolidation (s40.consolidate_tracks).
  rsc    SCORING gate, [25, 75] m (nominal 35): Hungarian track -> support gate and duplicate / phantom boundary
         (s83.hungarian_two_stage, s83.build_tracks, blind consolidation of the matched task). A definition of the
         measure, kept separate from rid so that its (definitional) effect on the phantom share is not attributed to rid.
         (A first pass with a single radius for both and 128 runs was superseded: V5b/doe_v1_10factors/.)
  gwarn  existence-filter warning threshold gamma_warn, [0.5, 0.95] (nominal 0.5; only the Bernoulli/persistence filters).
DESIGN: Latin hypercube, n = 192, d = 11 (scipy.stats.qmc.LatinHypercube, optimization 'random-cd'); 20 candidates with
  seeds 155155 + i, the one with the smallest maximum |correlation| among the 66 columns of the main-effects +
  two-factor-interaction model matrix is kept. Plus run 0 = the nominal point (verification against s84 and V4), and
  32 VALIDATION runs (193-224) from an independent Latin hypercube (seed 155999, no optimisation), used only to check
  the metamodel out of sample.
OUTPUTS PER RUN (C2 stress link Ccal: p = 0.0579, T_B = 2.392 s; 50 CRN replicates, the s84 / V4 seeds):
  whole-flight twin (s83 sim_blind/score, s140 run_condition): three-state rule UNW, NUIS, UNW_loss and live confirmation;
  hold-last UNW; Bernoulli UNW / NUIS / OOFA / DEL; U_F; tracks / phantoms; phantom share of the displayed proxy time
  within 215 m (rule, s83.display_tracks); unsupported display PH (rule); break-even a* rule / hold-last (d = 1).
  matched task (12 neutral clips, the V4 rollouts and detections, NO re-decoding): recall of twin, H.264 and H.265 at
  500 kbps with blind tracks + 1 s memory (B/W1) and gate 3 deg + latest (R3/W0); paired differences twin - video.
Usage (from evidence_20261028/scripts):  PY s155_v5b_doe.py design
                                         PY s155_v5b_doe.py twin  [--runs a:b]
                                         PY s155_v5b_doe.py task  [--runs a:b]
Outputs: tables/t_v5b_doe_design.csv, t_v5b_doe_design_quality.json; local_data/evidence_20261028/V5b/doe/
  twin_<run>.json, task_<run>.json, feed_w*/ (scratch), s155_*.log
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import common  # noqa: E402
from common import EVID, FLIGHT_ORDER, FLIGHTS_CFG, HEAVY, load_traj  # noqa: E402

V5B = HEAVY / "V5b"
DOE = V5B / "doe"
TABLES = EVID / "tables"
N_RUN = 192
SEED = 155155
FACTORS = ["dtA", "dtB", "hB", "dz", "dref", "dgs", "fov", "pitch", "rid", "rsc", "gwarn"]
RANGES = {"dtA": (0.0, 1.0), "dtB": (-62.0, 70.0), "hB": (26.0, 45.0), "dz": (-5.0, 5.0), "dref": (0.0, 4.0),
          "dgs": (0.0, 8.0), "fov": (0.95 * 77.0, 1.05 * 77.0), "pitch": (-2.0, 2.0), "rid": (25.0, 75.0), "rsc": (25.0, 75.0),
          "gwarn": (0.5, 0.95)}
UNITS = {"dtA": "position in the bootstrap CI (0-1)", "dtB": "rows (absolute offset)", "hB": "m", "dz": "m", "dref": "deg",
         "dgs": "deg", "fov": "deg", "pitch": "deg", "rid": "m", "rsc": "m", "gwarn": "-"}
CI_A = {"M_20_1RR": (37.0, 43.0, 38), "M_20_1R": (30.0, 32.0, 31), "M_20_1": (36.95, 49.1, 40)}
NOMINAL = {"dtA": None, "dtB": 35.0, "hB": 26.0, "dz": 0.0, "dref": None, "dgs": 4.0, "fov": 77.0, "pitch": 0.0, "rid": 35.0, "rsc": 35.0, "gwarn": 0.5}


# ----------------------------------------------------------------------------------------------- design
def model_matrix(Xc):
    """Main effects + all two-factor interactions (no intercept), coded units."""
    cols = [Xc[:, i] for i in range(Xc.shape[1])]
    names = list(FACTORS[:Xc.shape[1]])
    for i in range(Xc.shape[1]):
        for j in range(i + 1, Xc.shape[1]):
            cols.append(Xc[:, i] * Xc[:, j]); names.append(f"{FACTORS[i]}:{FACTORS[j]}")
    return np.stack(cols, 1), names


def design():
    from scipy.stats import qmc
    best = None
    for i in range(20):
        U = qmc.LatinHypercube(d=len(FACTORS), optimization="random-cd", seed=SEED + i).random(N_RUN)
        Xc = 2 * U - 1
        M, _ = model_matrix(Xc)
        R = np.corrcoef(M, rowvar=False); np.fill_diagonal(R, 0)
        mc = float(np.abs(R).max()); mm = float(np.abs(np.corrcoef(Xc, rowvar=False) - np.eye(len(FACTORS))).max())
        if best is None or mc < best[0]:
            best = (mc, mm, SEED + i, U)
    mc, mm, sd, U = best
    rows = [{"run": 0, "kind": "nominal", **{f"u_{k}": np.nan for k in FACTORS}, **{f"x_{k}": np.nan for k in FACTORS}}]
    for r in range(N_RUN):
        rec = {"run": r + 1, "kind": "lhs"}
        for j, k in enumerate(FACTORS):
            lo, hi = RANGES[k]
            rec[f"u_{k}"] = float(U[r, j]); rec[f"x_{k}"] = float(2 * U[r, j] - 1); rec[k] = float(lo + U[r, j] * (hi - lo))
        rows.append(rec)
    for k in FACTORS:
        rows[0][k] = NOMINAL[k] if NOMINAL[k] is not None else np.nan
    Uv = qmc.LatinHypercube(d=len(FACTORS), seed=155999).random(32)
    for r in range(32):
        rec = {"run": N_RUN + 1 + r, "kind": "validation"}
        for j, k in enumerate(FACTORS):
            lo, hi = RANGES[k]
            rec[f"u_{k}"] = float(Uv[r, j]); rec[f"x_{k}"] = float(2 * Uv[r, j] - 1); rec[k] = float(lo + Uv[r, j] * (hi - lo))
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "t_v5b_doe_design.csv", index=False, float_format="%.6f")
    q = {"n_runs_lhs": N_RUN, "factors": FACTORS, "ranges": RANGES, "units": UNITS, "seed_chosen": sd,
         "max_abs_corr_main_effects": mm, "max_abs_corr_main_plus_2FI_columns": mc, "candidates": 20,
         "corridor_A_sync_CI_rows": CI_A, "nominal": NOMINAL}
    (TABLES / "t_v5b_doe_design_quality.json").write_text(json.dumps(q, indent=1), encoding="utf-8")
    print(json.dumps(q, indent=1))


def load_design():
    return pd.read_csv(TABLES / "t_v5b_doe_design.csv")


def physical(row):
    """Design row -> physical inputs (dict). Run 0 = nominal."""
    nominal = row["kind"] == "nominal"
    shift = {}
    for f, (lo, hi, est) in CI_A.items():
        shift[f] = 0 if nominal else int(round(lo + float(row["dtA"]) * (hi - lo))) - est
    shift["M_1_LiDAR+RGB"] = 0 if nominal else int(round(float(row["dtB"]))) - 35
    x = {"shift": shift}
    for k in ("hB", "dz", "dgs", "fov", "pitch", "rid", "rsc", "gwarn"):
        x[k] = float(row[k])
    x["dref_twin"] = 4.0 if nominal else float(row["dref"])
    x["dref_task"] = 0.0 if nominal else float(row["dref"])
    return x


# ----------------------------------------------------------------------------------------------- patching
class Patch:
    """Context manager that sets every geometric input of the (unmodified) modules s30 / s40 / s73 / s83 / s131 to the
    values of one design point and restores them afterwards."""

    def __init__(self, x):
        self.x = x

    def __enter__(self):
        import s30_twin2_core as C  # noqa: F401
        import s40_geo_core as G40
        import s73_twinG_feed as T3F
        import s83_twinB_core as B
        import s131_v4_lib as L
        self.mods = (G40, T3F, B, L)
        x = self.x
        if not hasattr(Patch, "_orig"):
            Patch._orig = dict(gcal=T3F.g_calibration, orig_t3=B._ORIG_T3, Lgcal=L.gcal, vfov=G40.VFOV_DEG, kw=dict(common.FRUSTUM_KW),
                               cfg={f: dict(v) for f, v in FLIGHTS_CFG.items()}, gt=[dict(g) for g in G40.GT], load_gt=T3F.load_gt,
                               gate=B.GATE, blind=L.blind, T4=B.T4, heavy=T3F.HEAVY, consolidate=G40.consolidate_tracks)
        o = Patch._orig
        mount0, dt0, cal0 = o["orig_t3"][2]()
        mount = {f: (m[0], m[1] + x["pitch"]) for f, m in mount0.items()}
        dt = {f: int(dt0[f]) + int(x["shift"].get(f, 0)) for f in dt0}
        gc = lambda: (mount, dt, cal0)  # noqa: E731
        T3F.g_calibration = gc
        B._ORIG_T3 = (o["orig_t3"][0], o["orig_t3"][1], gc)
        L.gcal = lambda: (mount, dt)
        G40.VFOV_DEG = x["fov"]
        common.FRUSTUM_KW["vfov_deg"] = x["fov"]
        for f in FLIGHTS_CFG:
            FLIGHTS_CFG[f]["terrain_msl"] = o["cfg"][f]["terrain_msl"] + x["dz"]
            if FLIGHTS_CFG[f]["corridor"] == "B":
                FLIGHTS_CFG[f]["h_top_m"] = x["hB"]
        for g, g0 in zip(G40.GT, o["gt"]):
            g["terrain_msl"] = g0["terrain_msl"] + x["dz"]
            if g["corridor"] == "B":
                g["h_top_m"] = x["hB"]
        hB = x["hB"]

        def load_gt_p():
            out = [dict(g) for g in o["load_gt"]()]
            for g in out:
                g["terrain_msl"] += x["dz"]
                if g["corridor"] == "B":
                    g["h_top_m"] = hB
            return out
        T3F.load_gt = load_gt_p
        B.GATE = x["rsc"]
        rid = x["rid"]; cons0 = o["consolidate"]
        G40.consolidate_tracks = lambda obs, gate_radius_m=35.0, min_obs=3: cons0(obs, gate_radius_m=rid, min_obs=min_obs)
        L.blind = blind_r
        L._proj.cache_clear()
        return self

    def __exit__(self, *a):
        G40, T3F, B, L = self.mods
        o = Patch._orig
        T3F.g_calibration = o["gcal"]; B._ORIG_T3 = o["orig_t3"]; L.gcal = o["Lgcal"]; G40.VFOV_DEG = o["vfov"]
        common.FRUSTUM_KW.clear(); common.FRUSTUM_KW.update(o["kw"])
        for f in FLIGHTS_CFG:
            FLIGHTS_CFG[f].clear(); FLIGHTS_CFG[f].update(o["cfg"][f])
        for g, g0 in zip(G40.GT, o["gt"]):
            g.clear(); g.update(g0)
        T3F.load_gt = o["load_gt"]; B.GATE = o["gate"]; L.blind = o["blind"]; L._proj.cache_clear()
        G40.consolidate_tracks = o["consolidate"]
        B.T4 = o["T4"]; T3F.HEAVY = o["heavy"]
        return False


def blind_r(obs, fid):
    """s131.blind with the design point's radii: consolidation gate rid (via the patched s40.consolidate_tracks) and
    scoring gate rsc (s83.GATE) instead of the literal 35 m."""
    import s40_geo_core as G40
    import s83_twinB_core as B
    corr = FLIGHTS_CFG[fid]["corridor"]
    o = [{"corridor": corr, "flight_id": fid, "frame": i, "detector": pr["det"], "lat": pr["lat"], "lon": pr["lon"],
          "r95": G40.r95_authors(pr["d_h"]), "key": key} for i, (key, pr) in enumerate(obs)]
    if not o:
        return {}, [], []
    trk = G40.consolidate_tracks(o, gate_radius_m=35.0, min_obs=1)          # radius replaced by rid inside Patch
    tracks = [{"lat": t["lat"], "lon": t["lon"], "n_obs": t["n_obs"]} for t in trk]
    sup = G40.GT_BY_CORR[corr]
    assign, D = B.hungarian_two_stage(tracks, sup)
    role, of = [], []
    for j in range(len(tracks)):
        if j in assign:
            role.append("assigned"); of.append(sup[assign[j]]["id"])
        else:
            k = int(np.argmin(D[j]))
            if D[j, k] <= B.GATE:
                role.append("duplicate"); of.append(sup[k]["id"])
            else:
                role.append("phantom"); of.append("")
    key2t = {m["key"]: j for j, t in enumerate(trk) for m in t["members"]}
    return key2t, role, of


# ----------------------------------------------------------------------------------------------- whole-flight twin
def twin_run(x, worker, cal, log=print, feed_override=None):
    """One design point of the whole-flight twin. feed_override(TL, det) may alter the S1 candidates (s159)."""
    import s30_twin2_core as C
    import s73_twinG_feed as T3F
    import s83_twinB_core as B
    import s140_t5_core as K
    import s141_t5_uncertainty as U
    with Patch(x):
        B.T4 = DOE / f"feed_w{worker}"; B.T4.mkdir(parents=True, exist_ok=True)
        if feed_override is not None:
            feed_override()
        TL, det = B.build_feed("p", None, force=True, log=lambda *a: None)
        for tl in TL:
            tl["V"] = C.vis_from_geom(tl["geom"]["synced"], x["dref_twin"])
        B.build_tracks(TL, det, log=lambda *a: None)
        for tl in TL:
            tl["_visV"] = {}
        TLs = B.support_feed_TL(TL)
        pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
        cfg = dict(C.BASE_CFG, margin=x["dgs"], gamma_warn=x["gwarn"])
        sim0 = B.sim_blind(TL, B.lossless(TL), cfg, pdp, PDg, alphas=(0.05,))
        masks = C.channel_T(TL, cal["p"], cal["TB"], C.N_MC)
        sim, acc, un = K.run_condition(TL, masks, sim0, cfg, pdp, PDg)
        disp = B.display_tracks(TL, sim, ["EpiR1"])
        out = {}
        for p, lab in (("EpiR1", "rule"), ("HoldLast", "hold"), ("Bernoulli", "bern")):
            pr = B.per_rollout(acc[p])
            for m in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "live_F_post"):
                out[f"{lab}_{m}"] = float(np.nanmean(pr[m]))
        out["U_F"] = int(acc["EpiR1"]["n_F"][0].sum()); out["U_O"] = int(acc["EpiR1"]["n_O"][0].sum())
        out["n_tracks"] = int(sum(tl["n_tr"] for tl in TL)); out["n_phantom"] = int(sum(tl["role"].count("phantom") for tl in TL))
        out["n_duplicate"] = int(sum(tl["role"].count("duplicate") for tl in TL))
        out["n_assigned"] = int(sum(tl["role"].count("assigned") for tl in TL))
        out["n_primary_obs"] = int(sum(int(tl["Ftr"].sum()) for tl in TL))
        out["phantom_share_215_pct"] = float(np.mean(disp["EpiR1"]["phantom"]["share_of_displayed_215"]))
        out["rule_PH_unwarned_s"] = float((un["EpiR1"]["s_unw"][0].sum(1) + un["EpiR1"]["s_unw"][1].sum(1)).mean())
        R = acc["EpiR1"]["n_F"].shape[0]
        X = K.big_matrix(acc, un, R)
        st = np.array(["supF" if v > 0 else ("supO" if u > 0 else "none") for v, u in zip(acc["EpiR1"]["n_F"][0], acc["EpiR1"]["n_U"][0])]
                      + ["ph"] * un["EpiR1"]["t_sh"][1].shape[1])
        WC, WR = K.weights("point", st, None, R)
        cnt = U.counts(K.weighted_sums(X, WC, WR), R)
        out["breakeven_rule_hold"] = float(U.breakeven(cnt, "EpiR1", "HoldLast", 1.0)[0])
        out["datagram_loss"] = float(np.mean([m[f][0].mean() for m in masks for f in m]))
    return out


# ----------------------------------------------------------------------------------------------- matched task
_PRE = {}


def preload(cid):
    """Everything of one clip that does not depend on the geometry (read once per process)."""
    if cid in _PRE:
        return _PRE[cid]
    import s131_v4_lib as L
    c = L.clip(cid)
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[c["flight"]]
    vid = {}
    for cfg in ("h264", "h265"):
        ll = json.loads((c["out_dir"] / f"det_lossless_{cfg}_500.json").read_text())
        cache = dict(ll["det"]); cache.update(json.loads((c["out_dir"] / f"det_mc_{cfg}_500.json").read_text()))
        R = {}
        for l in (c["out_dir"] / f"mc_{cfg}_500.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r["cond"] in ("lossless", "Ccal"):
                R.setdefault((r["cond"], r["mc"]), r)
        vid[cfg] = (ll, cache, R)
    _PRE[cid] = (c, dense, vid)
    return _PRE[cid]


def task_clip(cid, x, conds=("lossless", "Ccal"), det_override=None):
    """Counts of the matched task for one clip at one design point (twin, h264_500, h265_500; B/W1, B/W0, R3/W0).
    det_override: optional (twin_fn, video_fn) altering candidate lists (s159)."""
    import s134_v4_score as S134
    import s131_v4_lib as L
    c, dense, vid = preload(cid)
    ctx = S134.Ctx(c)
    T = S134.twin_obs(ctx, dense)
    if det_override is not None:
        T = [(f, tv, det_override[0](f, cd), H, W) for f, tv, cd, H, W in T]
    twin_t = np.array([y[1] for y in T])
    h = x["hB"] if c["corridor"] == "B" else None
    Vq, pids = ctx.V(x["dref_task"], 0, h)
    modes = ("R3", "B")
    prims = [ctx.prim(("tw", f), cd, f, H, W, 0) for f, _, cd, H, W in T]
    keys = [f for f, *_ in T]
    items = S134.items_for(ctx, keys, prims, keys, 3840, 2160, modes, 0, h, blind_sig=("twin",))
    rows = []
    for cond in conds:
        for mc in range(L.n_rep(cond)):
            lost = L.channel(cond, c, mc).lost(twin_t)
            res = S134.evaluate(np.where(lost, np.inf, twin_t), twin_t, ctx.tq, items, Vq, pids, modes=modes)
            for (m, mem), (A, SH) in res.items():
                rows.append(dict(clip=cid, stream="twin", cond=cond, mc=mc, ident=m, mem=mem, pairs=int(Vq.sum()), tp=int(A["tp"].sum()),
                                 fa=int(A["fa"].sum()), n=int(A["n"].sum()), inst_fa=int((A["fa"] > 0).sum())))
    for cfg in ("h264", "h265"):
        ll, cache, R = vid[cfg]
        sname = f"{cfg}_500"
        for cond in conds:
            for mc in range(L.n_rep(cond)):
                r = R[(cond, mc)]
                hk = lambda k: r["kh"].get(str(k)) or ll["hash"][k]  # noqa: E731
                keys_v, av_, src = S134.video_obs(r, "5Hz")
                frames = [int(ctx.sf[k]) for k in keys_v]
                hs = [hk(k) for k in keys_v]
                cands = [cache[hh]["M"] if det_override is None else det_override[1](hh, cache[hh]["M"]) for hh in hs]
                prims_v = [ctx.prim(("v", hh), cd, fr_, 1280, 720, 0) for hh, cd, fr_ in zip(hs, cands, frames)]
                sig = (sname, "5Hz", tuple(zip(keys_v, hs)))
                it = S134.items_for(ctx, keys_v, prims_v, frames, 1280, 720, modes, 0, h, blind_sig=sig)
                res = S134.evaluate(av_, src, ctx.tq_disp, it, Vq, pids, modes=modes)
                for (m, mem), (A, SH) in res.items():
                    rows.append(dict(clip=cid, stream=sname, cond=cond, mc=mc, ident=m, mem=mem, pairs=int(Vq.sum()), tp=int(A["tp"].sum()),
                                     fa=int(A["fa"].sum()), n=int(A["n"].sum()), inst_fa=int((A["fa"] > 0).sum())))
    return rows


def task_summary(rows):
    """Pooled recall per stream / mode and paired differences (means over the 50 Ccal replicates)."""
    df = pd.DataFrame(rows)
    out = {}
    for (ident, mem) in (("B", "W1"), ("B", "W0"), ("R3", "W0"), ("R3", "W1")):
        g = df[(df.ident == ident) & (df.mem == mem)]
        for cond in g.cond.unique():
            gg = g[g.cond == cond]
            tp = gg.pivot_table(index="mc", columns="stream", values="tp", aggfunc="sum")
            pr = gg.pivot_table(index="mc", columns="stream", values="pairs", aggfunc="sum")
            tag = f"{ident}{mem}_{cond}"
            for s in ("twin", "h264_500", "h265_500"):
                out[f"recall_{s}_{tag}"] = float((100 * tp[s] / pr[s]).mean())
            for s in ("h264_500", "h265_500"):
                out[f"diff_twin_{s}_{tag}"] = float((100 * (tp["twin"] - tp[s]) / pr["twin"]).mean())
            out[f"pairs_{tag}"] = int(pr["twin"].iloc[0])
            if ident == "B" and mem == "W1":
                fa = gg.pivot_table(index="mc", columns="stream", values="n", aggfunc="sum")
                for s in ("twin", "h264_500", "h265_500"):
                    out[f"shown_{s}_{tag}"] = float(fa[s].mean())
    return out


# ----------------------------------------------------------------------------------------------- drivers
def runs_arg(s, n):
    if not s:
        return list(range(n))
    a, b = s.split(":")
    return list(range(int(a), min(n, int(b))))


def drive(a):
    import s83_twinB_core as B
    import s131_v4_lib as L
    D = load_design()
    DOE.mkdir(parents=True, exist_ok=True)
    fh = (DOE / f"s155_{a.what}_w{a.worker}.log").open("a", encoding="utf-8")

    def log(*m):
        s = " ".join(str(y) for y in m); print(s, flush=True); fh.write(s + "\n"); fh.flush()
    cal = B.calibration(lambda *z: None)
    cids = [c["clip"] for c in L.clips("neutral")]
    for run in runs_arg(a.runs, len(D)):
        f = DOE / f"{a.what}_{run:03d}.json"
        if f.exists():
            continue
        row = D.iloc[run]
        x = physical(row)
        t0 = time.time()
        if a.what == "twin":
            out = twin_run(x, a.worker, cal, log)
        else:
            with Patch(x):
                rows = []
                for cid in cids:
                    rows += task_clip(cid, x)
            out = task_summary(rows)
        out.update(run=int(run), seconds=round(time.time() - t0, 1), x={k: (v if not isinstance(v, dict) else v) for k, v in x.items()})
        f.write_text(json.dumps(out, indent=0, default=float), encoding="utf-8")
        brief = {k: round(v, 3) for k, v in out.items() if k in ("rule_UNW_all", "rule_NUIS_F", "phantom_share_215_pct",
                                                                 "diff_twin_h265_500_BW1_Ccal", "recall_twin_BW1_Ccal")}
        log(f"run {run}: {out['seconds']} s {brief}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["design", "twin", "task"])
    ap.add_argument("--runs", default=""); ap.add_argument("--worker", type=int, default=0)
    a = ap.parse_args()
    if a.what == "design":
        design()
    else:
        drive(a)


if __name__ == "__main__":
    main()
