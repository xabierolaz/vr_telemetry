# -*- coding: utf-8 -*-
"""S73 (agent T3) - 'dense_G' twin feed: the twin fed with agent G's defensible perception chain.

The twin of agents T/T2 (s30-s38) is fed with S2's 'dense' feed (s2_twin_recalc.build_timelines): the authors'
mount and df_sync (common.FLIGHTS_CFG: 0/30/0/90 frames), A4 geolocation with the authors' hand-drawn ROW gate and
association to the NEAREST surveyed support; its true frustum also uses the authors' mount and df_sync.
Agent G (s40-s49, README_G_geoloc.md) replaced that chain by the one that goes into the paper. This script builds
the twin timelines with G's chain, reusing G's code (s40_geo_core: pose, project_supports, associate_reprojection,
box_type_rule, geolocate, r95_authors) and G's calibration file (G/calib/mount_calib.json), without modifying them:

  * clock         : every 5 Hz tick of S1 (video frame f of dense_candidates_5hz.json); the pose of frame f is
                    trajectory row f + dt_G with ONE ground-truth-free offset per flight (s42: 38/31/40/35 frames,
                    ~0.6 s). Tick time t = t_rel_s of that row. Ticks whose row f + dt_G falls beyond the end of
                    the trajectory are dropped (G's pose() clamps them; a clamped pose would freeze the clock).
  * mount         : G's flight-held-out mount 'C2_heldout' (pitch from the horizon, yaw fitted on the other flights;
                    M_1 receives the corridor-A payload yaw, cross-payload) - mount_calib.json:heldout_yaw_hz.
  * geolocation   : A4 base contact for BOTH detectors (G's PRIMARY 'A4_full'), the authors' horizon/range gate
                    (ray_down >= 0.18, 18 m <= d <= 215 m), NO geofence.
  * primary obs   : one per tick, among horizon/range-gated boxes, YOLOE preferred (s45 'is_primary_frame').
  * identity      : reprojection, tau = 3 deg (s40.associate_reprojection under C2). Unassociated primary boxes
                    are counted and kept apart (feed 'unassoc'); they are never forced onto a support.
  * true frustum  : Eq. (3) (4 deg margin, support at mid-height) evaluated with the SAME mount and the SAME synced
                    pose (row f + dt_G); the twin's ground-side frustum uses the same geometry (s30.vis_from_geom).
Feeds in the returned timelines (same structure as s30.build_timelines, so s30-s38 run unchanged):
  'dense'    -> dense_G (primary obs associated by reprojection, tau = 3 deg)
  'dense_g'  -> dense_G and error <= r95_authors(d) (the analogue of S2's r95-gated association, for s37's factor)
  tl['unassoc'] (list, not a feed) -> primary obs that pass the gate but are associated with no support
             (tick index, lat, lon, d_h, detector, conf): input to s75 (phantom entities)
Checks (logged to T3/s73.log, written to T3/dense_G_checks.json):
  (1) the feed reproduces G's counts: 224 associated of 612 primary frames, 9 passes, 3 flights, and the box-level
      identities / positions of G/geo_obs.csv (frameset dense5hz, config C2_heldout, geom A4_full);
  (2) the vectorised frustum (s30.cam_geometry / vis_from_geom) equals GeoProjector.frustum_visibility_3d tick by tick;
  (3) seconds in the true frustum and ticks with a detection per support vs G's tables/t_geo_discovery.csv (C2_heldout).
Usage: PY s73_twinG_feed.py [--force]       (from evidence_20261028/scripts/)
Outputs: local_data/evidence_20261028/T3/timelines_G.pkl, T3/dense_G_detections.csv, T3/dense_G_checks.json, T3/s73.log
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import s30_twin2_core as C  # noqa: E402
import s40_geo_core as G40  # noqa: E402
from common import FLIGHT_ORDER, FLIGHTS_CFG, HEAVY, GeoProjector, dist_2d_m, load_gt, load_traj, sha256  # noqa: E402

T3 = HEAVY / "T3"
EVID_TABLES = C.TABLES      # evidence_20261028/tables (captured before any staging redirect)
EVID_FIGS = C.FIGS
CACHE = T3 / "timelines_G.pkl"
TAU = G40.TAU_H_DEG      # 3 deg, declared by G before looking at errors


def g_calibration():
    cal = json.loads((G40.G / "calib" / "mount_calib.json").read_text(encoding="utf-8"))
    mount = {f: (float(cal["heldout_yaw_hz"][f]["mount_yaw"]), float(cal["heldout_yaw_hz"][f]["mount_pitch"])) for f in FLIGHT_ORDER}
    dt = {f: int(cal["dt_frames_gtfree"][f]) for f in FLIGHT_ORDER}
    return mount, dt, cal


def build_timelines_G(force=False, log=print):
    """Timelines with G's chain (see module docstring); same keys as s30.build_timelines plus G-specific extras."""
    T3.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and not force:
        with CACHE.open("rb") as f:
            return pickle.load(f)
    t0 = time.time()
    mount, dt, _ = g_calibration()
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))
    gts_all = load_gt()
    TL, det_rows = [], []
    for fid in FLIGHT_ORDER:
        fcfg = FLIGHTS_CFG[fid]; corr = fcfg["corridor"]
        fcfg_G = dict(fcfg, mount=(mount[fid][0], mount[fid][1], 0.0), df_sync=dt[fid])
        traj = load_traj(fid); n_rows = len(traj)
        g = [x for x in gts_all if x["corridor"] == corr]
        pids = [x["id"] for x in g]
        frames_all = sorted(int(k) for k in dense[fid])
        frames = [fr for fr in frames_all if fr + dt[fid] <= n_rows - 1]
        n_drop = len(frames_all) - len(frames)
        rows = np.array([fr + dt[fid] for fr in frames])
        n, P = len(frames), len(g)
        t = np.array([traj[i]["t_rel_s"] for i in rows])
        assert np.all(np.diff(t) > 0), fid
        F = np.zeros((n, P), bool); Fg = np.zeros((n, P), bool); R95 = np.full((n, P), np.nan)
        unassoc = []          # (tick index, lat, lon, d_h, detector, conf)
        for si, fr in enumerate(frames):
            rec = dense[fid][str(fr)]
            cands = rec["candidates"]
            if not cands:
                continue
            H, W = rec["H"], rec["W"]
            p = G40.pose(fid, fr, dt[fid])
            proj = G40.project_supports(p, mount[fid], G40.GT_BY_CORR[corr], H, W)
            gated = []
            for c in cands:
                det = "YOLOE-26s-seg" if "YOLOE" in c[0] else "YOLOv11n-LOFO"
                xyxy = c[2:6]
                bt = G40.box_type_rule("full", c[0], xyxy, H)
                geo = G40.geolocate(xyxy, bt, p, mount[fid], fcfg["terrain_msl"], fcfg["h_top_m"], H, W, "A4")
                if geo is None or not geo["hr_gate"]:
                    continue
                a = G40.associate_reprojection(xyxy, proj, H, TAU, TAU)
                gated.append(dict(det=det, conf=float(c[1]), xyxy=xyxy, geo=geo, a=a))
            if not gated:
                continue
            ye = [x for x in gated if x["det"] == "YOLOE-26s-seg"]
            prim = ye[0] if ye else gated[0]          # s45: first hr-gated YOLOE box, else first hr-gated box
            for x in gated:
                aid = x["a"]["assoc_id"]
                err = G40.err_to(x["geo"]["lat"], x["geo"]["lon"], aid) if aid else float("nan")
                det_rows.append({"flight_id": fid, "frame": fr, "pose_row": int(rows[si]), "t_rel_s": round(float(t[si]), 3),
                                 "detector": x["det"], "conf": round(x["conf"], 4), "is_primary": x is prim,
                                 "lat": round(x["geo"]["lat"], 7), "lon": round(x["geo"]["lon"], 7), "d_h": round(x["geo"]["d_h"], 2),
                                 "id_reproj_tau3": aid, "ambiguous": bool(x["a"]["ambiguous"]),
                                 "err_id_m": round(err, 3) if aid else "", "r95_authors": round(G40.r95_authors(x["geo"]["d_h"]), 3)})
            aid = prim["a"]["assoc_id"]
            if aid:
                j = pids.index(aid)
                F[si, j] = True
                r95 = G40.r95_authors(prim["geo"]["d_h"])
                R95[si, j] = r95
                if G40.err_to(prim["geo"]["lat"], prim["geo"]["lon"], aid) <= r95:
                    Fg[si, j] = True
            else:
                unassoc.append((si, prim["geo"]["lat"], prim["geo"]["lon"], prim["geo"]["d_h"], prim["det"], prim["conf"]))
        geom_s = C.cam_geometry(traj, rows, g, fcfg_G)
        geom_u = C.cam_geometry(traj, np.clip(np.array(frames), 0, n_rows - 1), g, fcfg_G)
        V = C.vis_from_geom(geom_s, 4.0)
        pose_t = np.array([[traj[min(n_rows - 1, r + 3 * k)]["t_rel_s"] for k in range(4)] for r in rows])
        TL.append(dict(fid=fid, pids=pids, t=t, V=V, D=geom_s["D2"], pose_t=pose_t, rows=rows,
                       rows_unsync=np.clip(np.array(frames), 0, n_rows - 1), geom={"synced": geom_s, "unsync": geom_u},
                       D_unsync=geom_u["D2"], R95=R95, df_sync=dt[fid], frames=np.array(frames), n_dropped_end=n_drop,
                       mount_G=mount[fid], feeds={"dense": F, "dense_g": Fg}, unassoc=unassoc,
                       corridor=corr, h_top_m=fcfg["h_top_m"], terrain_msl=fcfg["terrain_msl"]))
        log(f"{fid}: ticks {n} (dropped at end {n_drop}), mount {mount[fid]}, dt {dt[fid]} fr; "
            f"assoc ticks {int(F.any(1).sum())}, unassoc ticks {len(unassoc)}")
    with CACHE.open("wb") as f:
        pickle.dump(TL, f)
    with (T3 / "dense_G_detections.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(det_rows[0])); w.writeheader(); w.writerows(det_rows)
    log(f"timelines_G built in {time.time() - t0:.1f} s")
    return TL


STAGE_INPUTS = ("t_channel_calibration.json", "t_ue58_frame_time_measured.csv")


def stage_core(name, log=print):
    """Point the (unmodified) s30 core at the dense_G timelines and at a private staging area, so that the s36/s37/s38
    logic runs verbatim without touching any existing output. Returns the staging directory."""
    import shutil
    st = T3 / f"stage_{name}"
    (st / "tables").mkdir(parents=True, exist_ok=True); (st / "figures").mkdir(parents=True, exist_ok=True)
    for fn in STAGE_INPUTS:                      # read-only inputs the T2 scripts look for in C.TABLES
        shutil.copy2(C.TABLES / fn, st / "tables" / fn)
    C.build_timelines = lambda force=False, log=log: build_timelines_G(log=log)
    C.TABLES = st / "tables"; C.FIGS = st / "figures"; C.TDIR = st
    return st


def publish(st, script, log=print):
    """Copy every output of the staging area to evidence_20261028/{tables,figures} with the suffix _G (never touches
    a file without that suffix). The '% generated by ...' header of .tex files is rewritten to name this script."""
    import shutil
    out = []
    for sub, dest in (("tables", EVID_TABLES), ("figures", EVID_FIGS)):
        for p in sorted((st / sub).iterdir()):
            if p.name in STAGE_INPUTS or not p.is_file():
                continue
            q = dest / f"{p.stem}_G{p.suffix}"
            if p.suffix == ".tex":
                txt = p.read_text(encoding="utf-8")
                txt = txt.replace("% generated by evidence_20261028/scripts/", f"% generated by evidence_20261028/scripts/{script} (dense_G feed) via ", 1)
                q.write_text(txt, encoding="utf-8")
            else:
                shutil.copy2(p, q)
            out.append(str(q.relative_to(EVID_TABLES.parent)))
    log("published:", out)
    return out


def checks(TL, log):
    import pandas as pd
    out = {}
    det = pd.read_csv(T3 / "dense_G_detections.csv")
    prim = det[det.is_primary]
    ass = prim[prim.id_reproj_tau3.notna() & (prim.id_reproj_tau3 != "")]
    passes = ass.groupby(["flight_id", "id_reproj_tau3"]).size()
    out["primary_frames"] = int(len(prim)); out["associated_primary"] = int(len(ass))
    out["passes"] = int(len(passes)); out["flights_with_assoc"] = int(ass.flight_id.nunique())
    out["passes_detail"] = {f"{a}:{b}": int(v) for (a, b), v in passes.items()}
    out["median_err_assoc_m"] = float(ass.err_id_m.median())
    feed_ticks = int(sum(tl["feeds"]["dense"].sum() for tl in TL)); unas = int(sum(len(tl["unassoc"]) for tl in TL))
    out["feed_assoc_ticks"] = feed_ticks; out["feed_unassoc_ticks"] = unas
    # agreement with G's geo_obs.csv (primary rows, C2_heldout, A4_full)
    o = pd.read_csv(G40.G / "geo_obs.csv", low_memory=False)
    o = o[(o.frameset == "dense5hz") & (o.config == "C2_heldout") & (o.geom == "A4_full") & o.is_primary_frame]
    o = o.assign(id=o.id_C2.fillna("")); m = prim.assign(id=prim.id_reproj_tau3.fillna(""))
    j = o.merge(m, on=["flight_id", "frame"], how="outer", suffixes=("_G", "_T3"), indicator=True)
    out["geo_obs_rows_G"] = int(len(o)); out["merge_both"] = int((j._merge == "both").sum())
    out["only_in_G"] = int((j._merge == "left_only").sum()); out["only_in_T3"] = int((j._merge == "right_only").sum())
    b = j[j._merge == "both"]
    out["identity_mismatch"] = int((b.id_G != b.id_T3).sum())
    out["detector_mismatch"] = int((b.detector_G != b.detector_T3).sum())
    out["max_pos_diff_m"] = float(max(dist_2d_m(r.lat_G, r.lon_G, r.lat_T3, r.lon_T3)[0] for r in b.itertuples()))
    if out["only_in_G"]:
        out["only_in_G_frames"] = j[j._merge == "left_only"][["flight_id", "frame"]].astype(str).agg(":".join, axis=1).tolist()
    # (2) vectorised frustum == GeoProjector, tick by tick
    mism = {}
    for tl in TL:
        traj = load_traj(tl["fid"]); fcfg = FLIGHTS_CFG[tl["fid"]]
        g = [x for x in load_gt() if x["corridor"] == fcfg["corridor"]]
        bad = 0
        for si, r in enumerate(tl["rows"]):
            pz = traj[r]
            for jj, gg in enumerate(g):
                vis, _ = GeoProjector.frustum_visibility_3d(pz["lat"], pz["lon"], pz["alt_msl"] - fcfg["terrain_msl"], pz["yaw"],
                                                            pz["pitch"], pz["roll"], gg["lat"], gg["lon"], gg["h_top_m"] * 0.5,
                                                            mount_yaw_deg=tl["mount_G"][0], mount_pitch_deg=tl["mount_G"][1],
                                                            mount_roll_deg=0.0, **C.FRUSTUM_KW)
                bad += int(bool(vis) != bool(tl["V"][si, jj]))
        mism[tl["fid"]] = bad
    out["frustum_mismatch_vectorised_vs_GeoProjector"] = mism
    # (3) seconds in the true frustum / ticks with detection vs G's discovery table (C2_heldout)
    disc = pd.read_csv(EVID_TABLES / "t_geo_discovery.csv")
    disc = disc[disc.setting == "C2_heldout"]
    cmp = []
    for tl in TL:
        for jj, pid in enumerate(tl["pids"]):
            r = disc[(disc.flight_id == tl["fid"]) & (disc.support == pid)]
            s_in = round(tl["V"][:, jj].sum() * 12.0 / json.loads(FLIGHTS_CFG[tl["fid"]]["traj"].with_suffix(".meta.json").read_text())["fps"], 1)
            hits = int(tl["feeds"]["dense"][:, jj].sum())
            if len(r) and (r.ticks_in_frustum.iloc[0] > 0 or r.ticks_hit_reproj3.iloc[0] > 0 or hits > 0 or s_in > 0):
                cmp.append({"flight_id": tl["fid"], "support": pid, "s_in_frustum_T3": s_in, "s_in_frustum_G": float(r.s_in_true_frustum.iloc[0]),
                            "ticks_hit_T3": hits, "ticks_hit_G": int(r.ticks_hit_reproj3.iloc[0])})
    out["discovery_vs_G"] = cmp
    out["discovery_max_abs_diff_s"] = float(max(abs(c["s_in_frustum_T3"] - c["s_in_frustum_G"]) for c in cmp))
    out["discovery_hits_equal"] = all(c["ticks_hit_T3"] == c["ticks_hit_G"] for c in cmp)
    # denominators of the twin metrics (support-ticks within 215 m)
    near = sum(int((tl["D"] <= C.D_NEAR).sum()) for tl in TL)
    inF = sum(int((tl["V"] & (tl["D"] <= C.D_NEAR)).sum()) for tl in TL)
    out["U"] = near; out["U_F"] = inF; out["U_O"] = near - inF
    out["n_ticks"] = int(sum(len(tl["t"]) for tl in TL)); out["dropped_end_ticks"] = {tl["fid"]: tl["n_dropped_end"] for tl in TL}
    out["P_D_global_dense_G"] = C.pd_global(TL, "dense")
    out["inputs_sha256"] = {"dense_candidates_5hz.json": sha256(HEAVY / "dense_candidates_5hz.json"),
                            "G/calib/mount_calib.json": sha256(G40.G / "calib" / "mount_calib.json"),
                            "G/geo_obs.csv": sha256(G40.G / "geo_obs.csv"),
                            "tables/t_geo_discovery.csv": sha256(EVID_TABLES / "t_geo_discovery.csv"),
                            "scripts/s40_geo_core.py": sha256(SCRIPTS / "s40_geo_core.py"),
                            "scripts/s30_twin2_core.py": sha256(SCRIPTS / "s30_twin2_core.py")}
    for k, v in out.items():
        if k not in ("discovery_vs_G", "inputs_sha256"):
            log(f"check {k}: {v}")
    for c in cmp:
        log("  discovery", c)
    (T3 / "dense_G_checks.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


def main():
    T3.mkdir(parents=True, exist_ok=True)
    logf = (T3 / "s73.log").open("w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s); logf.write(s + "\n"); logf.flush()
    TL = build_timelines_G(force="--force" in sys.argv, log=log)
    checks(TL, log)
    logf.close()


if __name__ == "__main__":
    main()
