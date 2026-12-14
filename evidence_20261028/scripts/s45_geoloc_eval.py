# -*- coding: utf-8 -*-
"""S45 (agent G) - geolocation re-evaluation with verifiable identity association (F-10, F-11,
F-31, F-32, F-20 tab) on two frame sets:
  dense5hz   : every 5 Hz twin tick of the 4 flights (s1; no hand-picked frames)  -> PRIMARY
  authors619 : the authors' 619 hand-chosen frames (raw_candidate_boxes_619frames.json) -> reproduction

Camera configurations (mount yaw, mount pitch, dt_sync), ONE dt per flight used everywhere (F-32):
  C0_authors        authors' per-flight mount and df_sync (reproduces the paper)
  C1_authors_dtGF   authors' mount, ground-truth-free dt (s42)
  C2_heldout        PRIMARY: pitch from the visible horizon (s44, GT-free), yaw fitted only on the
                    OTHER flights' zero-shot boxes (s43 heldout_yaw_hz), dt GT-free (s42)
  C3_nominal        nominal forward mount (0, -30), dt GT-free
  C4_inverted       the authors' "A1" legacy mount (155, -37) = inverted/erroneous, dt GT-free
  C5_insample_box   in-sample box fit (s43 insample; shows the P1/P2 aliasing), dt GT-free
  + sensitivity variants of C2: yaw/pitch +-1, +-2 deg, dt +-0.2/+-0.5 s
Geometry: A3 (box centre, z=0), A4_authors (YOLOE full / LOFO h/H rule), A4_hfrac (h/H rule both),
  A4_full (box bottom = base contact, both detectors) -> PRIMARY.
Gates (stored as flags, summaries choose): none (PRIMARY), authors' hard-coded ROW, OSM ROW (+-36 m
  around the OSM power=line polyline; corridor B only - OSM has no line for corridor A).
Association: nearest GT (authors) vs identity by reprojection (s40.associate_reprojection) under C2,
  tau = 3 deg declared a priori (sensitivity 1.5 / 5 / 8 deg; 8 deg = natural break of the score
  histogram observed afterwards, 8-15 deg nearly empty; identity under C0 / C1 for agreement).

Output: local_data/evidence_20261028/G/geo_obs.csv (one row per box x config x geometry),
        G/tracks.csv, G/s45_meta.json
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s40_geo_core import (DF_SYNC_AUTHORS, FLIGHT_ORDER, FLIGHTS, FLIGHTS_CFG, G, GT_BY_CORR, HEAVY,  # noqa: E402
                          MOUNT_AUTHORS, MOUNT_INVERTED_LEGACY, MOUNT_NOMINAL_FORWARD, associate_reprojection,
                          box_type_rule, consolidate_tracks, err_to, geolocate, hungarian_tracks, nearest_gt,
                          onboard_corridor_prior_gate, osm_gate, pose, project_supports, r95_authors, sha256, traj_arrays)


def configs():
    cal = json.loads((G / "calib" / "mount_calib.json").read_text())
    dgf = cal["dt_frames_gtfree"]
    C = {}
    C["C0_authors"] = {f: (MOUNT_AUTHORS[f], DF_SYNC_AUTHORS[f]) for f in FLIGHT_ORDER}
    C["C1_authors_dtGF"] = {f: (MOUNT_AUTHORS[f], dgf[f]) for f in FLIGHT_ORDER}
    ho = {f: ((cal["heldout_yaw_hz"][f]["mount_yaw"], cal["heldout_yaw_hz"][f]["mount_pitch"]), dgf[f]) for f in FLIGHT_ORDER}
    C["C2_heldout"] = ho
    C["C3_nominal"] = {f: (MOUNT_NOMINAL_FORWARD, dgf[f]) for f in FLIGHT_ORDER}
    C["C4_inverted"] = {f: (MOUNT_INVERTED_LEGACY, dgf[f]) for f in FLIGHT_ORDER}
    C["C5_insample_box"] = {f: ((cal["insample"][f]["mount_yaw"], cal["insample"][f]["mount_pitch"]) if cal["insample"][f]["n_boxes"]
                                else MOUNT_AUTHORS[f], dgf[f]) for f in FLIGHT_ORDER}
    for dy in (-2, -1, 1, 2):
        C[f"S_yaw{dy:+d}"] = {f: ((m[0] + dy, m[1]), d) for f, (m, d) in ho.items()}
        C[f"S_pitch{dy:+d}"] = {f: ((m[0], m[1] + dy), d) for f, (m, d) in ho.items()}
    for ds in (-0.5, -0.2, 0.2, 0.5):
        C[f"S_dt{ds:+.1f}s"] = {f: (m, d + int(round(ds * traj_arrays(f)["fps"]))) for f, (m, d) in ho.items()}
    return C, cal


GEOMS = [("A3", "authors"), ("A4_authors", "authors"), ("A4_hfrac", "hfrac"), ("A4_full", "full")]
MAIN_CONFIGS = ("C0_authors", "C1_authors_dtGF", "C2_heldout", "C3_nominal", "C4_inverted", "C5_insample_box")


def framesets():
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))
    auth = json.loads((FLIGHTS / "raw_candidate_boxes_619frames.json").read_text(encoding="utf-8"))
    fs = {"dense5hz": [], "authors619": []}
    for fid in FLIGHT_ORDER:
        for fr, rec in sorted(dense[fid].items(), key=lambda kv: int(kv[0])):
            fs["dense5hz"].append((fid, int(fr), rec))
    for k, rec in auth.items():
        fid, fr = k.split(":")
        fs["authors619"].append((fid, int(fr), rec))
    fs["authors619"].sort(key=lambda x: (FLIGHT_ORDER.index(x[0]), x[1]))
    return fs


def main():
    t0 = time.time()
    C, cal = configs()
    fs = framesets()
    out_rows = []
    for fsname, items in fs.items():
        for fid, fr, rec in items:
            cfgf = FLIGHTS_CFG[fid]; corr = cfgf["corridor"]; H, W = rec["H"], rec["W"]
            cands = rec["candidates"]
            if not cands:
                continue
            # identity annotation (box-level, independent of the geolocation variant)
            ids = {}
            for tag, cname, tau in (("C2", "C2_heldout", 3.0), ("C2t15", "C2_heldout", 1.5), ("C2t5", "C2_heldout", 5.0), ("C2t8", "C2_heldout", 8.0),
                                    ("C0", "C0_authors", 3.0), ("C1", "C1_authors_dtGF", 3.0)):
                m, d = C[cname][fid]
                p = pose(fid, fr, d)
                proj = project_supports(p, m, GT_BY_CORR[corr], H, W)
                ids[tag] = [associate_reprojection(c[2:6], proj, H, tau, tau) for c in cands]
            for cname, per in C.items():
                m, d = per[fid]
                p = pose(fid, fr, d)
                geoms = GEOMS if cname in MAIN_CONFIGS else [("A4_full", "full")]
                for ci, c in enumerate(cands):
                    det = "YOLOE-26s-seg" if "YOLOE" in c[0] else "YOLOv11n-LOFO"
                    xyxy = c[2:6]
                    for gname, rule in geoms:
                        bt = c[6] if rule == "authors" and gname != "A3" else box_type_rule(rule, c[0], xyxy, H)
                        # A4 horizon/range gate always evaluated on the A4 ray of the same rule (authors: A3 only on A4-gated boxes)
                        g4 = geolocate(xyxy, bt if gname != "A3" else c[6], p, m, cfgf["terrain_msl"], cfgf["h_top_m"], H, W, "A4")
                        hr = bool(g4 and g4["hr_gate"])
                        g = g4 if gname != "A3" else geolocate(xyxy, "", p, m, cfgf["terrain_msl"], cfgf["h_top_m"], H, W, "A3")
                        if g is None:
                            continue
                        nid, ne = nearest_gt(g["lat"], g["lon"], corr)
                        a = ids["C2"][ci]
                        row = {"frameset": fsname, "flight_id": fid, "corridor": corr, "frame": fr, "t_rel_s": round(p["t_rel_s"], 3),
                               "detector": det, "conf": round(float(c[1]), 4), "x1": round(xyxy[0], 1), "y1": round(xyxy[1], 1),
                               "x2": round(xyxy[2], 1), "y2": round(xyxy[3], 1), "H": H, "h_frac": round((xyxy[3] - xyxy[1]) / H, 4),
                               "config": cname, "mount_yaw": m[0], "mount_pitch": m[1], "dt_frames": d, "geom": gname, "box_type": bt,
                               "lat": round(g["lat"], 7), "lon": round(g["lon"], 7), "d_h": round(g["d_h"], 2), "hr_gate": hr,
                               "row_gate_authors": bool(onboard_corridor_prior_gate(g["lat"], g["lon"], corr)),
                               "osm_gate": osm_gate(g["lat"], g["lon"], corr),
                               "nearest_id": nid, "err_nearest": round(ne, 3),
                               "id_C2": a["assoc_id"], "amb_C2": a["ambiguous"], "npass_C2": a["n_pass"],
                               "score_C2": round(a["nearest_proj_score_deg"], 3) if np.isfinite(a["nearest_proj_score_deg"]) else "",
                               "err_id": round(err_to(g["lat"], g["lon"], a["assoc_id"]), 3) if a["assoc_id"] else "",
                               "id_C2_tau1.5": ids["C2t15"][ci]["assoc_id"], "id_C2_tau5": ids["C2t5"][ci]["assoc_id"],
                               "err_id_tau5": round(err_to(g["lat"], g["lon"], ids["C2t5"][ci]["assoc_id"]), 3) if ids["C2t5"][ci]["assoc_id"] else "",
                               "amb_C2_tau5": ids["C2t5"][ci]["ambiguous"],
                               "id_C2_tau8": ids["C2t8"][ci]["assoc_id"], "amb_C2_tau8": ids["C2t8"][ci]["ambiguous"],
                               "err_id_tau8": round(err_to(g["lat"], g["lon"], ids["C2t8"][ci]["assoc_id"]), 3) if ids["C2t8"][ci]["assoc_id"] else "",
                               "id_C0": ids["C0"][ci]["assoc_id"], "id_C1": ids["C1"][ci]["assoc_id"],
                               "r95_authors": round(r95_authors(g["d_h"]), 3)}
                        out_rows.append(row)
        print(fsname, len(out_rows), f"{time.time() - t0:.0f} s")
    # primary unique-frame flag per (frameset, config, geom): among hr-gated rows, prefer YOLOE (authors' rule)
    key = {}
    for i, r in enumerate(out_rows):
        if r["hr_gate"]:
            k = (r["frameset"], r["config"], r["geom"], r["flight_id"], r["frame"])
            if k not in key or (r["detector"].startswith("YOLOE") and not out_rows[key[k]]["detector"].startswith("YOLOE")):
                key[k] = i
    prim = set(key.values())
    for i, r in enumerate(out_rows):
        r["is_primary_frame"] = i in prim
    G.mkdir(parents=True, exist_ok=True)
    with (G / "geo_obs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)

    # consolidated tracks (blind 35 m clustering, then Hungarian 35 m) for a few settings
    trows = []
    for fsname in ("dense5hz", "authors619"):
        for cname, geom, gate in (("C2_heldout", "A4_full", "none"), ("C2_heldout", "A4_full", "osm_or_none"),
                                  ("C0_authors", "A4_authors", "row_authors"), ("C0_authors", "A4_authors", "none")):
            obs = []
            for r in out_rows:
                if r["frameset"] != fsname or r["config"] != cname or r["geom"] != geom or not r["hr_gate"]:
                    continue
                if gate == "row_authors" and not r["row_gate_authors"]:
                    continue
                if gate == "osm_or_none" and r["osm_gate"] is False:
                    continue
                obs.append({"corridor": r["corridor"], "flight_id": r["flight_id"], "frame": r["frame"], "detector": r["detector"],
                            "lat": r["lat"], "lon": r["lon"], "r95": r["r95_authors"], "id_C2": r["id_C2"]})
            tr = consolidate_tracks(obs)
            ids_by_track = {t["track_id"]: [x["id_C2"] for x in t["members"]] for t in tr}
            for t in hungarian_tracks(tr):
                ids = ids_by_track[t["track_id"]]
                lab = [i for i in ids if i]
                maj = max(set(lab), key=lab.count) if lab else ""
                trows.append({"frameset": fsname, "config": cname, "geom": geom, "gate": gate, **{k: (";".join(v) if isinstance(v, list) else v) for k, v in t.items()},
                              "majority_id_C2": maj, "frac_members_majority": round(lab.count(maj) / len(ids), 3) if lab else 0.0,
                              "err_to_majority_id": round(err_to(t["lat"], t["lon"], maj), 3) if maj else ""})
    with (G / "tracks.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trows[0].keys())); w.writeheader(); w.writerows(trows)
    meta = {"configs": {k: {f: [list(v[0]), v[1]] for f, v in per.items()} for k, per in C.items()},
            "inputs": {"dense_candidates_5hz.json": sha256(HEAVY / "dense_candidates_5hz.json"),
                       "raw_candidate_boxes_619frames.json": sha256(FLIGHTS / "raw_candidate_boxes_619frames.json"),
                       "corridor_ground_truth.csv": sha256(FLIGHTS / "corridor_ground_truth.csv"),
                       "mount_calib.json": sha256(G / "calib" / "mount_calib.json")},
            "n_rows": len(out_rows), "seconds": round(time.time() - t0, 1)}
    (G / "s45_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("done", meta["n_rows"], meta["seconds"])


if __name__ == "__main__":
    main()
