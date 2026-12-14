# -*- coding: utf-8 -*-
"""S49 (agent G) - F-13 support discovery from the data (not the constant 7/13 of
run_matched_degradation_benchmark.py:960), contact sheets for human labelling of P4/P6, and the
SHA-256 manifest of agent G's inputs/outputs.

Discovery, per support x flight, on the 5 Hz tick set of s1 (every tick of every flight):
  * time in the TRUE frustum: GeoProjector.frustum_visibility_3d (Eq. 3, authors' frustum constants),
    support at mid-height, pose of row f + dt with ONE dt per flight (F-32);
  * ticks with a DETECTION: horizon/range-gated box whose identity by reprojection (tau=3 deg; also 8)
    is that support; no geofence;
  * time to first representation = first such tick - first in-frustum tick.
  Settings: C2_heldout (primary) and C0_authors (authors' mount, authors' df_sync for BOTH geolocation and
  frustum - the authors' twin used no offset for the frustum, F-32).
  Also: the authors' nearest-GT association (ROW gate) for comparison.
Contact sheets: every dense tick in M_20_1RR where any association rule (nearest GT, reprojection
C0/C2 at 3 or 8 deg) points to P4 or P6 (plus P1/P2 in M_20_1RR and P9/P10 in M_20_1R where the
reprojection and nearest-GT identities disagree): crop around the box, drawn box, and all reprojected supports
(C2 mount, labelled) -> figures/contact_P4_P6_<k>.png + tables/t_geo_contact_P4_P6_index.csv with an
empty 'human_label' column for the annotator.
Output: tables/t_geo_discovery.csv/.tex, tables/t_geo_effective_sample.csv, figures/contact_P4_P6_*.png,
        tables/t_geo_G_manifest_sha256.csv
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s40_geo_core import (DF_SYNC_AUTHORS, EVID, FIGS, FLIGHT_ORDER, FLIGHTS, FLIGHTS_CFG, G, GT_BY_CORR, HEAVY,  # noqa: E402
                          MOUNT_AUTHORS, PAPER, TABLES, GeoProjector, pose, project_supports, sha256)

FR_KW = dict(vfov_deg=77.0, aspect=2160.0 / 3840.0, d_min_m=18.0, d_max_m=215.0, margin_deg=4.0)


def in_frustum(p, mount, terr_msl, g):
    vis, _ = GeoProjector.frustum_visibility_3d(p["lat"], p["lon"], p["alt_msl"] - terr_msl, p["yaw"], p["pitch"], p["roll"],
                                                g["lat"], g["lon"], g["h_top_m"] * 0.5, mount_yaw_deg=mount[0],
                                                mount_pitch_deg=mount[1], mount_roll_deg=0.0, **FR_KW)
    return bool(vis)


def discovery():
    cal = json.loads((G / "calib" / "mount_calib.json").read_text())
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))
    obs = pd.read_csv(G / "geo_obs.csv", low_memory=False)
    settings = {
        "C2_heldout": ({f: (cal["heldout_yaw_hz"][f]["mount_yaw"], cal["heldout_yaw_hz"][f]["mount_pitch"]) for f in FLIGHT_ORDER},
                       cal["dt_frames_gtfree"]),
        "C0_authors": (MOUNT_AUTHORS, DF_SYNC_AUTHORS),
    }
    rows = []
    for sname, (mounts, dts) in settings.items():
        geom = "A4_full" if sname == "C2_heldout" else "A4_authors"
        o = obs[(obs.frameset == "dense5hz") & (obs.config == sname) & (obs.geom == geom) & obs.hr_gate]
        for fid in FLIGHT_ORDER:
            cfg = FLIGHTS_CFG[fid]; sup = GT_BY_CORR[cfg["corridor"]]
            frames = sorted(int(k) for k in dense[fid])
            tick_dt = 12.0 / json.loads(cfg["traj"].with_suffix(".meta.json").read_text())["fps"]
            vis = {g["id"]: [] for g in sup}
            tt = []
            for fr in frames:
                p = pose(fid, fr, dts[fid]); tt.append(p["t_rel_s"])
                for g in sup:
                    vis[g["id"]].append(in_frustum(p, mounts[fid], cfg["terrain_msl"], g))
            tt = np.array(tt)
            of = o[o.flight_id == fid]
            for g in sup:
                v = np.array(vis[g["id"]])
                r = {"setting": sname, "flight_id": fid, "support": g["id"], "s_in_true_frustum": round(v.sum() * tick_dt, 1),
                     "ticks_in_frustum": int(v.sum())}
                first_vis = tt[v.argmax()] if v.any() else np.nan
                for tag, col in (("reproj3", "id_C2"), ("reproj8", "id_C2_tau8"), ("nearestROW", "nearest_id")):
                    x = of[of[col] == g["id"]]
                    if tag == "nearestROW":
                        x = x[x.row_gate_authors]
                    fr_hit = sorted(set(x.frame))
                    r[f"ticks_hit_{tag}"] = len(fr_hit)
                    if fr_hit:
                        t_hit = float(x[x.frame == fr_hit[0]].t_rel_s.iloc[0])
                        r[f"first_hit_s_{tag}"] = round(t_hit, 2)
                        r[f"delay_first_in_fov_to_hit_s_{tag}"] = round(t_hit - first_vis, 2) if np.isfinite(first_vis) else ""
                        # hits while the support is in the true frustum
                        inv = [v[frames.index(f)] for f in fr_hit]
                        r[f"hits_inside_true_frustum_{tag}"] = int(sum(inv))
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "t_geo_discovery.csv", index=False)
    summ = []
    for (s,), g in df.groupby(["setting"]):
        for tag in ("reproj3", "reproj8", "nearestROW"):
            seen = g[(g.ticks_in_frustum > 0)]
            hit = g[g[f"ticks_hit_{tag}"] > 0]
            sup_hit = sorted(set(hit.support))
            summ.append({"setting": s, "association": tag, "supports_ever_in_true_frustum": len(set(seen.support)),
                         "supports_discovered": len(sup_hit), "supports_discovered_ids": ";".join(sup_hit),
                         "discovered_excluding_P4_P6": len([x for x in sup_hit if x not in ("P4", "P6")]),
                         "flight_support_passes_in_frustum": int(len(seen)), "passes_with_detection": int(len(hit)),
                         "flights_with_detection": int(hit.flight_id.nunique()),
                         "never_detected_in_view_(s_in_frustum)": ";".join(f"{r.flight_id}:{r.support}({r.s_in_true_frustum}s)" for r in seen.itertuples() if getattr(r, f"ticks_hit_{tag}") == 0)})
    sm = pd.DataFrame(summ)
    sm.to_csv(TABLES / "t_geo_effective_sample.csv", index=False)
    # LaTeX: primary per-support table
    p = df[df.setting == "C2_heldout"]
    p = p[(p.ticks_in_frustum > 0) | (p.ticks_hit_reproj3 > 0) | (p.ticks_hit_reproj8 > 0)]
    tex = [r"% generated by evidence_20261028/scripts/s49_discovery_contacts.py (C2 held-out mount, one GT-free dt per flight)",
           r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
           r"Flight & Support & s in true frustum & ticks w/ det.\ ($\tau$=3$^\circ$) & ($\tau$=8$^\circ$) & first-in-view$\to$first det.\ (s) & nearest-GT+ROW ticks \\", r"\midrule"]
    for r in p.itertuples():
        dl = getattr(r, "delay_first_in_fov_to_hit_s_reproj3", "")
        dl = "--" if (dl == "" or (isinstance(dl, float) and math.isnan(dl))) else dl
        tex.append(f"{r.flight_id.replace('_', chr(92) + '_')} & {r.support.replace('_', chr(92) + '_')} & {r.s_in_true_frustum} & {r.ticks_hit_reproj3} & {r.ticks_hit_reproj8} & {dl} & {r.ticks_hit_nearestROW} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "t_geo_discovery.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return df, sm


def contact_sheets(fid="M_20_1RR", ids=("P4", "P6"), tag="P4_P6", only_disagreement=False):
    obs = pd.read_csv(G / "geo_obs.csv", low_memory=False)
    s2 = pd.read_csv(HEAVY / "dense_detections_geolocated.csv")
    cal = json.loads((G / "calib" / "mount_calib.json").read_text())
    o = obs[(obs.frameset == "dense5hz") & (obs.flight_id == fid) & (obs.geom == "A4_full") & obs.config.isin(["C2_heldout", "C0_authors"])]
    cand = set()
    if only_disagreement:  # boxes where reprojection identity (C2, tau=3) and nearest GT disagree within `ids`
        oc = o[o.config == "C2_heldout"]
        cand |= set(map(tuple, oc[oc.id_C2.isin(ids) & oc.nearest_id.isin(ids) & (oc.id_C2 != oc.nearest_id)][["frame", "detector"]].values))
    else:
        for col in ("id_C2", "id_C2_tau8", "id_C0", "nearest_id"):
            cand |= set(map(tuple, o[o[col].isin(list(ids))][["frame", "detector"]].values))
        cand |= set(map(tuple, s2[(s2.flight_id == fid) & s2.pole_id.isin(list(ids))][["frame", "detector"]].values))
    cand = sorted(cand)
    if not cand:
        return []
    m2 = (cal["heldout_yaw_hz"][fid]["mount_yaw"], cal["heldout_yaw_hz"][fid]["mount_pitch"]); d2 = cal["dt_frames_gtfree"][fid]
    cap = cv2.VideoCapture(str(FLIGHTS_CFG[fid]["video"]))
    tiles, index = [], []
    for k, (fr, det) in enumerate(cand):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr)); ok, img = cap.read()
        if not ok:
            continue
        rr = o[(o.frame == fr) & (o.detector == det) & (o.config == "C2_heldout")]
        if not len(rr):
            continue
        r = rr.iloc[0]
        rc = o[(o.frame == fr) & (o.detector == det) & (o.config == "C0_authors")]
        x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
        for s in project_supports(pose(fid, int(fr), d2), m2, GT_BY_CORR["A"]):
            if s["base"] and s["top"] and -400 < s["base"][0] < 2560 and -400 < s["base"][1] < 4240:
                b = tuple(int(v) for v in s["base"]); t = tuple(int(v) for v in s["top"])
                col = (0, 200, 255) if s["id"] in ids else (255, 255, 255)
                cv2.line(img, t, b, (0, 0, 0), 9); cv2.line(img, t, b, col, 5)
                cv2.circle(img, b, 10, col, -1)
                cv2.putText(img, f"{s['id']} {s['range_h']:.0f}m", (b[0] + 12, b[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 7)
                cv2.putText(img, f"{s['id']} {s['range_h']:.0f}m", (b[0] + 12, b[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 3)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 5)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        half = max(500, int(1.6 * max(x2 - x1, y2 - y1)))
        X0, Y0 = max(0, cx - half), max(0, cy - half)
        crop = img[Y0:min(img.shape[0], cy + half), X0:min(img.shape[1], cx + half)]
        crop = cv2.resize(crop, (600, int(600 * crop.shape[0] / crop.shape[1])))
        crop = cv2.copyMakeBorder(crop, 0, max(0, 640 - crop.shape[0]), 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))[:640]
        lab = (f"#{k} f{fr} {det[:5]} | reproj3:{r.id_C2 if isinstance(r.id_C2, str) else '-'} "
               f"reproj8:{r.id_C2_tau8 if isinstance(r.id_C2_tau8, str) else '-'} nearestGT:{r.nearest_id}")
        crop = cv2.copyMakeBorder(crop, 46, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(crop, lab, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(crop)
        index.append({"tile": k, "frame": int(fr), "detector": det, "t_rel_s": r.t_rel_s, "box_xyxy": f"{x1},{y1},{x2},{y2}",
                      "id_reproj_tau3_C2": r.id_C2 if isinstance(r.id_C2, str) else "", "id_reproj_tau8_C2": r.id_C2_tau8 if isinstance(r.id_C2_tau8, str) else "",
                      "id_reproj_tau3_C0": rc.iloc[0].id_C0 if len(rc) and isinstance(rc.iloc[0].id_C0, str) else "",
                      "nearest_gt_C2": r.nearest_id, "nearest_gt_C0": rc.iloc[0].nearest_id if len(rc) else "",
                      "err_nearest_C0_m": rc.iloc[0].err_nearest if len(rc) else "", "row_gate_C0": bool(rc.iloc[0].row_gate_authors) if len(rc) else "",
                      "human_label": ""})
    cap.release()
    per = 6
    files = []
    for s in range(0, len(tiles), per):
        chunk = tiles[s:s + per]
        while len(chunk) < per:
            chunk.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(chunk[:3]), np.hstack(chunk[3:])])
        fn = FIGS / f"contact_{tag}_{s // per + 1:02d}.png"
        cv2.imwrite(str(fn), sheet); files.append(fn.name)
    pd.DataFrame(index).to_csv(TABLES / f"t_geo_contact_{tag}_index.csv", index=False)
    return files


def manifest():
    paths = []
    for p in sorted((EVID / "scripts").glob("s4[0-9]_*.py")):
        paths.append(("script", p))
    for p in sorted(TABLES.glob("t_geo_*")):
        paths.append(("output_table", p))
    for p in sorted(FIGS.glob("fig_geo_*")) + sorted(FIGS.glob("contact_P*_P*_*.png")):
        paths.append(("output_figure", p))
    for p in [HEAVY / "dense_candidates_5hz.json", HEAVY / "dense_detections_geolocated.csv", FLIGHTS / "raw_candidate_boxes_619frames.json",
              FLIGHTS / "corridor_ground_truth.csv", PAPER / "tools" / "geo_projector.py", PAPER / "tools" / "run_multiflight_evaluation.py",
              EVID / "scripts" / "common.py"] + [FLIGHTS_CFG[f]["traj"] for f in FLIGHT_ORDER] + [FLIGHTS_CFG[f]["traj"].with_suffix(".meta.json") for f in FLIGHT_ORDER]:
        paths.append(("input", p))
    for p in [FLIGHTS_CFG[f]["video"] for f in FLIGHT_ORDER]:
        paths.append(("input_video", p))
    for p in sorted(G.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".csv", ".npz", ".txt"):
            paths.append(("intermediate_G", p))
    with (TABLES / "t_geo_G_manifest_sha256.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["role", "path", "bytes", "sha256"])
        for role, p in paths:
            w.writerow([role, str(p.relative_to(PAPER)), p.stat().st_size, sha256(p)])


def main():
    df, sm = discovery()
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
    print(df[df.setting == "C2_heldout"][[c for c in df.columns if not c.startswith("first_hit")]].to_string())
    print(sm.to_string())
    print(contact_sheets())
    # aliasing between collinear supports: boxes where reprojection and nearest-GT identities disagree
    print(contact_sheets("M_20_1RR", ("P1", "P2"), "P1_P2", only_disagreement=True))
    print(contact_sheets("M_20_1R", ("P9", "P10"), "P9_P10", only_disagreement=True))
    if "--no-manifest" not in sys.argv:
        manifest()


if __name__ == "__main__":
    main()
