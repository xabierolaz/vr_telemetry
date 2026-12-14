#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""s7_corridor_map.py -- Corridor A / B maps: 4 flight trajectories, 13 GT supports,
ROW geofence and per-variant (A1-A4) estimated support positions with their error.

Evidence package 2026-10-28 (vrih_pipeline_b). Real data only:
  * reproducibility/flights/raw_candidate_boxes_619frames.json  (authors' cached detector boxes)
  * reproducibility/flights/trajectory_*.csv                    (flight logs, one row per video frame)
  * reproducibility/flights/corridor_ground_truth.csv           (13 GT supports)
  * reproducibility/multiflight_geolocation_errors.csv          (authors' per-observation errors, used ONLY to verify)
  * reproducibility/pnoa/pnoa_corridor_{a,b}.jpg + .geo.json    (cached PNOA orthophoto exports, EPSG:4326 bbox)

The projection logic is a verbatim re-implementation of
tools/run_multiflight_evaluation.py (copied, not imported, because that module imports
ultralytics and writes into reproducibility/):
  * per-flight config ............................. lines 432-490
  * dist_2d_m ..................................... lines 85-88
  * onboard_corridor_prior_gate (ROW geofence) .... lines 312-334
  * A4 / A3 / A1 / A2 projection + gates + errors . lines 571-690
GeoProjector is imported read-only from tools/geo_projector.py.

Nothing in the package is modified. Outputs go to evidence_20261028/{figures,tables}.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]          # D:\UPNA\papers\vrih_pipeline_b
OUT = PKG / "evidence_20261028"
sys.path.insert(0, str(PKG / "tools"))
from geo_projector import GeoProjector  # noqa: E402  (read-only import)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

FLIGHTS = PKG / "reproducibility" / "flights"
PNOA = PKG / "reproducibility" / "pnoa"
R_EARTH = 6371000.0

# Site-specific values (per-flight configuration, ROW geofence end points) come from the site configuration
# (tools/site_config.py: local_data/site_config.json, or the synthetic example without it).
import site_config  # noqa: E402  (tools/ is on sys.path)
_SITE = site_config.load()

# ---- run_multiflight_evaluation.py:432-490 (per-flight configuration; site configuration, "flights") ----
FLIGHTS_CFG = [
    dict(flight_id=fid, corridor=_f["corridor"], traj=site_config.repo_path(_f["traj"]), terrain_msl=float(_f["terrain_msl"]),
         h_top_m=float(_f["h_top_m"]), mount_cal=tuple(float(x) for x in _f["mount"]), mount_v1_legacy=(155.0, -37.0, 0.0),
         df_sync=int(_f["df_sync"]))
    for fid, _f in ((k, _SITE["flights"][k]) for k in _SITE["flight_order"])
]

# ---- run_multiflight_evaluation.py:312-334 (ROW geofence end points; site configuration, "corridor_gate") ----
ROW = {c: ((g["lat0"], g["lon0"]), (g["lat1"], g["lon1"]), float(g["half_width_m"])) for c, g in _SITE["corridor_gate"].items()}


def dist_2d_m(lat1, lon1, lat2, lon2):  # run_multiflight_evaluation.py:85-88
    dn = math.radians(lat2 - lat1) * R_EARTH
    de = math.radians(lon2 - lon1) * R_EARTH * math.cos(math.radians(lat1))
    return math.hypot(dn, de), dn, de


def onboard_corridor_prior_gate(lat_pred, lon_pred, corridor):  # :312-334
    (lat0, lon0), (lat1, lon1), max_lateral_m = ROW[corridor]
    _, dn_p, de_p = dist_2d_m(lat0, lon0, lat_pred, lon_pred)
    seg_len, dn_s, de_s = dist_2d_m(lat0, lon0, lat1, lon1)
    if seg_len < 1.0:
        return True
    t_proj = (dn_p * dn_s + de_p * de_s) / (seg_len * seg_len)
    if t_proj < -0.02 or t_proj > 1.02:
        return False
    perp_m = abs(dn_p * de_s - de_p * dn_s) / seg_len
    return perp_m <= max_lateral_m


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def offset(lat, lon, n_m, e_m):
    return (lat + math.degrees(n_m / R_EARTH),
            lon + math.degrees(e_m / (R_EARTH * math.cos(math.radians(lat)))))


def project_all():
    gt_rows = list(csv.DictReader((FLIGHTS / "corridor_ground_truth.csv").open(encoding="utf-8")))
    for g in gt_rows:
        g["lat"] = float(g["lat"]); g["lon"] = float(g["lon"])
    gt_full = {c: [g for g in gt_rows if g["corridor"] == c] for c in "AB"}
    # run_multiflight_evaluation.py:420-422: A2 scores against 4 poles only; corridor B uses gt_b_all[:1]
    gt_4 = {"A": [g for g in gt_rows if g["id"] in {"P1", "P2", "P3", "P4"}], "B": gt_full["B"][:1]}

    raw = json.loads((FLIGHTS / "raw_candidate_boxes_619frames.json").read_text(encoding="utf-8"))
    rows, trajs, funnel = [], {}, {"raw": 0, "range_gate_rejected": 0, "row_gate_rejected": 0, "accepted": 0}
    for cfg in FLIGHTS_CFG:
        fid, corr = cfg["flight_id"], cfg["corridor"]
        traj = list(csv.DictReader((FLIGHTS / cfg["traj"]).open(encoding="utf-8")))
        trajs[fid] = np.array([[float(r["lat"]), float(r["lon"])] for r in traj])
        keys = sorted((k for k in raw if k.split(":")[0] == fid), key=lambda k: int(k.split(":")[1]))
        for key in keys:
            fidx = int(key.split(":")[1])
            t_idx = max(0, min(len(traj) - 1, fidx + cfg["df_sync"]))
            r = traj[t_idx]
            dlat, dlon, dalt = float(r["lat"]), float(r["lon"]), float(r["alt_msl"])
            dyaw, dpitch, droll = float(r["yaw"]), float(r["pitch"]), float(r["roll"])
            alt_agl = dalt - cfg["terrain_msl"]
            H, W = raw[key]["H"], raw[key]["W"]
            for det_model, conf, x1, y1, x2, y2, btype in [tuple(c) for c in raw[key]["candidates"]]:
                funnel["raw"] += 1
                u_c, v_c, v_bot = (x1 + x2) / 2.0, (y1 + y2) / 2.0, y2
                v_use, h_eff = (v_bot, 0.0) if btype == "full_box" else (v_c, cfg["h_top_m"])
                common = dict(image_height=H, image_width=W, drone_yaw_deg=dyaw, drone_pitch_deg=dpitch,
                              drone_roll_deg=droll, camera_vfov_deg=77.0, mount_roll_deg=0.0)
                p_a4 = GeoProjector.pixel_to_ground_offset_m(
                    v_use, u_c, alt_agl_m=max(2.0, alt_agl - h_eff), mount_pitch_deg=cfg["mount_cal"][1],
                    mount_yaw_deg=cfg["mount_cal"][0], max_range_m=220.0, **common)
                if p_a4 is None or float(p_a4["ray_down"]) < 0.18 or not (18.0 <= float(p_a4["distance_m"]) <= 215.0):
                    funnel["range_gate_rejected"] += 1
                    continue
                slant = float(p_a4["distance_m"])
                lat4, lon4 = offset(dlat, dlon, p_a4["north_m"], p_a4["east_m"])
                p_a3 = GeoProjector.pixel_to_ground_offset_m(
                    v_c, u_c, alt_agl_m=alt_agl, mount_pitch_deg=cfg["mount_cal"][1],
                    mount_yaw_deg=cfg["mount_cal"][0], max_range_m=280.0, **common)
                row_ok = onboard_corridor_prior_gate(lat4, lon4, corr)
                det = "YOLOE-26s-seg" if "YOLOE" in det_model else "YOLOv11n-LOFO"
                base = dict(flight_id=fid, corridor=corr, frame_idx=fidx, pose_idx=t_idx,
                            t_rel_s=round(float(r["t_rel_s"]), 3), detector=det, box_type=btype,
                            confidence=round(conf, 3), slant_range_m=round(slant, 2),
                            uav_lat=dlat, uav_lon=dlon, passed_row_gate=row_ok)

                def add(variant, lat, lon, gts, gt_set):
                    best = min(((dist_2d_m(lat, lon, g["lat"], g["lon"])[0], g) for g in gts), key=lambda x: x[0])
                    rows.append({**base, "variant": variant, "est_lat": round(lat, 7), "est_lon": round(lon, 7),
                                 "matched_gt_id": best[1]["id"], "gt_set": gt_set, "err_m": round(best[0], 2)})

                if not row_ok:
                    funnel["row_gate_rejected"] += 1
                    add("A4_rejected_by_ROW", lat4, lon4, gt_full[corr], "13")
                    continue
                funnel["accepted"] += 1
                p_a1 = GeoProjector.pixel_to_ground_offset_m(
                    v_c, u_c, alt_agl_m=alt_agl, mount_pitch_deg=cfg["mount_v1_legacy"][1],
                    mount_yaw_deg=cfg["mount_v1_legacy"][0], max_range_m=280.0, **common)
                if p_a1 is not None:
                    add("A1", *offset(dlat, dlon, p_a1["north_m"], p_a1["east_m"]), gt_4[corr], "4")
                if p_a3 is not None:
                    lat3, lon3 = offset(dlat, dlon, p_a3["north_m"], p_a3["east_m"])
                    add("A2", lat3, lon3, gt_4[corr], "4")
                    add("A3", lat3, lon3, gt_full[corr], "13")
                add("A4", lat4, lon4, gt_full[corr], "13")
    return rows, trajs, gt_rows, funnel


def verify(rows):
    ref = list(csv.DictReader((PKG / "reproducibility" / "multiflight_geolocation_errors.csv").open(encoding="utf-8")))
    col = {"A1": "err_a1_legacy_m", "A2": "err_a2_4pole_z0_m", "A3": "err_a3_13pole_z0_m", "A4": "err_a4_proposed_m"}
    mine = {(r["flight_id"], r["frame_idx"], r["detector"], r["variant"]): r for r in rows}
    out = {}
    for v, c in col.items():
        diffs, n_ref, missing = [], 0, 0
        for rr in ref:
            if rr[c] in ("", "None"):
                continue
            n_ref += 1
            k = (rr["flight_id"], int(rr["frame_idx"]), rr["detector"], v)
            if k not in mine:
                missing += 1
                continue
            d = abs(mine[k]["err_m"] - float(rr[c]))
            mine[k]["authors_err_m"] = float(rr[c])
            diffs.append(d)
            if v == "A4":
                mine[k]["authors_pole_id"] = rr["pole_id"]
        n_mine = sum(1 for r in rows if r["variant"] == v)
        out[v] = dict(n_authors=n_ref, n_recomputed=n_mine, n_matched=len(diffs), n_missing=missing,
                      max_abs_diff_m=round(max(diffs), 4) if diffs else None)
    # A4 latitude/longitude check
    dl = []
    for rr in ref:
        k = (rr["flight_id"], int(rr["frame_idx"]), rr["detector"], "A4")
        if k in mine:
            dl.append(dist_2d_m(float(rr["inferred_lat"]), float(rr["inferred_lon"]), mine[k]["est_lat"], mine[k]["est_lon"])[0])
    out["A4_position_max_diff_m"] = round(max(dl), 3) if dl else None
    return out


def ortho(c):
    meta = json.loads((PNOA / f"pnoa_corridor_{c.lower()}.geo.json").read_text(encoding="utf-8"))
    lon0, lat0, lon1, lat1 = meta["bbox"]
    return np.asarray(Image.open(PNOA / f"pnoa_corridor_{c.lower()}.jpg").convert("RGB")), (lon0, lon1, lat0, lat1)


def row_polygon(c):
    (la0, lo0), (la1, lo1), w = ROW[c]
    seg, dn, de = dist_2d_m(la0, lo0, la1, lo1)
    un, ue = dn / seg, de / seg
    pn, pe = -ue, un
    pts = []
    for t, s in ((-0.02, 1), (1.02, 1), (1.02, -1), (-0.02, -1), (-0.02, 1)):
        pts.append(offset(la0, lo0, t * dn + s * w * pn, t * de + s * w * pe))
    return np.array(pts), np.array([[la0, lo0], [la1, lo1]])


VCOL = {"A1": "#d62728", "A2": "#ff7f0e", "A3": "#9467bd", "A4": "#1f77b4", "A4_rejected_by_ROW": "#000000"}
VMARK = {"A1": "v", "A2": "s", "A3": "D", "A4": "o", "A4_rejected_by_ROW": "x"}
FCOL = {"M_20_1RR": "#17becf", "M_20_1R": "#bcbd22", "M_20_1": "#e377c2", "M_1_LiDAR+RGB": "#17becf"}
VLABEL = {"A1": "A1 legacy mount (155/-37 deg), z=0, 4-pole GT", "A2": "A2 calibrated mount, z=0, 4-pole GT",
          "A3": "A3 calibrated mount, z=0, 13-pole GT", "A4": "A4 base-contact ray, 13-pole GT (after ROW gate)"}


def inside(lat, lon, ext):
    return ext[0] <= lon <= ext[1] and ext[2] <= lat <= ext[3]


def draw_panel(ax, c, rows_v, trajs, gt, img, ext, variant, zoom, title):
    lat_mid = 0.5 * (ext[2] + ext[3])
    ax.imshow(img, extent=ext, origin="upper", zorder=0)
    poly, axis = row_polygon(c)
    ax.plot(poly[:, 1], poly[:, 0], color="yellow", lw=0.8, ls="--", zorder=2)
    ax.plot(axis[:, 1], axis[:, 0], color="yellow", lw=0.8, zorder=2)
    for cfg in FLIGHTS_CFG:
        if cfg["corridor"] != c:
            continue
        tr = trajs[cfg["flight_id"]]
        ax.plot(tr[::5, 1], tr[::5, 0], color=FCOL[cfg["flight_id"]], lw=0.9, alpha=0.9, zorder=3)
    gmap = {g["id"]: g for g in gt}
    if variant is not None:
        for r in rows_v:
            g = gmap[r["matched_gt_id"]]
            ax.plot([r["est_lon"], g["lon"]], [r["est_lat"], g["lat"]], color=VCOL[variant], lw=0.3, alpha=0.35, zorder=4)
        ax.scatter([r["est_lon"] for r in rows_v], [r["est_lat"] for r in rows_v], s=7 if variant != "A4_rejected_by_ROW" else 16,
                   marker=VMARK[variant], facecolors=VCOL[variant] if VMARK[variant] != "x" else VCOL[variant],
                   edgecolors="k" if VMARK[variant] not in ("x",) else None, linewidths=0.15, alpha=0.8, zorder=5)
    else:
        for v in ("A1", "A2", "A3", "A4"):
            rv = [r for r in rows_v if r["variant"] == v]
            ax.scatter([r["est_lon"] for r in rv], [r["est_lat"] for r in rv], s=5, marker=VMARK[v], color=VCOL[v],
                       alpha=0.6, linewidths=0.0, zorder=5)
    for g in gt:
        if g["corridor"] != c:
            continue
        ax.scatter(g["lon"], g["lat"], s=30, marker="^", color="white", edgecolors="k", linewidths=0.8, zorder=7)
        ax.annotate(g["id"], (g["lon"], g["lat"]), xytext=(3, 3), textcoords="offset points", fontsize=5.5,
                    color="white", zorder=8, path_effects=[matplotlib.patheffects.withStroke(linewidth=1.2, foreground="k")])
    ax.set_aspect(1.0 / math.cos(math.radians(lat_mid)))
    if zoom is not None:
        ax.set_xlim(zoom[0], zoom[1]); ax.set_ylim(zoom[2], zoom[3])
    ax.set_title(title, fontsize=6.5)
    ax.tick_params(labelsize=5)
    ax.ticklabel_format(useOffset=False)
    ax.set_xlabel("lon (deg, EPSG:4326)", fontsize=5.5)
    ax.set_ylabel("lat (deg)", fontsize=5.5)


def main():
    import matplotlib.patheffects  # noqa: F401
    rows, trajs, gt, funnel = project_all()
    check = verify(rows)
    print("FUNNEL", funnel)
    print("CHECK", json.dumps(check))

    # ROW endpoint distance to nearest supports (F-10 context)
    row_ep = []
    for c in "AB":
        for i, (la, lo) in enumerate(ROW[c][:2]):
            d = sorted((dist_2d_m(la, lo, g["lat"], g["lon"])[0], g["id"]) for g in gt if g["corridor"] == c)[0]
            row_ep.append((c, i, d[1], round(d[0], 1)))
    print("ROW endpoints nearest GT", row_ep)

    # -------- tables --------
    exts = {c: ortho(c)[1] for c in "AB"}
    tdir = OUT / "tables"; tdir.mkdir(parents=True, exist_ok=True)
    fields = ["flight_id", "corridor", "frame_idx", "pose_idx", "t_rel_s", "detector", "box_type", "confidence",
              "slant_range_m", "uav_lat", "uav_lon", "variant", "est_lat", "est_lon", "gt_set", "matched_gt_id",
              "err_m", "authors_err_m", "authors_pole_id", "passed_row_gate", "inside_ortho_bbox"]
    for r in rows:
        r["inside_ortho_bbox"] = inside(r["est_lat"], r["est_lon"], exts[r["corridor"]])
    with (tdir / "corridor_map_estimates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    summ = []
    for c in ("A", "B", "all"):
        for v in ("A1", "A2", "A3", "A4", "A4_rejected_by_ROW"):
            e = np.array([r["err_m"] for r in rows if r["variant"] == v and (c == "all" or r["corridor"] == c)])
            if len(e) == 0:
                continue
            nout = sum(1 for r in rows if r["variant"] == v and (c == "all" or r["corridor"] == c) and not r["inside_ortho_bbox"])
            summ.append(dict(corridor=c, variant=v, n=len(e), median_m=round(float(np.median(e)), 2),
                             mean_m=round(float(np.mean(e)), 2), p95_m=round(float(np.percentile(e, 95)), 2),
                             max_m=round(float(np.max(e)), 2), n_outside_ortho=nout))
    with (tdir / "corridor_map_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    vname = {"A1": "A1", "A2": "A2", "A3": "A3", "A4": "A4", "A4_rejected_by_ROW": "A4 rejected by ROW gate"}
    lines = [r"% generated by evidence_20261028/scripts/s7_corridor_map.py -- do not edit by hand",
             r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"Corridor & Variant & $n$ & Median (m) & Mean (m) & p95 (m) & Max (m) & Outside ortho \\", r"\midrule"]
    for s in summ:
        lines.append(f"{s['corridor']} & {vname[s['variant']]} & {s['n']} & {s['median_m']:.2f} & {s['mean_m']:.2f} & "
                     f"{s['p95_m']:.2f} & {s['max_m']:.2f} & {s['n_outside_ortho']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tdir / "corridor_map_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tdir / "corridor_map_check.json").write_text(json.dumps(dict(funnel=funnel, verification=check,
                                                                  row_endpoint_nearest_gt=row_ep), indent=2), encoding="utf-8")

    # -------- figures --------
    fdir = OUT / "figures"; fdir.mkdir(parents=True, exist_ok=True)
    for c in "AB":
        img, ext = ortho(c)
        rc = [r for r in rows if r["corridor"] == c]
        allpts = np.array([[r["est_lat"], r["est_lon"]] for r in rc] +
                          [list(p) for cfg in FLIGHTS_CFG if cfg["corridor"] == c for p in trajs[cfg["flight_id"]][::20]])
        pad_lat = 0.03 * (allpts[:, 0].max() - allpts[:, 0].min()); pad_lon = 0.03 * (allpts[:, 1].max() - allpts[:, 1].min())
        over = (allpts[:, 1].min() - pad_lon, allpts[:, 1].max() + pad_lon, allpts[:, 0].min() - pad_lat, allpts[:, 0].max() + pad_lat)
        variants = ["A1", "A2", "A3", "A4", "A4_rejected_by_ROW"]
        if c == "A":
            fig, axs = plt.subplots(2, 3, figsize=(7.2, 9.0), constrained_layout=True)
        else:
            fig, axs = plt.subplots(3, 2, figsize=(7.2, 4.6), constrained_layout=True)
        axes = axs.ravel()
        n_all = len(rc)
        n_out_all = sum(1 for r in rc if not r["inside_ortho_bbox"])
        draw_panel(axes[0], c, rc, trajs, gt, img, ext, None, over,
                   f"(a) overview: all {n_all} estimates, all variants\n({n_out_all} outside the ortho bbox)")
        gtc = np.array([[g["lat"], g["lon"]] for g in gt if g["corridor"] == c])
        for i, v in enumerate(variants, start=1):
            rv = [r for r in rc if r["variant"] == v]
            e = np.array([r["err_m"] for r in rv])
            pts = np.array([[r["est_lat"], r["est_lon"]] for r in rv if r["inside_ortho_bbox"]] + gtc.tolist())
            pl = max(0.0004, 0.06 * (pts[:, 0].max() - pts[:, 0].min())); po = max(0.0004, 0.06 * (pts[:, 1].max() - pts[:, 1].min()))
            zoom = (max(ext[0], pts[:, 1].min() - po), min(ext[1], pts[:, 1].max() + po),
                    max(ext[2], pts[:, 0].min() - pl), min(ext[3], pts[:, 0].max() + pl))
            nout = sum(1 for r in rv if not (zoom[0] <= r["est_lon"] <= zoom[1] and zoom[2] <= r["est_lat"] <= zoom[3]))
            ttl = (f"({'abcdef'[i]}) {vname[v]}: n={len(e)}\nmedian {np.median(e):.1f} m, p95 {np.percentile(e, 95):.1f} m"
                   f"\n{nout} estimate(s) beyond this panel (see a)")
            draw_panel(axes[i], c, rv, trajs, gt, img, ext, v, zoom, ttl)
        handles = [Line2D([], [], color=FCOL[cfg["flight_id"]], lw=1.2, label=f"trajectory {cfg['flight_id']}")
                   for cfg in FLIGHTS_CFG if cfg["corridor"] == c]
        handles += [Line2D([], [], marker="^", ls="", mfc="white", mec="k", label="GT support (PNOA)"),
                    Line2D([], [], color="yellow", ls="--", lw=0.8, label="authors' ROW axis and +/-36 m gate")]
        handles += [Line2D([], [], marker=VMARK[v], ls="", color=VCOL[v], label=VLABEL.get(v, "A4 estimate rejected by ROW gate"))
                    for v in variants]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=5.2, frameon=False,
                   bbox_to_anchor=(0.5, -0.075))
        fig.suptitle(f"Corridor {c}: flight trajectories, GT supports and per-variant estimates\n"
                     f"(thin lines: estimate -> GT support it was scored against). Orthophoto: PNOA (c) IGN, CC BY 4.0", fontsize=7)
        for ext_ in ("pdf", "png"):
            fig.savefig(fdir / f"fig_corridor_map_{c}.{ext_}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print("WROTE figures and tables")
    for p in sorted([*fdir.glob("fig_corridor_map_*"), *tdir.glob("corridor_map_*")]):
        print(p.name, sha256(p)[:16])


if __name__ == "__main__":
    main()
