# -*- coding: utf-8 -*-
"""S147 (agent T5) - Labelling sheet of the 20 phantom tracks for the AUTHOR (REVC-06). Nothing is labelled here.

For every phantom track of s83 (blind track farther than 35 m from every surveyed support):
  * PNOA crop from the package orthophotos (reproducibility/pnoa/pnoa_corridor_{a,b}.jpg, EPSG:4326 bounding box from the
    .geo.json, linear mapping), +-60 m around the track medoid; magenta cross = track medoid, magenta dots = every
    member detection, white circles + labels = surveyed supports, dashed circle = 35 m gate. Tracks outside the
    orthophoto bounding box are flagged.
  * the video frame of the member detection with the highest confidence (YOLOE preferred), decoded on the CPU with
    OpenCV (as s49), with the primary box drawn (magenta) and a crop around it; the box is recomputed with the s73
    primary rule (s146.primary_boxes) and must match the member's geolocated position.
  * index tables/t_t5_phantom_label_sheet.csv with empty columns human_label (suggested codes: support_unsurveyed,
    other_structure, tree, building, vehicle, ground_texture, surveyed_support_misplaced, unclear) and human_notes.
Images are crops and vector overlays only (no generative model).
Usage: PY s147_t5_phantom_sheet.py
Outputs: figures/T5_phantom_sheet/phantom_<track>.png, figures/T5_phantom_sheet/sheet_<flight>.png,
         tables/t_t5_phantom_label_sheet.csv; T5/s147.log
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s40_geo_core as G40  # noqa: E402
import s73_twinG_feed as T3F  # noqa: E402
import s140_t5_core as K  # noqa: E402
import s146_t5_tower_height as H  # noqa: E402
from common import FLIGHTS_CFG, REPRO, dist_2d_m  # noqa: E402

OUT = K.EVID / "figures" / "T5_phantom_sheet"
HALF_M = 60.0
TILE = 520


def pnoa(corr):
    c = corr.lower()
    img = cv2.imread(str(REPRO / "pnoa" / f"pnoa_corridor_{c}.jpg"))
    geo = json.loads((REPRO / "pnoa" / f"pnoa_corridor_{c}.geo.json").read_text(encoding="utf-8"))
    return img, geo


def to_px(lat, lon, geo):
    lon0, lat0, lon1, lat1 = geo["bbox"]
    return (lon - lon0) / (lon1 - lon0) * geo["width"], (lat1 - lat) / (lat1 - lat0) * geo["height"]


def ortho_tile(tr, members, corr, sups):
    img, geo = pnoa(corr)
    x, y = to_px(tr["lat"], tr["lon"], geo)
    inside = 0 <= x < geo["width"] and 0 <= y < geo["height"]
    mpp_x = (geo["bbox"][2] - geo["bbox"][0]) / geo["width"] * math.radians(1) * K.C.R_EARTH * math.cos(math.radians(tr["lat"]))
    mpp_y = (geo["bbox"][3] - geo["bbox"][1]) / geo["height"] * math.radians(1) * K.C.R_EARTH
    hx, hy = HALF_M / mpp_x, HALF_M / mpp_y
    pad = 0
    X, Y = x, y
    x0, y0 = int(round(X - hx)), int(round(Y - hy)); w_, h_ = int(round(2 * hx)), int(round(2 * hy))
    crop = np.full((h_, w_, 3), 60, np.uint8)
    ax0, ay0 = max(0, x0), max(0, y0); ax1, ay1 = min(img.shape[1], x0 + w_), min(img.shape[0], y0 + h_)
    if ax1 > ax0 and ay1 > ay0:
        crop[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = img[ay0:ay1, ax0:ax1]
    X, Y = x0 + hx, y0 + hy
    sc = TILE / crop.shape[1]
    crop = cv2.resize(crop, (TILE, int(crop.shape[0] * sc)))
    def loc(la, lo):  # noqa: E306
        px, py = to_px(la, lo, geo)
        return int((px - x0) * sc), int((py - y0) * sc)
    for m in members:
        cv2.circle(crop, loc(m["lat"], m["lon"]), 4, (255, 0, 255), -1)
    cx, cy = loc(tr["lat"], tr["lon"])
    cv2.drawMarker(crop, (cx, cy), (255, 0, 255), cv2.MARKER_CROSS, 28, 3)
    r35 = int(35.0 / mpp_x * sc)
    for s in sups:
        p = loc(s["lat"], s["lon"])
        if -50 < p[0] < TILE + 50 and -50 < p[1] < crop.shape[0] + 50:
            cv2.circle(crop, p, 9, (255, 255, 255), 2)
            cv2.putText(crop, s["id"], (p[0] + 10, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(crop, s["id"], (p[0] + 10, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            for k in range(0, 360, 12):
                a0, a1 = math.radians(k), math.radians(k + 6)
                cv2.line(crop, (int(p[0] + r35 * math.cos(a0)), int(p[1] + r35 * math.sin(a0))),
                         (int(p[0] + r35 * math.cos(a1)), int(p[1] + r35 * math.sin(a1))), (255, 255, 255), 1)
    bar = int(20.0 / mpp_x * sc)
    cv2.line(crop, (12, crop.shape[0] - 14), (12 + bar, crop.shape[0] - 14), (255, 255, 255), 4)
    cv2.putText(crop, "20 m", (16 + bar, crop.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return crop, inside


def video_tile(fid, frame, xyxy):
    cap = cv2.VideoCapture(str(FLIGHTS_CFG[fid]["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame)); ok, img = cap.read(); cap.release()
    if not ok:
        return None
    if img.shape[0] < img.shape[1]:
        img = np.rot90(img, k=1).copy()
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    full = img.copy()
    cv2.rectangle(full, (x1, y1), (x2, y2), (255, 0, 255), 8)
    w, h = x2 - x1, y2 - y1
    m = int(max(w, h) * 1.2) + 150
    cxx, cyy = (x1 + x2) // 2, (y1 + y2) // 2
    X0, X1 = max(0, cxx - m), min(img.shape[1], cxx + m); Y0, Y1 = max(0, cyy - m), min(img.shape[0], cyy + m)
    crop = img[Y0:Y1, X0:X1].copy()
    cv2.rectangle(crop, (x1 - X0, y1 - Y0), (x2 - X0, y2 - Y0), (255, 0, 255), 3)
    crop = cv2.resize(crop, (TILE, int(crop.shape[0] * TILE / crop.shape[1])))
    small = cv2.resize(full, (int(TILE * full.shape[1] / full.shape[0]), TILE))
    return crop, small


def pad_to(img, h, w, val=40):
    out = np.full((h, w, 3), val, np.uint8)
    out[:min(h, img.shape[0]), :min(w, img.shape[1])] = img[:h, :w]
    return out


def main():
    log, fh = K.logger("s147.log")
    OUT.mkdir(parents=True, exist_ok=True)
    TL, _, _, _, _ = K.setup(log)
    _, dt, _ = T3F.g_calibration()
    rows, tiles_by_flight = [], {}
    for tl in TL:
        fid = tl["fid"]; corr = tl["corridor"]
        ph = [j for j in range(tl["n_tr"]) if tl["role"][j] == "phantom"]
        if not ph:
            continue
        boxes = H.primary_boxes(fid, dt[fid])
        sups = G40.GT_BY_CORR[corr]
        for j in ph:
            tr = tl["tracks"][j]; name = f"TRK_{fid}_{j + 1:02d}"
            mem = tr["members"]
            best = sorted(mem, key=lambda m: (("YOLOE" not in m["detector"]), -float(boxes.get(m["frame"], {}).get("conf", 0.0))))[0]
            bx = boxes.get(best["frame"])
            chk = dist_2d_m(bx["geo"]["lat"], bx["geo"]["lon"], best["lat"], best["lon"])[0] if bx else float("nan")
            ot, inside = ortho_tile(tr, mem, corr, sups)
            vt = video_tile(fid, best["frame"], bx["xyxy"]) if bx else None
            dmin = min(dist_2d_m(tr["lat"], tr["lon"], s["lat"], s["lon"])[0] for s in sups)
            near = min(sups, key=lambda s: dist_2d_m(tr["lat"], tr["lon"], s["lat"], s["lon"])[0])["id"]
            hdr = np.full((60, 3 * TILE, 3), 255, np.uint8)
            txt = (f"{name}  n={tr['n_obs']}  medoid {tr['lat']:.6f}, {tr['lon']:.6f}  nearest {near} {dmin:.0f} m  "
                   f"frame {best['frame']} ({best['detector'].split('-')[0]}, conf {bx['conf']:.2f})" if bx else name)
            cv2.putText(hdr, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(hdr, "left: PNOA (package), +-60 m, cross = track medoid, dots = detections; centre: box crop; right: full frame"
                        + ("" if inside else "  [OUTSIDE THE ORTHOPHOTO]"), (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
            panels = [pad_to(ot, TILE, TILE)]
            if vt is not None:
                panels += [pad_to(vt[0], TILE, TILE), pad_to(vt[1], TILE, TILE)]
            else:
                panels += [np.full((TILE, TILE, 3), 40, np.uint8)] * 2
            tile = np.vstack([hdr, np.hstack(panels)])
            fn = OUT / f"phantom_{name}.png"
            cv2.imwrite(str(fn), tile)
            tiles_by_flight.setdefault(fid, []).append(tile)
            rows.append({"track": name, "flight_id": fid, "corridor": corr, "n_obs": tr["n_obs"], "lat": round(tr["lat"], 7), "lon": round(tr["lon"], 7),
                         "nearest_support": near, "dist_to_nearest_support_m": round(dmin, 1),
                         "t_first_s": round(float(tl["t"][mem[0]["si"]]), 2), "t_last_s": round(float(tl["t"][mem[-1]["si"]]), 2),
                         "frame_shown": best["frame"], "detector_shown": best["detector"], "conf_shown": round(bx["conf"], 3) if bx else "",
                         "box_xyxy": "|".join(f"{v:.0f}" for v in bx["xyxy"]) if bx else "", "box_vs_member_position_m": round(chk, 3),
                         "inside_pnoa": inside, "image": f"figures/T5_phantom_sheet/{fn.name}", "human_label": "", "human_notes": ""})
            log(name, "ok", "inside PNOA" if inside else "OUTSIDE PNOA", f"box check {chk:.3f} m")
    for fid, tiles in tiles_by_flight.items():
        sheet = np.vstack(tiles)
        sc = min(1.0, 16000 / sheet.shape[0])
        if sc < 1:
            sheet = cv2.resize(sheet, (int(sheet.shape[1] * sc), int(sheet.shape[0] * sc)))
        cv2.imwrite(str(OUT / f"sheet_{fid.replace('+', '_')}.png"), sheet)
    with (K.TABLES / "t_t5_phantom_label_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fh.close()


if __name__ == "__main__":
    main()
