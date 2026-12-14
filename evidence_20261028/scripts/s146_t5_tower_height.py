# -*- coding: utf-8 -*-
"""S146 (agent T5) - Height of the Corridor B towers (REVC-06, quantitative part).

The surveyed inventory gives a NOMINAL top height h_top = 26.0 m for the three 400 kV lattice towers (T_B1-T_B3) of
Corridor B; it is not a measurement. Height enters the chain in three places only:
  (i)  the TRUE frustum of the reference (Eq. 3 on the synced pose at h_top / 2) -> U_F, U_O, every twin measure, and
       the P_D fits of the filters / Epistemic-PD (fitted on the in-frustum ticks);
  (ii) the GROUND frustum of the twin (track position placed at h_top / 2 of the corridor);
  (iii) the reprojection identity of the geolocation scoring (projected base-to-top segment, tau = 3 deg) and the
       head-box geolocation of the authors' box rule (ray through the box centre at z = h_top).
The primary geolocation (A4, box bottom = base contact on the terrain plane) and the blind tracks do NOT depend on it.
This script
  A. estimates the height from the package itself: for every primary YOLOE box of the M_1 flight that belongs to a
     blind track assigned to T_B1-T_B3 (s83 scoring) and lies fully inside the image, the surveyed tower is projected
     with the held-out mount and synced pose (s40.project_supports), and the height h is found for which
       (a) the projected base-to-top extent equals the box height (pitch-robust: uses only the angular extent), and
       (b) the projected top row equals the box top row (absolute);
     boxes whose bottom is more than 3 deg from the projected base are excluded (box not anchored at the base).
     Also: drone altitude above the tower base terrain, and whether the top would be above the camera.
  B. re-runs the twin (s83 sim_blind + score, s84 seeds) with h_top = 26 (check = s84), 35 and 45 m for Corridor B:
     U_F, U_O, live confirmation, UNW / UNW_loss / NUIS / OOFA / DEL of the main policies, unsupported display time and
     the rule / hold-last break-even (Ccal, d = 1).
  C. re-scores the primary geolocation of M_1 with the reprojection identity at h_top = 26 / 35 / 45 m (tau = 3 and
     8 deg): boxes associated, median and p95 error (base contact, height-independent position), and the authors'
     box rule (head boxes at z = h_top).
Nothing is downloaded. PNOA: the orthophoto of the package is a single nadir mosaic without acquisition time, so
shadow lengths cannot be converted into heights (stated, not computed).
Usage: PY s146_t5_tower_height.py
Outputs: tables/t_t5_tower_height_boxes.csv, t_t5_tower_height.csv/.tex, t_t5_tower_twin.csv/.tex, t_t5_tower_geoloc.csv;
         T5/s146.log
"""
from __future__ import annotations

import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s40_geo_core as G40  # noqa: E402
import s73_twinG_feed as T3F  # noqa: E402
import s83_twinB_core as B  # noqa: E402
import s140_t5_core as K  # noqa: E402
import s141_t5_uncertainty as U  # noqa: E402
from common import FLIGHTS_CFG, HEAVY, dist_2d_m, load_traj  # noqa: E402

FID = "M_1_LiDAR+RGB"
HEIGHTS = (26.0, 35.0, 45.0)
MAINP = ["HoldLast", "AoI30", "EpiR1", "EpiPD", "Bernoulli", "Persistence"]


# ----------------------------------------------------------------------------------------------
# A. height from the boxes
# ----------------------------------------------------------------------------------------------
def primary_boxes(fid, dt):
    """Primary gated box per tick of `fid`, the s73 rule (first hr-gated YOLOE box, else first hr-gated box)."""
    dense = json.loads((HEAVY / "dense_candidates_5hz.json").read_text(encoding="utf-8"))[fid]
    mount, _, _ = T3F.g_calibration()
    fcfg = FLIGHTS_CFG[fid]
    out = {}
    for fr_s, rec in dense.items():
        fr = int(fr_s)
        if not rec["candidates"]:
            continue
        H, W = rec["H"], rec["W"]
        p = G40.pose(fid, fr, dt)
        gated = []
        for c in rec["candidates"]:
            det = "YOLOE-26s-seg" if "YOLOE" in c[0] else "YOLOv11n-LOFO"
            xyxy = c[2:6]
            geo = G40.geolocate(xyxy, "full_box", p, mount[fid], fcfg["terrain_msl"], fcfg["h_top_m"], H, W, "A4")
            if geo is None or not geo["hr_gate"]:
                continue
            gated.append(dict(det=det, conf=float(c[1]), xyxy=xyxy, geo=geo, raw=c))
        if not gated:
            continue
        ye = [x for x in gated if x["det"] == "YOLOE-26s-seg"]
        prim = ye[0] if ye else gated[0]
        out[fr] = dict(prim, H=H, W=W, pose=p, mount=mount[fid], gated=gated)
    return out


def height_from_box(x, sup, hgrid=np.arange(5.0, 120.01, 0.25)):
    f = G40.focal_px(x["H"])
    x1, y1, x2, y2 = x["xyxy"]
    g0 = dict(sup, h_top_m=0.0)
    pb = G40.project_supports(x["pose"], x["mount"], [dict(sup, h_top_m=1.0)], x["H"], x["W"])[0]["base"]
    if pb is None:
        return None
    vb = pb[1]
    ext, top = [], []
    for h in hgrid:
        pt = G40.project_supports(x["pose"], x["mount"], [dict(sup, h_top_m=float(h))], x["H"], x["W"])[0]["top"]
        if pt is None:
            ext.append(np.nan); top.append(np.nan); continue
        ext.append(vb - pt[1]); top.append(pt[1])
    ext = np.array(ext); top = np.array(top)
    bh = y2 - y1
    ok = np.isfinite(ext)
    h_ext = float(np.interp(bh, ext[ok], hgrid[ok])) if ok.any() and np.all(np.diff(ext[ok]) > 0) and ext[ok][0] <= bh <= ext[ok][-1] else np.nan
    okt = np.isfinite(top)
    tt = top[okt][::-1]; hh = hgrid[okt][::-1]                       # top row decreases with h
    h_top = float(np.interp(y1, tt, hh)) if okt.any() and np.all(np.diff(tt) > 0) and tt[0] <= y1 <= tt[-1] else np.nan
    d_h = dist_2d_m(x["pose"]["lat"], x["pose"]["lon"], sup["lat"], sup["lon"])[0]
    return {"base_offset_deg": (y2 - vb) / (f * math.pi / 180), "h_extent_m": h_ext, "h_topmatch_m": h_top, "range_h_m": d_h,
            "alt_above_base_m": x["pose"]["alt_msl"] - sup["terrain_msl"], "box_h_px": bh, "y1": y1, "y2": y2}


def part_a(TL, log):
    tl = next(t for t in TL if t["fid"] == FID)
    _, dt, _ = T3F.g_calibration()
    boxes = primary_boxes(FID, dt[FID])
    sup = G40.GT_BY_CORR["B"]
    fr_of_si = {i: int(f) for i, f in enumerate(tl["frames"])}
    rows = []
    for k, js in enumerate(tl["sup_set"]):
        for j in js:
            for m in tl["tracks"][j]["members"]:
                fr = m["frame"]
                x = boxes.get(fr)
                if x is None or "YOLOE" not in x["det"]:
                    continue
                x1, y1, x2, y2 = x["xyxy"]
                inside = y1 > 10 and y2 < x["H"] - 10 and x1 > 10 and x2 < x["W"] - 10
                r = height_from_box(x, sup[k])
                if r is None:
                    continue
                rows.append({"flight_id": FID, "frame": fr, "support": sup[k]["id"], "track_role": tl["role"][j], "conf": round(x["conf"], 3),
                             "inside_image": inside, **{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in r.items()}})
    U.write_csv(K.TABLES / "t_t5_tower_height_boxes.csv", rows)
    summ = []
    for sid in [s["id"] for s in sup] + ["ALL"]:
        sel = [r for r in rows if (sid == "ALL" or r["support"] == sid) and r["inside_image"] and abs(r["base_offset_deg"]) <= 3.0]
        for key, filt in (("h_extent_m", "inside, base within 3 deg"), ("h_topmatch_m", "inside, base within 3 deg"),
                          ("h_extent_m", "inside, any base offset"), ("h_extent_m", "inside, base within 8 deg")):
            sl = sel if filt.endswith("3 deg") else [r for r in rows if (sid == "ALL" or r["support"] == sid) and r["inside_image"] and
                                                     (filt.endswith("offset") or abs(r["base_offset_deg"]) <= 8.0)]
            v = np.array([r[key] for r in sl], float); v = v[np.isfinite(v)]
            summ.append({"support": sid, "estimator": key, "filter": filt, "n_boxes": len(v),
                         "median_m": round(float(np.median(v)), 1) if len(v) else "",
                         "q25_m": round(float(np.percentile(v, 25)), 1) if len(v) else "", "q75_m": round(float(np.percentile(v, 75)), 1) if len(v) else "",
                         "n_all_boxes": len([r for r in rows if (sid == "ALL" or r["support"] == sid)])})
        bo = np.array([r["base_offset_deg"] for r in rows if (sid == "ALL" or r["support"] == sid) and r["inside_image"]], float)
        summ.append({"support": sid, "estimator": "box_bottom_minus_projected_base_deg", "filter": "inside", "n_boxes": len(bo),
                     "median_m": round(float(np.median(bo)), 2) if len(bo) else "", "q25_m": round(float(np.percentile(bo, 25)), 2) if len(bo) else "",
                     "q75_m": round(float(np.percentile(bo, 75)), 2) if len(bo) else ""})
        a = np.array([r["alt_above_base_m"] for r in rows if sid == "ALL" or r["support"] == sid], float)
        rh = np.array([r["range_h_m"] for r in sel], float)
        summ.append({"support": sid, "estimator": "drone_alt_above_base_terrain_m", "n_boxes": len(a),
                     "median_m": round(float(np.median(a)), 1) if len(a) else "", "q25_m": round(float(np.min(a)), 1) if len(a) else "",
                     "q75_m": round(float(np.max(a)), 1) if len(a) else ""})
        summ.append({"support": sid, "estimator": "range_h_of_used_boxes_m", "n_boxes": len(rh),
                     "median_m": round(float(np.median(rh)), 1) if len(rh) else "", "q25_m": round(float(np.min(rh)), 1) if len(rh) else "",
                     "q75_m": round(float(np.max(rh)), 1) if len(rh) else ""})
    U.write_csv(K.TABLES / "t_t5_tower_height.csv", summ)
    # pitch sensitivity of the absolute estimator: shift the mount pitch by +-2 deg
    sens = []
    for dp in (-2.0, -1.0, 1.0, 2.0):
        hv = []
        for r in rows:
            if not (r["inside_image"] and abs(r["base_offset_deg"]) <= 3.0):
                continue
            x = dict(boxes[r["frame"]]); x["mount"] = (x["mount"][0], x["mount"][1] + dp)
            q = height_from_box(x, next(s for s in sup if s["id"] == r["support"]))
            if q is not None:
                hv.append((q["h_extent_m"], q["h_topmatch_m"]))
        hv = np.array(hv, float)
        sens.append({"pitch_shift_deg": dp, "median_h_extent_m": round(float(np.nanmedian(hv[:, 0])), 1), "median_h_topmatch_m": round(float(np.nanmedian(hv[:, 1])), 1)})
    log("height summary", summ); log("pitch sensitivity", sens)
    return rows, summ, sens


# ----------------------------------------------------------------------------------------------
# B. twin with modified tower height
# ----------------------------------------------------------------------------------------------
def with_height(TL0, h):
    TL = copy.deepcopy(TL0)
    for tl in TL:
        if tl["corridor"] != "B":
            continue
        fcfg = dict(FLIGHTS_CFG[tl["fid"]], mount=(tl["mount_G"][0], tl["mount_G"][1], 0.0))
        traj = load_traj(tl["fid"])
        g = [dict(x, h_top_m=h) for x in G40.GT_BY_CORR["B"]]
        geom_s = C.cam_geometry(traj, tl["rows"], g, fcfg)
        tl["V"] = C.vis_from_geom(geom_s, 4.0); tl["D"] = geom_s["D2"]
        tl["h_top_m"] = h
        pseudo = [{"id": f"v{i}", "lat": a, "lon": b, "h_top_m": h} for i, (a, b) in enumerate(tl["vpos"])]
        gv = C.cam_geometry(traj, tl["rows"], pseudo, fcfg)
        tl["geomV"] = gv; tl["DV"] = gv["D2"]
        tl["_visV"] = {}
    return TL


def part_b(TL0, cal, log):
    rows = []
    for h in HEIGHTS:
        TL = with_height(TL0, h)
        TLs = B.support_feed_TL(TL)
        pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
        cfg = dict(C.BASE_CFG)
        sim0 = B.sim_blind(TL, B.lossless(TL), cfg, pdp, PDg, alphas=(0.05,))
        out = {}
        for cond in ("C0", "Ccal"):
            masks = None if cond == "C0" else K.masks_for(TL, cal, "Ccal")
            sim, acc, un = K.run_condition(TL, masks, sim0, cfg, pdp, PDg)
            out[cond] = (acc, un)
            for p in MAINP:
                pr = B.per_rollout(acc[p])
                row = {"h_top_B_m": h, "condition": cond, "policy": p, "P_D_global": round(PDg, 4),
                       "U_F": int(acc[p]["n_F"][0].sum()), "U_O": int(acc[p]["n_O"][0].sum()),
                       "U_F_B": int(acc[p]["n_F"][0, -3:].sum())}
                for m in ("live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL"):
                    row[m] = round(float(np.nanmean(pr[m])), 3)
                row["unsupported_unwarned_s"] = round(float((un[p]["s_unw"][0].sum(1) + un[p]["s_unw"][1].sum(1)).mean()), 1)
                rows.append(row)
        # break-even rule vs hold-last (Ccal), point
        acc, un = out["Ccal"]
        R = acc["EpiR1"]["n_F"].shape[0]
        X = K.big_matrix(acc, un, R)
        WC, WR = K.weights("point", np.array(["supF"] * acc["EpiR1"]["n_F"].shape[1] + ["ph"] * un["EpiR1"]["t_sh"][1].shape[1]), None, R)
        S = K.weighted_sums(X, WC, WR)
        cnt = U.counts(S, R)
        for x, y in (("EpiR1", "HoldLast"), ("EpiPD", "EpiR1")):
            rows.append({"h_top_B_m": h, "condition": "Ccal", "policy": f"breakeven {x}/{y}", "UNW_all": round(float(U.breakeven(cnt, x, y, 1.0)[0]), 3)})
        log(f"h = {h}: done")
    return rows


# ----------------------------------------------------------------------------------------------
# C. geolocation scoring with modified height
# ----------------------------------------------------------------------------------------------
def part_c(log):
    _, dt, _ = T3F.g_calibration()
    boxes = primary_boxes(FID, dt[FID])
    fcfg = FLIGHTS_CFG[FID]
    rows = []
    for h in HEIGHTS:
        sup = [dict(x, h_top_m=h) for x in G40.GT_BY_CORR["B"]]
        for tau in (3.0, 8.0):
            err, err_auth, n = [], [], 0
            per = {s["id"]: 0 for s in sup}
            for fr, x in boxes.items():
                n += 1
                proj = G40.project_supports(x["pose"], x["mount"], sup, x["H"], x["W"])
                a = G40.associate_reprojection(x["xyxy"], proj, x["H"], tau, tau)
                if not a["assoc_id"]:
                    continue
                per[a["assoc_id"]] += 1
                err.append(G40.err_to(x["geo"]["lat"], x["geo"]["lon"], a["assoc_id"]))
                bt = G40.box_type_rule("authors", x["det"], x["xyxy"], x["H"])
                ga = G40.geolocate(x["xyxy"], bt, x["pose"], x["mount"], fcfg["terrain_msl"], h, x["H"], x["W"], "A4")
                if ga is not None:
                    err_auth.append(G40.err_to(ga["lat"], ga["lon"], a["assoc_id"]))
            e = np.array(err); ea = np.array(err_auth)
            rows.append({"h_top_B_m": h, "tau_deg": tau, "n_primary_boxes_M1": n, "n_associated": len(e),
                         **{f"n_{k}": v for k, v in per.items()},
                         "median_err_base_contact_m": round(float(np.median(e)), 2) if len(e) else "",
                         "p95_err_base_contact_m": round(float(np.percentile(e, 95)), 2) if len(e) else "",
                         "median_err_authors_rule_m": round(float(np.median(ea)), 2) if len(ea) else "",
                         "p95_err_authors_rule_m": round(float(np.percentile(ea, 95)), 2) if len(ea) else ""})
    log("geoloc", rows)
    return rows


def main():
    log, fh = K.logger("s146.log")
    t0 = time.time()
    TL, _, _, _, cal = K.setup(log)
    hb, hs, sens = part_a(TL, log)
    tw = part_b(TL, cal, log)
    U.write_csv(K.TABLES / "t_t5_tower_twin.csv", tw)
    gl = part_c(log)
    U.write_csv(K.TABLES / "t_t5_tower_geoloc.csv", gl)
    # check: h = 26 reproduces s84 (Ccal, rule UNW 3.98, hold-last UNW 12.30)
    chk = {r["policy"]: (r["UNW_all"], r["NUIS_F"]) for r in tw if r["h_top_B_m"] == 26.0 and r["condition"] == "Ccal" and "UNW_all" in r and "NUIS_F" in r}
    log("check h=26 Ccal (UNW, NUIS):", chk)
    (K.T5 / "s146_pitch_sensitivity.json").write_text(json.dumps(sens, indent=1), encoding="utf-8")
    L = ["% generated by evidence_20261028/scripts/s146_t5_tower_height.py (agent T5): nominal tower height of Corridor B, calibrated link",
         r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r"$h_{\mathrm{top}}$ (m) & $U_F$ & $U_O$ & Live after disc. & Rule UNW & Rule NUIS & Hold-last UNW & Bernoulli DEL & $a^\ast$ rule/hold-last \\", r"\midrule"]
    for h in HEIGHTS:
        g = lambda p, m: next(r[m] for r in tw if r["h_top_B_m"] == h and r["condition"] == "Ccal" and r["policy"] == p)  # noqa: E731
        L.append(f"{h:.0f} & {g('EpiR1', 'U_F')} & {g('EpiR1', 'U_O')} & {g('EpiR1', 'live_F_post'):.1f} & {g('EpiR1', 'UNW_all'):.2f} & {g('EpiR1', 'NUIS_F'):.2f} & "
                 f"{g('HoldLast', 'UNW_all'):.2f} & {g('Bernoulli', 'DEL'):.2f} & {g('breakeven EpiR1/HoldLast', 'UNW_all'):.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (K.TABLES / "t_t5_tower_twin.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("done", round(time.time() - t0, 1), "s")
    fh.close()


if __name__ == "__main__":
    main()
