# -*- coding: utf-8 -*-
"""S47 (agent G) - tables: new geolocation ablation (replaces tab:geoloc-ablation), per-corridor
split, F-31 mount/sync sensitivity (median, p95 AND R95 coverage), consolidated tracks with
Hungarian assignment, and F-20 / F-21 (path lengths from ONE source at declared sampling rates;
provenance of GT elevations).

Inputs: G/geo_obs.csv, G/tracks.csv, G/r95_envelopes.json (s45, s46), trajectory CSV + meta.
Outputs (tables/): t_geo_ablation.csv/.tex, t_geo_by_corridor.csv, t_geo_mount_sensitivity.csv/.tex,
         t_geo_tracks.csv, t_geo_path_lengths.csv/.tex, t_geo_gt_elevation.csv, t_geo_old_vs_new.csv
Statistic conventions: unique-frame primary observation (one per flight x frame, YOLOE preferred);
median with 95% CI from a cluster bootstrap over flight x support passes (B = 4000, seed 20261028);
n_eff = number of passes; flights = flights with >= 1 associated observation.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s40_geo_core import FLIGHT_ORDER, FLIGHTS, FLIGHTS_CFG, G, GT, TABLES, cluster_boot_ci, traj_arrays  # noqa: E402

OBS = None


def obs():
    global OBS
    if OBS is None:
        OBS = pd.read_csv(G / "geo_obs.csv", low_memory=False)
        for c in ("err_id", "err_id_tau5", "err_id_tau8"):
            OBS[c] = pd.to_numeric(OBS[c], errors="coerce")
    return OBS


def select(fs, cfg, geom, gate="none", corridor=None, unique=True):
    d = obs()
    x = d[(d.frameset == fs) & (d.config == cfg) & (d.geom == geom) & d.hr_gate]
    if gate == "row_authors":
        x = x[x.row_gate_authors]
    elif gate == "osm":  # OSM line only for corridor B; corridor A has no OSM line -> left ungated (declared)
        x = x[(x.osm_gate.astype(str) != "False")]
    if corridor:
        x = x[x.corridor == corridor]
    return x[x.is_primary_frame] if unique else x


def summarize(x, assoc="reproj3"):
    if assoc == "nearest":
        e = x.err_nearest; idc = x.nearest_id
        a = x
    else:
        idcol, ecol = {"reproj3": ("id_C2", "err_id"), "reproj5": ("id_C2_tau5", "err_id_tau5"), "reproj8": ("id_C2_tau8", "err_id_tau8")}[assoc]
        a = x[x[idcol].notna() & (x[idcol] != "")]
        e = a[ecol]; idc = a[idcol]
    cl = (a.flight_id + ":" + idc.astype(str)).values
    e = e.values.astype(float)
    if len(e) == 0:
        return {"n_frames": len(x), "n_assoc": 0}
    lo, hi = cluster_boot_ci(e, cl)
    return {"n_frames": int(len(x)), "n_assoc": int(len(e)), "n_unassoc": int(len(x) - len(e)),
            "median": round(float(np.median(e)), 2), "median_ci95_pass": f"[{lo:.2f}, {hi:.2f}]",
            "mean": round(float(e.mean()), 2), "p95": round(float(np.percentile(e, 95)), 2),
            "n_eff_passes": int(len(set(cl))), "flights": int(a.flight_id.nunique()),
            "unassoc_nearest_err_median": round(float(x[~x.index.isin(a.index)].err_nearest.median()), 2) if len(x) > len(e) else ""}


ABL = [  # (label, config, geom, gate, assoc)
    ("Paper reproduction: authors' mount & dt, A4 authors' rule, hard-coded ROW, nearest GT", "C0_authors", "A4_authors", "row_authors", "nearest"),
    ("Authors' setting without geofence (nearest GT)", "C0_authors", "A4_authors", "none", "nearest"),
    ("Authors' setting without geofence, identity by reprojection", "C0_authors", "A4_authors", "none", "reproj3"),
    ("Authors' mount, single GT-free dt (F-32)", "C1_authors_dtGF", "A4_authors", "none", "reproj3"),
    ("A1' inverted legacy mount (155, -37), z=0 centre ray", "C4_inverted", "A3", "none", "reproj3"),
    ("A1'' nominal forward mount (0, -30), z=0 centre ray", "C3_nominal", "A3", "none", "reproj3"),
    ("Held-out mount, A3 z=0 centre ray", "C2_heldout", "A3", "none", "reproj3"),
    ("Held-out mount, A4 authors' rule (YOLOE full / LOFO h/H)", "C2_heldout", "A4_authors", "none", "reproj3"),
    ("Held-out mount, A4 h/H rule for both detectors", "C2_heldout", "A4_hfrac", "none", "reproj3"),
    ("PRIMARY: held-out mount, A4 base-contact for both, no geofence, reprojection tau=3 deg", "C2_heldout", "A4_full", "none", "reproj3"),
    ("  same, association tau=5 deg", "C2_heldout", "A4_full", "none", "reproj5"),
    ("  same, association tau=8 deg", "C2_heldout", "A4_full", "none", "reproj8"),
    ("  same, OSM power-line ROW gate (corridor B only)", "C2_heldout", "A4_full", "osm", "reproj3"),
    ("In-sample box-fitted mount (aliased), A4 base-contact", "C5_insample_box", "A4_full", "none", "reproj3"),
]


def ablation():
    rows = []
    for fs in ("dense5hz", "authors619"):
        for lab, cfg, geom, gate, assoc in ABL:
            rows.append({"frameset": fs, "variant": lab, "config": cfg, "geom": geom, "gate": gate, "assoc": assoc,
                         **summarize(select(fs, cfg, geom, gate), assoc)})
            for corr in ("A", "B"):
                rows.append({"frameset": fs, "variant": lab + f" [corridor {corr}]", "config": cfg, "geom": geom, "gate": gate,
                             "assoc": assoc, "corridor": corr, **summarize(select(fs, cfg, geom, gate, corr), assoc)})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "t_geo_ablation.csv", index=False)
    df[df.corridor.notna()].to_csv(TABLES / "t_geo_by_corridor.csv", index=False)
    # LaTeX: aggregated rows, both frame sets side by side
    agg = df[df.corridor.isna()]
    tex = [r"% generated by evidence_20261028/scripts/s47_tables.py", r"\begin{tabular}{@{}p{0.36\linewidth}rrlrr|rrlr@{}}", r"\toprule",
           r" & \multicolumn{5}{c|}{Dense 5\,Hz stream (all ticks)} & \multicolumn{4}{c}{Authors' 619 frames} \\",
           r"Variant & $n$ assoc./frames & passes & median [95\% CI] (m) & mean & p95 & $n$ & passes & median [95\% CI] & p95 \\", r"\midrule"]
    for lab, *_ in ABL:
        a = agg[(agg.frameset == "dense5hz") & (agg.variant == lab)].iloc[0]
        b = agg[(agg.frameset == "authors619") & (agg.variant == lab)].iloc[0]

        def f(r, k, fmt="{}"):
            v = r.get(k); return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)
        tex.append(f"{lab.replace('_', chr(92) + '_').replace('tau=', '$\\tau$=')} & {f(a,'n_assoc')}/{f(a,'n_frames')} & {f(a,'n_eff_passes')} & "
                   f"{f(a,'median')} {f(a,'median_ci95_pass')} & {f(a,'mean')} & {f(a,'p95')} & {f(b,'n_assoc')}/{f(b,'n_frames')} & "
                   f"{f(b,'n_eff_passes')} & {f(b,'median')} {f(b,'median_ci95_pass')} & {f(b,'p95')} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "t_geo_ablation.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return df


def sensitivity():
    env = json.loads((G / "r95_envelopes.json").read_text())["dense5hz/tau3"]
    q = env["E1_q"]
    rows = []
    for fs in ("dense5hz", "authors619"):
        for cfg in ["C2_heldout", "S_yaw-2", "S_yaw-1", "S_yaw+1", "S_yaw+2", "S_pitch-2", "S_pitch-1", "S_pitch+1", "S_pitch+2",
                    "S_dt-0.5s", "S_dt-0.2s", "S_dt+0.2s", "S_dt+0.5s", "C1_authors_dtGF", "C0_authors", "C3_nominal", "C4_inverted"]:
            geom = "A4_full"
            x = select(fs, cfg, geom)
            a = x[x.id_C2.notna() & (x.id_C2 != "")]
            e = a.err_id.values; d = a.d_h.values
            r = {"frameset": fs, "config": cfg, **summarize(x, "reproj3")}
            if len(e):
                r["cov_published_R95"] = round(float(np.mean(e <= np.minimum(42, 15 + 0.13 * d))), 4)
                r["cov_new_scaled_R95_q%.2f" % q] = round(float(np.mean(e <= q * (15 + 0.13 * d))), 4)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "t_geo_mount_sensitivity.csv", index=False)
    ck = [c for c in df.columns if c.startswith("cov_new")][0]
    tex = [r"% generated by evidence_20261028/scripts/s47_tables.py (dense 5 Hz stream, A4 base-contact, no geofence, reprojection identity)",
           r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
           r"Mount / sync setting & $n$ & median (m) & p95 (m) & cov.\ published $R_{95}$ & cov.\ new $R_{95}$ \\", r"\midrule"]
    for _, r in df[df.frameset == "dense5hz"].iterrows():
        tex.append(f"{r['config'].replace('_', chr(92) + '_')} & {r.get('n_assoc', 0)} & {r.get('median', '--')} & {r.get('p95', '--')} & "
                   f"{100 * r.get('cov_published_R95', np.nan):.1f}\\% & {100 * r.get(ck, np.nan):.1f}\\% \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "t_geo_mount_sensitivity.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return df


def tracks():
    t = pd.read_csv(G / "tracks.csv")
    rows = []
    for (fs, cfg, geom, gate), g in t.groupby(["frameset", "config", "geom", "gate"]):
        h = g[g.hungarian_support.notna()]
        rows.append({"frameset": fs, "config": cfg, "geom": geom, "gate": gate, "n_tracks": len(g), "n_assigned_hungarian35": len(h),
                     "supports_assigned": ";".join(sorted(h.hungarian_support)), "median_err_hungarian": round(h.hungarian_err_m.median(), 2) if len(h) else "",
                     "mean_err_hungarian": round(h.hungarian_err_m.mean(), 2) if len(h) else "",
                     "median_err_nearest_all_tracks": round(g.nearest_err_m.median(), 2), "n_tracks_majority_id_C2": int((g.majority_id_C2.notna()).sum()),
                     "median_err_to_majority_id": round(pd.to_numeric(g.err_to_majority_id, errors="coerce").median(), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "t_geo_tracks.csv", index=False)
    return df


def path_lengths():
    """F-20: one source (the per-frame trajectory CSV, interpolated by the authors to the video frames),
    2D/3D lengths at several declared resampling rates; plus the authors' .meta path_length_in_window_m."""
    R = 6371000.0
    rows = []
    for fid in FLIGHT_ORDER:
        a = traj_arrays(fid)
        t = a["t_rel_s"]
        for rate in ("native", 20.0, 10.0, 5.0, 1.0):
            if rate == "native":
                idx = np.arange(a["n"])
            else:
                tt = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate)
                idx = np.searchsorted(t, tt).clip(0, a["n"] - 1)
            lat, lon, alt = a["lat"][idx], a["lon"][idx], a["alt_msl"][idx]
            dn = np.radians(np.diff(lat)) * R
            de = np.radians(np.diff(lon)) * R * np.cos(np.radians(lat[:-1]))
            dz = np.diff(alt)
            rows.append({"flight_id": fid, "rate_label": f"{rate} Hz" if rate != "native" else "native (one row per video frame, ~58 Hz)",
                         "rate_hz": rate if rate != "native" else round(a["fps"], 2), "n_samples": len(idx),
                         "len_2d_m": round(float(np.hypot(dn, de).sum()), 1), "len_3d_m": round(float(np.sqrt(dn ** 2 + de ** 2 + dz ** 2).sum()), 1)})
        m = a["meta"]
        rows.append({"flight_id": fid, "rate_label": "meta.path_length_in_window_m (.bin, method unpublished)", "len_3d_m": round(m["path_length_in_window_m"], 1),
                     "n_samples": m.get("gps_msgs", "")})
    df = pd.DataFrame(rows)
    tot = df[~df.rate_label.str.startswith("meta")]
    agg = tot.groupby("rate_label", sort=False)[["len_2d_m", "len_3d_m"]].sum().reset_index()
    agg["flight_id"] = "TOTAL"
    df = pd.concat([df, agg], ignore_index=True)
    df.loc[len(df), ["flight_id", "rate_label", "len_3d_m"]] = ["TOTAL", "meta.path_length_in_window_m (paper's 8380.0)", round(sum(traj_arrays(f)["meta"]["path_length_in_window_m"] for f in FLIGHT_ORDER), 1)]
    df.to_csv(TABLES / "t_geo_path_lengths.csv", index=False)
    tex = [r"% generated by evidence_20261028/scripts/s47_tables.py", r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
           r"Sampling of the trajectory CSV & 2D length (m) & 3D length (m) \\", r"\midrule"]
    for _, r in df[df.flight_id == "TOTAL"].iterrows():
        l2 = "--" if pd.isna(r.get("len_2d_m")) else f"{r['len_2d_m']:,.1f}"
        tex.append(f"{str(r['rate_label']).replace('_', chr(92) + '_')} & {l2} & {r['len_3d_m']:,.1f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "t_geo_path_lengths.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    # alt_msl medians (F-20: M_20_1 'high-altitude' claim)
    alt = pd.DataFrame([{"flight_id": f, "median_alt_msl": float(np.median(traj_arrays(f)["alt_msl"])),
                         "median_rel_alt": float(np.median(traj_arrays(f)["rel_alt"])), "terrain_ref_msl_takeoff": traj_arrays(f)["meta"]["terrain_ref_msl"]}
                        for f in FLIGHT_ORDER])
    # F-21: GT elevations vs take-off reference
    gt = pd.DataFrame(GT)[["id", "corridor", "terrain_msl", "h_top_m"]]
    refs = {f: traj_arrays(f)["meta"]["terrain_ref_msl"] for f in FLIGHT_ORDER}
    gt["closest_takeoff_ref"] = [min(refs.items(), key=lambda kv: abs(kv[1] - z))[0] for z in gt.terrain_msl]
    gt["closest_takeoff_ref_msl"] = [refs[k] for k in gt.closest_takeoff_ref]
    gt["abs_diff_m"] = (gt.terrain_msl - gt.closest_takeoff_ref_msl).abs().round(2)
    gt["dem_in_package"] = any(p.suffix.lower() in (".tif", ".tiff", ".asc", ".img") for p in (FLIGHTS.parent / "pnoa").iterdir())
    gt.to_csv(TABLES / "t_geo_gt_elevation.csv", index=False)
    alt.to_csv(TABLES / "t_geo_alt_profile.csv", index=False)
    return df, gt, alt


def old_vs_new(abl, sens):
    def g(fs, lab, k, corr=None):
        x = abl[(abl.frameset == fs) & (abl.variant == (lab if corr is None else lab + f" [corridor {corr}]"))]
        return x.iloc[0][k] if len(x) else ""
    P = ABL[9][0]; R0 = ABL[0][0]; N0 = ABL[1][0]
    env = json.loads((G / "r95_envelopes.json").read_text())
    oos = pd.read_csv(TABLES / "t_geo_r95_oos.csv")
    po = oos[(oos.set == "dense5hz/tau3") & (oos.heldout_flight == "POOLED (LOFO)")].iloc[0]
    rows = [
        ("Unique-frame median A4 (m)", "13.33 (n=259, ROW gate, nearest GT)", f"{g('authors619', R0, 'median')} reproduced; PRIMARY dense: {g('dense5hz', P, 'median')} {g('dense5hz', P, 'median_ci95_pass')} (n={g('dense5hz', P, 'n_assoc')}, {g('dense5hz', P, 'n_eff_passes')} passes)"),
        ("Unique-frame p95 A4 (m)", "26.97", f"PRIMARY dense: {g('dense5hz', P, 'p95')}; authors' frames, same pipeline: {g('authors619', P, 'p95')}"),
        ("Pre-geofence mean / p95 (m)", "40.56 / 94.67 (pooled)", f"reproduced (pooled, nearest GT); unique-frame without geofence, nearest GT: mean {g('authors619', N0, 'mean')}, p95 {g('authors619', N0, 'p95')}"),
        ("Unassociated boxes (no support within 3 deg)", "not reported (all forced to nearest GT)", f"dense: {g('dense5hz', P, 'n_unassoc')}/{g('dense5hz', P, 'n_frames')} frames; authors' frames: {g('authors619', P, 'n_unassoc')}/{g('authors619', P, 'n_frames')}"),
        ("Corridor A median (m)", "not reported separately", f"dense: {g('dense5hz', P, 'median', 'A')} (p95 {g('dense5hz', P, 'p95', 'A')})"),
        ("Corridor B median (m)", "9.43 (pooled)", f"dense: {g('dense5hz', P, 'median', 'B')} (p95 {g('dense5hz', P, 'p95', 'B')}); with authors' in-sample mount: {g('dense5hz', ABL[2][0], 'median', 'B')}"),
        ("R95 coverage", "94.4% (372/394) in-sample", f"published envelope, LOFO: {100 * po['cov_E0']:.1f}% ({int(po['k_E0'])}/{int(po['n_test'])}); scaled conformal LOFO: {100 * po['cov_E1']:.1f}% {po['passboot95_E1']}; range-conditional: {100 * po['cov_E2']:.1f}%"),
        ("R95 at 215 m / halo cap", "42 m cap; 45 m = 10 r_halo,max", f"scaled conformal (all data): {env['dense5hz/tau3']['E1_R95_at_215']:.1f} m -> r_halo,max {env['dense5hz/tau3']['r_halo_max_new_E1']:.2f} m; range-conditional max {env['dense5hz/tau3']['E2_R95_max']:.1f} m"),
        ("Effective sample", "4 flights, 13 supports", f"dense: {g('dense5hz', P, 'flights')} flights, {g('dense5hz', P, 'n_eff_passes')} flight x support passes with associated detections"),
    ]
    pd.DataFrame(rows, columns=["quantity", "paper", "new"]).to_csv(TABLES / "t_geo_old_vs_new.csv", index=False)


def disputed_sensitivity():
    """Primary setting with/without the boxes whose reprojection identity (P1, P10) disagrees with the
    nearest GT (P2, P9): visual inspection (contact_P1_P2_*, contact_P9_P10_*) suggests these are P2/P9
    boxes pulled to P1/P10 by the lenient vertical-overlap criterion. Pending human labels."""
    rows = []
    for fs in ("dense5hz", "authors619"):
        x = select(fs, "C2_heldout", "A4_full")
        x = x[x.id_C2.notna() & (x.id_C2 != "")]
        disp = ((x.id_C2 == "P1") & (x.nearest_id == "P2")) | ((x.id_C2 == "P10") & (x.nearest_id == "P9"))
        for lab, y in (("all associated", x), ("excluding disputed P1/P2 and P10/P9", x[~disp])):
            for c in ("ALL", "A", "B"):
                z = y if c == "ALL" else y[y.corridor == c]
                if not len(z):
                    continue
                lo, hi = cluster_boot_ci(z.err_id.values, (z.flight_id + ":" + z.id_C2).values)
                rows.append({"frameset": fs, "subset": lab, "corridor": c, "n": len(z), "n_disputed_removed": int(disp.sum()) if lab.startswith("excl") else 0,
                             "median": round(float(z.err_id.median()), 2), "median_ci95_pass": f"[{lo:.2f}, {hi:.2f}]",
                             "p95": round(float(z.err_id.quantile(0.95)), 2),
                             "cov_published_R95": round(float((z.err_id <= np.minimum(42, 15 + 0.13 * z.d_h)).mean()), 4)})
    df = pd.DataFrame(rows); df.to_csv(TABLES / "t_geo_disputed_identity_sensitivity.csv", index=False)
    return df


def main():
    print(disputed_sensitivity().to_string())
    abl = ablation()
    sens = sensitivity()
    tr = tracks()
    pl, gt, alt = path_lengths()
    old_vs_new(abl, sens)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(abl[abl.corridor.isna()][["frameset", "variant", "n_frames", "n_assoc", "median", "median_ci95_pass", "mean", "p95", "n_eff_passes", "flights"]].to_string())
    print(abl[abl.corridor.notna() & abl.variant.str.startswith(("PRIMARY", "Paper", "Authors' setting without geofence, identity", "Held-out mount, A3"))][["frameset", "variant", "n_assoc", "median", "median_ci95_pass", "p95", "n_eff_passes"]].to_string())
    print(sens.to_string()); print(tr.to_string()); print(pl.to_string()); print(gt.to_string()); print(alt.to_string())


if __name__ == "__main__":
    main()
