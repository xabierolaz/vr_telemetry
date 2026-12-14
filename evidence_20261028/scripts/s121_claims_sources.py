# -*- coding: utf-8 -*-
"""S121 - Sources of the numbers of the SIMPAT manuscript for claims_ledger.py (agent L, round 3).

claims_ledger.py only reads JSON. Many numbers of pipeline_b_concept.tex live in CSV tables, in strings
such as "86.03 [84.69, 87.38]", or are simple derived quantities (a sum of per-flight counts, a ratio,
a min/max over rows). This script reads those sources and writes one JSON with one entry per value:

    tables/claims_sources_simpat.json
    {"values": {<key>: {"value": float, "source": <file>, "select": <row filter>, "field": <column>,
                        "how": <derivation>}}}

The registry reproducibility/claims_registry_simpat.json points to /values/<key>/value. Values that already
sit in a JSON file of tables/ are referenced there directly by the registry and are not repeated here.
Nothing is typed by hand: every value is read or computed from a file named in "source".

Some inputs live in local_data/ (git-ignored, available on request; see Data availability). Their values are
copied here with the path and SHA-256 of the file, so that the ledger can run from the public package.

Round 4 (agent W3): also reads the matched-task tables of agent V4 (t_v4_*) and the policy tables of agent T5 (t_t5_*),
and writes reproducibility/claims_registry_simpat.json itself: claims R4-* are built from the literal snippets in CLAIMS
(numbers to check written between double angle quotes); round-3 claims whose regex still locates exactly once in the
manuscript are kept; the others are dropped because their text was rewritten. Check with
  meta-investigacion/tools/audit/claims_ledger.py --root <paper> --registry reproducibility/claims_registry_simpat.json

Run:  python s121_claims_sources.py      (standard library only)
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

EVID = Path(__file__).resolve().parents[1]
ROOT = EVID.parent
T = EVID / "tables"
LD = ROOT / "local_data" / "evidence_20261028"
OUT = T / "claims_sources_simpat.json"

VALUES: dict[str, dict] = {}
FILES: dict[str, str] = {}


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT.resolve()).as_posix()


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    FILES[rel(path)] = sha(path)
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def jload(path: Path):
    FILES[rel(path)] = sha(path)
    return json.loads(path.read_text(encoding="utf-8"))


def pick(rs: list[dict], **flt) -> dict:
    m = [r for r in rs if all(r.get(k) == v for k, v in flt.items())]
    if len(m) != 1:
        raise LookupError(f"{len(m)} rows for {flt}")
    return m[0]


NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def lead(s: str) -> float:
    """Leading number of a cell such as '86.03 [84.69, 87.38]'."""
    return float(NUM.match(s.strip()).group(0))


def ci(s: str) -> tuple[float, float]:
    """Interval '[lo, hi]' contained in a cell."""
    a, b = re.search(r"\[([^\]]+)\]", s).group(1).split(",")
    return float(a), float(b)


def put(key: str, value: float, source: Path, select=None, field=None, how=None):
    if key in VALUES:
        raise KeyError(f"duplicate key {key}")
    VALUES[key] = {"value": float(value), "source": rel(source), "select": select, "field": field, "how": how}


def put_row(key, path, rs, field, how=None, conv=float, **flt):
    r = pick(rs, **flt)
    put(key, conv(r[field]), path, flt, field, how)


# ------------------------------------------------------------------------------------------------
def flights_and_inputs():
    p = T / "t_geo_path_lengths.csv"; rs = rows(p)
    flights = ["M_20_1RR", "M_20_1R", "M_20_1", "M_1_LiDAR+RGB"]
    tag = {"M_20_1RR": "rr", "M_20_1R": "r", "M_20_1": "m201", "M_1_LiDAR+RGB": "m1"}
    native = 'native (one row per video frame, ~58 Hz)'
    tot = 0
    for f in flights:
        put_row(f"frames_{tag[f]}", p, rs, "n_samples", flight_id=f, rate_label=native)
        tot += float(pick(rs, flight_id=f, rate_label=native)["n_samples"])
        put_row(f"len2d_{tag[f]}", p, rs, "len_2d_m", flight_id=f, rate_label="5.0 Hz")
        put_row(f"len3d_{tag[f]}", p, rs, "len_3d_m", flight_id=f, rate_label="5.0 Hz")
    put("frames_total", tot, p, {"rate_label": native}, "n_samples", "sum over the four flights")
    put_row("len2d_total", p, rs, "len_2d_m", flight_id="TOTAL", rate_label="5.0 Hz")
    put_row("len3d_total", p, rs, "len_3d_m", flight_id="TOTAL", rate_label="5.0 Hz")
    nat = float(pick(rs, flight_id="TOTAL", rate_label=native)["len_2d_m"])
    five = float(pick(rs, flight_id="TOTAL", rate_label="5.0 Hz")["len_2d_m"])
    put("jitter_inflation_pct", 100 * (nat / five - 1), p, {"flight_id": "TOTAL"}, "len_2d_m",
        "100*(native/5 Hz - 1)")

    p = ROOT / "reproducibility" / "flights" / "corridor_ground_truth.csv"; rs = rows(p)
    put("n_supports", len(rs), p, None, "id", "number of surveyed supports")
    put("h_pole", sorted({float(r["h_top_m"]) for r in rs if r["corridor"] == "A"})[0], p, {"corridor": "A"}, "h_top_m")
    put("h_tower", sorted({float(r["h_top_m"]) for r in rs if r["corridor"] == "B"})[0], p, {"corridor": "B"}, "h_top_m")
    put("n_supports_A", sum(r["corridor"] == "A" for r in rs), p, {"corridor": "A"}, "id", "count")
    put("n_supports_B", sum(r["corridor"] == "B" for r in rs), p, {"corridor": "B"}, "id", "count")

    p = T / "t_geo_sync.csv"; rs = rows(p)
    v = [float(r["dt_s_gtfree"]) for r in rs]
    put("sync_min_s", min(v), p, None, "dt_s_gtfree", "min over flights")
    put("sync_max_s", max(v), p, None, "dt_s_gtfree", "max over flights")
    r = pick(rs, flight_id="M_1_LiDAR+RGB")
    put("sync_B_s", float(r["dt_s_gtfree"]), p, {"flight_id": "M_1_LiDAR+RGB"}, "dt_s_gtfree")
    lo, hi = ci(r["dt_s_boot95"])
    put("sync_B_lo", lo, p, {"flight_id": "M_1_LiDAR+RGB"}, "dt_s_boot95[0]")
    put("sync_B_hi", hi, p, {"flight_id": "M_1_LiDAR+RGB"}, "dt_s_boot95[1]")

    p = T / "t_twinB_tracks.csv"; rs = rows(p)
    put("n_tracks", len(rs), p, None, "track", "count")
    for role in ("assigned", "duplicate", "phantom"):
        put(f"n_{role}", sum(r["role"] == role for r in rs), p, {"role": role}, "track", "count")
    for f in flights:
        put(f"n_phantom_{tag[f]}", sum(r["role"] == "phantom" and r["flight_id"] == f for r in rs), p,
            {"role": "phantom", "flight_id": f}, "track", "count")
    d = [float(r["dist_to_support_m"]) for r in rs if r["role"] == "assigned"]
    put("assigned_dist_min", min(d), p, {"role": "assigned"}, "dist_to_support_m", "min")
    put("assigned_dist_max", max(d), p, {"role": "assigned"}, "dist_to_support_m", "max")
    put("phantom_nearest_m", min(float(r["dist_to_support_m"]) for r in rs if r["role"] == "phantom"), p,
        {"role": "phantom"}, "dist_to_support_m", "min")
    r = max((r for r in rs if r["role"] == "duplicate"), key=lambda r: int(r["n_obs"]))
    put("dup_max_nobs", float(r["n_obs"]), p, {"track": r["track"]}, "n_obs", "duplicate with most detections")
    put("dup_max_dist", float(r["dist_to_support_m"]), p, {"track": r["track"]}, "dist_to_support_m")

    p = LD / "T4" / "s83_checks.json"; d = jload(p)
    put("blind_support_ticks", sum(v["blind_ticks"] for v in d["support_feed_blind_vs_reproj"].values()), p, None,
        "support_feed_blind_vs_reproj/*/blind_ticks", "sum over flights")
    put("verify_blind_vs_s30_maxdiff", d["verify_sim_vs_s30_max_abs_diff"], p, None, "verify_sim_vs_s30_max_abs_diff")

    p = T / "t_cell_twin_meta_main.json"; d = jload(p)
    put("verify_cell_vs_t4_maxdiff", max(v["max_abs_diff"] for v in d["check_vs_t4"].values()), p, None,
        "check_vs_t4/*/max_abs_diff", "max over C0, Ccal, Ctrace_shift")

    p = T / "t_geo_ablation.csv"; rs = rows(p)
    prim = 'PRIMARY: held-out mount, A4 base-contact for both, no geofence, reprojection tau=3 deg'
    put_row("geo_frames", p, rs, "n_frames", frameset="dense5hz", variant=prim)
    put_row("geo_assoc", p, rs, "n_assoc", frameset="dense5hz", variant=prim)
    put_row("geo_unassoc3", p, rs, "n_unassoc", frameset="dense5hz", variant=prim)
    put_row("geo_passes", p, rs, "n_eff_passes", frameset="dense5hz", variant=prim)
    put_row("geo_unassoc5", p, rs, "n_unassoc", frameset="dense5hz", variant="  same, association tau=5 deg")
    put_row("geo_unassoc8", p, rs, "n_unassoc", frameset="dense5hz", variant="  same, association tau=8 deg")
    leak = "Paper reproduction: authors' mount & dt, A4 authors' rule, hard-coded ROW, nearest GT"
    put_row("geo_leaky_median", p, rs, "median", frameset="dense5hz", variant=leak)


def wire():
    p = T / "t_wire_bitrate_G.csv"; rs = rows(p)
    cols = {"pose": "pose_kbps", "obsavg": "obstacle_kbps_mission_avg", "obsact": "obstacle_kbps_active_5hz",
            "totavg": "total_kbps_mission_avg", "totact": "total_kbps_active_pass"}
    for R in ("1", "2"):
        for h in ("0", "40"):
            for k, c in cols.items():
                put_row(f"wire_{k}_R{R}_h{h}", p, rs, c, obstacle_feed="dense_G_feed", R=R, headers_B_per_packet=h)


def video():
    p = T / "t_cell_video_gt_task.csv"; rs = rows(p)
    sel = {"h264": "h264", "h265": "h265", "h264m": "h264_mem1s", "h265m": "h265_mem1s", "twin": "twin_B",
           "ref": "ref720", "ir": "h264ir", "fec": "h264fec"}
    for cond in ("Ccal", "Ccell", "lossless"):
        for k, s in sel.items():
            for tau in ("3.0", "8.0"):
                m = [r for r in rs if r["stream"] == s and r["tau_deg"] == tau and r["condition"] == cond
                     and r["stat"] == "pairW_ALL4"]
                if len(m) != 1:
                    continue
                r = m[0]; t = tau[0]
                flt = {"stream": s, "tau_deg": tau, "condition": cond, "stat": "pairW_ALL4"}
                put(f"gt_{cond}_{k}_{t}", float(r["mean"]), p, flt, "mean")
                if r["lo"]:
                    put(f"gt_{cond}_{k}_{t}_lo", float(r["lo"]), p, flt, "lo")
                    put(f"gt_{cond}_{k}_{t}_hi", float(r["hi"]), p, flt, "hi")
    put_row("gt_pairs_all", p, rs, "pairs", stream="twin_B", tau_deg="3.0", condition="Ccal", stat="pairW_ALL4")
    tw = float(pick(rs, stream="twin_B", tau_deg="3.0", condition="Ccal", stat="pairW_ALL4")["mean"])
    for k in ("h264", "h265"):
        for tau in ("3.0", "8.0"):
            v = float(pick(rs, stream=k, tau_deg=tau, condition="Ccal", stat="pairW_ALL4")["mean"])
            put(f"ratio_twin_{k}_{tau[0]}", tw / v, p, {"condition": "Ccal", "stat": "pairW_ALL4", "tau_deg": tau},
                "mean", f"twin_B / {k}")
    for clip in ("A1", "A2", "A3", "B1"):
        r = pick(rs, stream="twin_B", tau_deg="3.0", condition="Ccal", stat=f"rate_{clip}")
        r2 = pick(rs, stream="h265", tau_deg="3.0", condition="Ccal", stat=f"rate_{clip}")
        r3 = pick(rs, stream="h264", tau_deg="3.0", condition="Ccal", stat=f"rate_{clip}")
        put(f"twin_lead_{clip}", float(r["mean"]) - max(float(r2["mean"]), float(r3["mean"])), p,
            {"condition": "Ccal", "stat": f"rate_{clip}"}, "mean", "twin minus best video (positive = twin leads)")
    mem = [float(pick(rs, stream=s, tau_deg=t, condition="Ccal", stat="pairW_ALL4")["mean"])
           for s in ("h264_mem1s", "h265_mem1s") for t in ("3.0",)]
    put("mem_3_min", min(mem), p, {"condition": "Ccal", "stream": "h26x_mem1s", "tau_deg": "3.0"}, "mean", "min")
    put("mem_3_max", max(mem), p, {"condition": "Ccal", "stream": "h26x_mem1s", "tau_deg": "3.0"}, "mean", "max")
    mem = [float(pick(rs, stream=s, tau_deg="8.0", condition="Ccal", stat="pairW_ALL4")["mean"])
           for s in ("h264_mem1s", "h265_mem1s")]
    put("mem_8_min", min(mem), p, {"condition": "Ccal", "stream": "h26x_mem1s", "tau_deg": "8.0"}, "mean", "min")
    put("mem_8_max", max(mem), p, {"condition": "Ccal", "stream": "h26x_mem1s", "tau_deg": "8.0"}, "mean", "max")

    p = T / "t_cell_video_means.csv"; rs = rows(p)
    for cond in ("Ccal", "Ccell", "Ccell_C", "lossless"):
        for s in ("h264", "h265", "h264ir", "h264fec"):
            for met, w in (("recall_fresh_pct", "PW"), ("frozen_pct", "EW"), ("stale_new_pct", "EW"),
                           ("corrupt30_pct", "EW"), ("pkt_loss_realised", "EW")):
                flt = dict(condition=cond, stream=s, metric=met, clips="ALL4", weight=w)
                r = pick(rs, **flt)
                sc = 100.0 if met == "pkt_loss_realised" else 1.0
                put(f"vm_{cond}_{s}_{met}", sc * float(r["mean"]), p, flt, "mean", "x100" if sc != 1 else None)
                if r["lo"] != "":
                    put(f"vm_{cond}_{s}_{met}_lo", sc * float(r["lo"]), p, flt, "lo")
                    put(f"vm_{cond}_{s}_{met}_hi", sc * float(r["hi"]), p, flt, "hi")
    a = float(pick(rs, condition="lossless", stream="h264", metric="recall_fresh_pct", clips="ALL4", weight="PW")["mean"])
    b = float(pick(rs, condition="Ccal", stream="h264", metric="recall_fresh_pct", clips="ALL4", weight="PW")["mean"])
    c = float(pick(rs, condition="lossless", stream="h265", metric="recall_fresh_pct", clips="ALL4", weight="PW")["mean"])
    d = float(pick(rs, condition="Ccal", stream="h265", metric="recall_fresh_pct", clips="ALL4", weight="PW")["mean"])
    put("ownref_linkcost_min", min(a - b, c - d), p, {"metric": "recall_fresh_pct", "weight": "PW"}, "mean",
        "min(lossless - Ccal) over H.264, H.265")
    put("ownref_linkcost_max", max(a - b, c - d), p, {"metric": "recall_fresh_pct", "weight": "PW"}, "mean",
        "max(lossless - Ccal) over H.264, H.265")
    pc = float(pick(rs, condition="Ccal", stream="h264", metric="pkt_loss_realised", clips="ALL4", weight="EW")["mean"])
    pcc = float(pick(rs, condition="Ccell_C", stream="h264", metric="pkt_loss_realised", clips="ALL4", weight="EW")["mean"])
    put("loss_ratio_cal_vs_cellC", pc / pcc, p, {"stream": "h264", "metric": "pkt_loss_realised"}, "mean", "Ccal / Ccell_C")

    p = T / "t_cell_twin_window.csv"; rs = rows(p)
    for cond in ("Ccal", "Ccell", "Ccell_C", "lossless"):
        r = next(r for r in rs if r["condition"] == cond and r["clip"].startswith("ALL"))
        for f in ("inst_none_live_all_pct", "inst_none_live_link_all_pct", "inst_none_live_det_all_pct",
                  "stale_ent_pct", "stale_ent_link_pct", "stale_ent_det_pct"):
            put(f"tw_{cond}_{f}", float(r[f]), p, {"condition": cond, "clip": r["clip"]}, f)
            if f + "_lo" in r and r[f + "_lo"] != "":
                put(f"tw_{cond}_{f}_lo", float(r[f + "_lo"]), p, {"condition": cond, "clip": r["clip"]}, f + "_lo")
                put(f"tw_{cond}_{f}_hi", float(r[f + "_hi"]), p, {"condition": cond, "clip": r["clip"]}, f + "_hi")

    p = T / "t_twinB_video_window.csv"; rs = rows(p)
    r = next(r for r in rs if r["condition"] == "C1" and r["clip"].startswith("ALL"))
    for f in ("inst_none_live_all_pct", "inst_none_live_link_all_pct"):
        put(f"twB_C1_{f}", float(r[f]), p, {"condition": "C1", "clip": r["clip"]}, f)
    put("T_B_stress_grid", float(r["T_B_s"]), p, {"condition": "C1", "clip": r["clip"]}, "T_B_s")

    p = T / "t_videoW_means.csv"; rs = rows(p)
    v = [float(pick(rs, condition="C1", kbps="500", stream=s, metric="stale_new_pct", clips="ALL4", weight="EW")["mean"])
         for s in ("h264", "h265", "h264ir", "h264fec")]
    put("C1_video_stale_min", min(v), p, {"condition": "C1", "kbps": "500", "metric": "stale_new_pct", "clips": "ALL4",
                                          "weight": "EW"}, "mean", "min over the four streams")
    put("C1_video_stale_max", max(v), p, {"condition": "C1", "kbps": "500", "metric": "stale_new_pct", "clips": "ALL4",
                                          "weight": "EW"}, "mean", "max over the four streams")

    p = T / "t_videoW_rate.csv"; rs = rows(p)
    for k in ("250", "1000"):
        for s in ("h264", "h265"):
            put_row(f"rate_{s}_{k}", p, rs, "mean", condition="Ccal", kbps=k, stream=s, metric="recall_fresh_pct",
                    clips="ALL4", weight="PW")

    p = T / "t_videoW_residual.csv"; rs = rows(p)
    def res(metric, stream, pg, w):
        return pick(rs, clips="ALL4", weight=w, metric=metric, stream=stream, p_good=pg)
    for pg, tagg in (("0.0056", "056"), ("0.02", "2")):
        r = res("recall_fresh_pct", "h264fec", pg, "PW")
        flt = {"clips": "ALL4", "weight": "PW", "metric": "recall_fresh_pct", "stream": "h264fec", "p_good": pg}
        put(f"res_fec_dd_{tagg}", float(r["dd"]), p, flt, "dd")
        put(f"res_fec_dd_{tagg}_lo", float(r["dd_lo"]), p, flt, "dd_lo")
        put(f"res_fec_dd_{tagg}_hi", float(r["dd_hi"]), p, flt, "dd_hi")
    r = res("corrupt30_pct", "h264ir", "0.02", "EW")
    flt = {"clips": "ALL4", "weight": "EW", "metric": "corrupt30_pct", "stream": "h264ir", "p_good": "0.02"}
    put("res_ir_c30_dd_2", -float(r["dd"]), p, flt, "dd", "sign flipped: reduction")
    put("res_ir_c30_dd_2_lo", -float(r["dd_hi"]), p, flt, "dd_hi", "sign flipped")
    put("res_ir_c30_dd_2_hi", -float(r["dd_lo"]), p, flt, "dd_lo", "sign flipped")
    gaps = [-float(res("recall_fresh_pct", s, pg, "PW")["d_prot"]) for s in ("h264ir", "h264fec") for pg in ("0.0056", "0.02")]
    put("res_prot_gap_min", min(gaps), p, {"metric": "recall_fresh_pct", "weight": "PW", "p_good": "0.0056|0.02"},
        "d_prot", "min of -(protected - plain H.264) over IR, FEC and p_G > 0")
    put("res_prot_gap_max", max(gaps), p, {"metric": "recall_fresh_pct", "weight": "PW", "p_good": "0.0056|0.02"},
        "d_prot", "max of -(protected - plain H.264) over IR, FEC and p_G > 0")

    p = T / "t_videoW_x265.csv"; rs = rows(p)
    diffs = []
    for k in sorted({r["kbps_target"] for r in rs if r["clip"] == "A1" and r["codec"] == "h265"}, key=int):
        o = pick(rs, clip="A1", codec="h265", arm="ours", kbps_target=k)
        a = pick(rs, clip="A1", codec="h265", arm="authors", kbps_target=k)
        diffs.append(float(o["psnr_y_vs_ref_db"]) - float(a["psnr_y_vs_ref_db"]))
    put("x265_psnr_gap_min", min(diffs), p, {"clip": "A1", "codec": "h265"}, "psnr_y_vs_ref_db", "min over rates of ours - authors")
    put("x265_psnr_gap_max", max(diffs), p, {"clip": "A1", "codec": "h265"}, "psnr_y_vs_ref_db", "max over rates of ours - authors")
    put_row("x265_old_recall_500", p, rs, "clean_recall_pct", clip="A1", codec="h265", arm="authors", kbps_target="500")
    put_row("x265_new_recall_500", p, rs, "clean_recall_pct", clip="A1", codec="h265", arm="ours", kbps_target="500")
    put("x264_build_maxdiff", max(abs(float(r["diff_vs_authors_pp"])) for r in rs
                                  if r["codec"] == "h264" and r["arm"] == "ours" and r["diff_vs_authors_pp"] != ""),
        p, {"codec": "h264", "arm": "ours"}, "diff_vs_authors_pp", "max |diff| over rates")

    p = T / "t_videoW_gt_task_checks.json"; d = jload(p)
    put("gt_validation_rollouts", d["validation_rollouts"], p, None, "validation_rollouts")
    put("gt_validation_agree", d["validation_rollouts"] - d["validation_mismatches"], p, None,
        "validation_rollouts - validation_mismatches")

    p = T / "t_video2_clean_vs_rate.csv"; rs = rows(p)
    tot = 0
    for clip in ("A1", "A2", "A3", "B1"):
        r = pick(rs, clip=clip, config="h264", kbps_target="500")
        put(f"refpos_{clip}", float(r["n_pos"]), p, {"clip": clip, "config": "h264", "kbps_target": "500"}, "n_pos")
        tot += float(r["n_pos"])
    put("refpos_total", tot, p, {"config": "h264", "kbps_target": "500"}, "n_pos", "sum over clips")


def twin():
    p = T / "t_twinB_pareto.csv"; rs = rows(p)
    for cond in ("C0", "Ccal", "C1", "Cstress"):
        for pol in ("HoldLast", "AoI2", "AoI30", "EpiR1", "EpiPD", "Bernoulli", "Persistence"):
            r = pick(rs, condition=cond, policy=pol)
            for m in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL"):
                put(f"par_{cond}_{pol}_{m}", float(r[m + "_mean"]), p, {"condition": cond, "policy": pol}, m + "_mean")
                if cond == "Ccal" and "[" in r[m]:
                    lo, hi = ci(r[m])
                    put(f"par_{cond}_{pol}_{m}_lo", max(0.0, lo), p, {"condition": cond, "policy": pol}, m,
                        "CI lower limit, truncated at 0")
                    put(f"par_{cond}_{pol}_{m}_hi", hi, p, {"condition": cond, "policy": pol}, m, "CI upper limit")
            if r["ep_loss_warned_pooled_pct"] not in ("", "n/a"):
                put(f"par_{cond}_{pol}_warned", float(r["ep_loss_warned_pooled_pct"]), p,
                    {"condition": cond, "policy": pol}, "ep_loss_warned_pooled_pct")
        r = pick(rs, condition=cond, policy="EpiR1")
        put(f"live_post_{cond}", lead(r["live_F_post"]), p, {"condition": cond, "policy": "EpiR1"}, "live_F_post")
        put(f"live_all_{cond}", lead(r["live_F_all"]), p, {"condition": cond, "policy": "EpiR1"}, "live_F_all")
        if cond == "Ccal":
            lo, hi = ci(r["live_F_post"])
            put("live_post_Ccal_lo", lo, p, {"condition": cond, "policy": "EpiR1"}, "live_F_post", "CI")
            put("live_post_Ccal_hi", hi, p, {"condition": cond, "policy": "EpiR1"}, "live_F_post", "CI")
    put_row("ep_loss_total_Ccal", p, rs, "ep_loss_total", condition="Ccal", policy="EpiR1")
    w = [float(pick(rs, condition="Ccal", policy=x)["ep_loss_warned_pooled_pct"]) for x in ("Bernoulli", "Persistence")]
    put("filters_warned_min", min(w), p, {"condition": "Ccal", "policy": "Bernoulli|Persistence"},
        "ep_loss_warned_pooled_pct", "min")
    put("filters_warned_max", max(w), p, {"condition": "Ccal", "policy": "Bernoulli|Persistence"},
        "ep_loss_warned_pooled_pct", "max")
    for m in ("UNW_all", "NUIS_F", "OOFA", "DEL"):
        v = [float(pick(rs, condition="Ccal", policy=x)[m + "_mean"]) for x in ("Bernoulli", "Persistence")]
        put(f"filters_{m}_min", min(v), p, {"condition": "Ccal", "policy": "Bernoulli|Persistence"}, m + "_mean", "min")
        put(f"filters_{m}_max", max(v), p, {"condition": "Ccal", "policy": "Bernoulli|Persistence"}, m + "_mean", "max")
    a = pick(rs, condition="Ccal", policy="EpiR1"); b = pick(rs, condition="Ccal", policy="EpiPD")
    put("epipd_nuis_removed", float(a["NUIS_F_mean"]) - float(b["NUIS_F_mean"]), p,
        {"condition": "Ccal", "policy": "EpiR1 - EpiPD"}, "NUIS_F_mean", "difference of means")

    p = T / "t_cell_twin_main.csv"; rs = rows(p)
    put_row("live_post_Ccell", p, rs, "mean_rollouts", condition="Ccell", policy="EpiR1", metric="live_F_post")
    put_row("cell_hold_unwloss", p, rs, "mean_rollouts", condition="Ccell", policy="HoldLast", metric="UNW_loss")
    put_row("cellC_loss_episodes", p, rs, "n_loss_episodes", condition="Ccell_C", policy="EpiR1", metric="ep_loss_warned_pct")
    put_row("cellC_warned", p, rs, "pooled_warned_pct", condition="Ccell_C", policy="EpiR1", metric="ep_loss_warned_pct")
    put_row("cell_loss_episodes", p, rs, "n_loss_episodes", condition="Ccell", policy="EpiR1", metric="ep_loss_warned_pct")
    put_row("cell_realised_dg_loss", p, rs, "realised_datagram_loss_pct", condition="Ccell", policy="EpiR1", metric="live_F_post")
    put_row("cellC_realised_dg_loss", p, rs, "realised_datagram_loss_pct", condition="Ccell_C", policy="EpiR1", metric="live_F_post")
    c0 = {(r["policy"], r["metric"]): float(r["mean_rollouts"]) for r in rs if r["condition"] == "C0" and r["mean_rollouts"] != ""}
    diffs = [abs(float(r["mean_rollouts"]) - c0[(r["policy"], r["metric"])]) for r in rs
             if r["condition"] == "Ccell" and r["metric"] in ("UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL")
             and r["mean_rollouts"] != ""]
    put("cell_vs_lossless_maxdiff", max(diffs), p, {"condition": "Ccell vs C0", "metric": "UNW,UNW_loss,NUIS,OOFA,DEL"},
        "mean_rollouts", "max |Ccell - C0| over the ten policies")

    p = T / "t_twinB_ci_between.csv"; rs = rows(p)
    for pol, m in (("EpiR1", "live_F_post"), ("EpiR1", "UNW_all"), ("EpiR1", "NUIS_F"), ("Bernoulli", "DEL")):
        r = pick(rs, condition="Ccal", policy=pol, metric=m)
        lo, hi = ci(r["pass_boot_ci95"])
        put(f"pass_{pol}_{m}_lo", max(0.0, lo), p, {"condition": "Ccal", "policy": pol, "metric": m}, "pass_boot_ci95",
            "lower limit, truncated at 0")
        put(f"pass_{pol}_{m}_hi", hi, p, {"condition": "Ccal", "policy": pol, "metric": m}, "pass_boot_ci95")
    # the nine headline rows of Table tab:ci-between (same selection as s120_paper_tables.tab_ci_between)
    head = [("EpiR1", "live_F_post"), ("EpiR1", "UNW_all"), ("EpiR1", "NUIS_F"), ("EpiR1", "OOFA"),
            ("HoldLast", "UNW_all"), ("HoldLast", "UNW_loss"), ("Bernoulli", "UNW_all"), ("Bernoulli", "OOFA"),
            ("Bernoulli", "DEL")]
    hr = [pick(rs, condition="Ccal", policy=a, metric=b) for a, b in head]
    sel = {"condition": "Ccal", "rows": "the nine headline rows of tab:ci-between"}
    n = [int(r["n_pass_clusters"]) for r in hr]
    put("pass_clusters_min", min(n), p, sel, "n_pass_clusters", "min")
    put("pass_clusters_max", max(n), p, sel, "n_pass_clusters", "max")
    nf = [int(r["n_flight_clusters"]) for r in hr]
    put("flight_clusters_min", min(nf), p, sel, "n_flight_clusters", "min")
    put("flight_clusters_max", max(nf), p, sel, "n_flight_clusters", "max")
    wr = []
    for r in hr:
        a, b = ci(r["channel_ci95"]); c, d = ci(r["pass_boot_ci95"])
        wr.append((d - max(0.0, c)) / (b - max(0.0, a)))
    put("pass_vs_channel_width_min", min(wr), p, sel, "pass_boot_ci95 / channel_ci95", "min width ratio")
    put("pass_vs_channel_width_max", max(wr), p, sel, "pass_boot_ci95 / channel_ci95", "max width ratio")

    p = T / "t_twin2_latency_modelled_cal_G.csv"; rs = rows(p)
    var = "M: t_inf measured (gpu_rtx5090_imgsz1280) + measured t_ser + UE N=10"
    for R in ("R=1", "R=2"):
        r = pick(rs, condition="Ccal", variant=var, R=R)
        flt = {"condition": "Ccal", "variant": var, "R": R}
        k = R[-1]
        put(f"lat_R{k}_median", float(r["median_ms_rollout_mean"]), p, flt, "median_ms_rollout_mean")
        lo, hi = ci(r["median_ms_ci95"])
        put(f"lat_R{k}_median_lo", lo, p, flt, "median_ms_ci95"); put(f"lat_R{k}_median_hi", hi, p, flt, "median_ms_ci95")
        put(f"lat_R{k}_p95", float(r["p95_ms_rollout_mean"]), p, flt, "p95_ms_rollout_mean")
        lo, hi = ci(r["p95_ms_ci95"])
        put(f"lat_R{k}_p95_lo", lo, p, flt, "p95_ms_ci95"); put(f"lat_R{k}_p95_hi", hi, p, flt, "p95_ms_ci95")
        put(f"lat_R{k}_recovered", float(r["share_recovered_copies_pct"]), p, flt, "share_recovered_copies_pct")

    # 5 Hz tick = every twelfth video frame (s73 clock); mean over the four flights of 12 / fps
    p = T / "t_geo_sync.csv"; rs = rows(p)
    dt = sum(12.0 / float(r["fps"]) for r in rs) / len(rs)
    put("tick_dt_s", dt, p, None, "fps", "mean over flights of 12/fps")
    k_int = jload(T / "t_twinB_meta_main.json")["cfg"]["k_int"]
    put("second_copy_delay_s", k_int * dt, p, {"k_int": k_int}, "fps", "k_int * tick")
    tb = jload(T / "t_channel_calibration.json")["airborne"]["pooled"]["smm"]["T_B_s"]
    put("cycles_to_span_TB", float(-(-tb // dt)), T / "t_channel_calibration.json", None, "airborne/pooled/smm/T_B_s",
        "ceil(T_B / tick)")

    p = T / "t_twinB_per_flight.csv"; rs = rows(p)
    for f, k in (("M_20_1RR", "rr"), ("M_20_1R", "r"), ("M_1_LiDAR+RGB", "m1")):
        put(f"live_post_flight_{k}", lead(pick(rs, condition="Ccal", flight_id=f, policy="EpiR1")["live_F_post"]), p,
            {"condition": "Ccal", "flight_id": f, "policy": "EpiR1"}, "live_F_post")

    p = T / "t_twinB_crn_pairs.csv"; rs = rows(p)
    for a, key in (("EpiPD", "epipd"), ("EpiR2", "r2")):
        r = pick(rs, condition="Ccal", policy_a=a, policy_b="EpiR1", metric="UNW_all")
        lo, hi = ci(r["paired_ci95"])
        flt = {"condition": "Ccal", "policy_a": a, "policy_b": "EpiR1", "metric": "UNW_all"}
        put(f"crn_{key}_unw", float(r["mean_diff"]), p, flt, "mean_diff")
        put(f"crn_{key}_unw_lo", lo, p, flt, "paired_ci95")
        put(f"crn_{key}_unw_hi", hi, p, flt, "paired_ci95")

    p = T / "t_twinB_epipd_alpha.csv"; rs = rows(p)
    a = pick(rs, condition="Ccal", policy="EpiR1"); b = pick(rs, condition="Ccal", policy="EpiPD_a0.001")
    put("alpha001_nuis_traded", lead(a["NUIS_F"]) - lead(b["NUIS_F"]), p, {"condition": "Ccal", "policy": "EpiR1 - EpiPD_a0.001"},
        "NUIS_F", "difference of means")
    put("alpha001_unw_added", lead(b["UNW_all"]) - lead(a["UNW_all"]), p, {"condition": "Ccal", "policy": "EpiPD_a0.001 - EpiR1"},
        "UNW_all", "difference of means")

    p = T / "t_twinB_display_classes.csv"; rs = rows(p)
    for cond in ("Ccal", "C0"):
        for pol in ("EpiR1", "Bernoulli", "Persistence", "AoI5"):
            for cl in ("assigned", "duplicate", "phantom"):
                r = pick(rs, condition=cond, policy=pol, **{"class": cl})
                flt = {"condition": cond, "policy": pol, "class": cl}
                put(f"cls_{cond}_{pol}_{cl}_share", float(r["share_of_displayed_215"]), p, flt, "share_of_displayed_215")
                if cond == "Ccal" and pol == "EpiR1":
                    if r["share_of_displayed_215_ci95"]:
                        lo, hi = ci(r["share_of_displayed_215_ci95"])
                        put(f"cls_{cond}_{pol}_{cl}_share_lo", lo, p, flt, "share_of_displayed_215_ci95")
                        put(f"cls_{cond}_{pol}_{cl}_share_hi", hi, p, flt, "share_of_displayed_215_ci95")
                    for f in ("proxy_s", "proxy_s_215", "share_LIVE", "share_WARN"):
                        put(f"cls_{cond}_{pol}_{cl}_{f}", float(r[f]), p, flt, f)
                    put(f"cls_{cond}_{pol}_{cl}_share_RETPEND", float(r["share_RET"]) + float(r["share_PEND"] or 0), p,
                        flt, "share_RET + share_PEND")

    p = T / "t_twinB_retire.csv"; rs = rows(p)
    for pol in ("HoldLast", "EpiR1", "Bernoulli", "AoI30"):
        r = pick(rs, condition="Ccal", policy=pol)
        flt = {"condition": "Ccal", "policy": pol}
        for f in ("fp_in", "fp_tot"):
            put(f"ret_{pol}_{f}", float(r[f + "_mean"]), p, flt, f + "_mean")
            if "[" in r[f]:
                lo, hi = ci(r[f])
                put(f"ret_{pol}_{f}_lo", lo, p, flt, f)
                put(f"ret_{pol}_{f}_hi", hi, p, flt, f)
        for f in ("detected_pct", "detected_obs_pct", "static_OOFA_mean", "static_DEL_mean", "ttw_median_observable"):
            if r[f] not in ("", "nan"):
                put(f"ret_{pol}_{f}", float(r[f]), p, flt, f)
    r = pick(rs, condition="Ccal", policy="EpiR1")
    put("ret_n_events", float(r["n_events"]), p, {"condition": "Ccal", "policy": "EpiR1"}, "n_events")
    put("ret_n_observable", float(r["n_observable"]), p, {"condition": "Ccal", "policy": "EpiR1"}, "n_observable")
    put("ret_observable_pct", 100 * float(r["n_observable"]) / float(r["n_events"]), p,
        {"condition": "Ccal", "policy": "EpiR1"}, "n_observable/n_events", "x100")
    p = T / "t_twinB_retire_rule.json"; d = jload(p)
    elig = [u for u in d["units"] if u["eligible"]]
    put("ret_units", len(elig), p, None, "units[eligible]", "count of eligible discovered passes")
    put("ret_k_per_rep", -(-len(elig) // 2), p, None, "units[eligible]", "k = ceil(n_eligible / 2), as in the rule")
    p = T / "t_cell_twin_retire.csv"; rs = rows(p)
    for pol in ("HoldLast", "EpiR1", "Bernoulli"):
        put(f"ret_cell_{pol}_fp_tot", lead(pick(rs, condition="Ccell", policy=pol)["fp_tot"]), p,
            {"condition": "Ccell", "policy": pol}, "fp_tot")

    p = T / "t_twinB_sync.csv"; rs = rows(p)
    def sd(variant, mode, pol, met):
        return float(pick(rs, variant=variant, mode=mode, condition="Ccal", policy=pol, metric=met)["diff"])
    shifts = [(v, m) for v in ("all_m0.5", "all_p0.5") for m in ("consistent", "misspecified")]
    put("sync05_rule_maxabs", max(abs(sd(v, m, "EpiR1", met)) for v, m in shifts for met in ("UNW_all", "NUIS_F")), p,
        {"variant": "all_m0.5|all_p0.5", "condition": "Ccal", "policy": "EpiR1", "metric": "UNW_all|NUIS_F"}, "diff",
        "max |diff|")
    lv = [sd(v, m, "EpiR1", "live_F_post") for v, m in shifts]
    put("sync05_live_min", min(lv), p, {"variant": "all_m0.5|all_p0.5", "metric": "live_F_post"}, "diff", "min")
    put("sync05_live_max", max(lv), p, {"variant": "all_m0.5|all_p0.5", "metric": "live_F_post"}, "diff", "max")
    put("syncB_m1_live", sd("M1_m1.0", "consistent", "EpiR1", "live_F_post"), p,
        {"variant": "M1_m1.0", "mode": "consistent", "metric": "live_F_post"}, "diff")
    put("syncB_m1_nuis", sd("M1_m1.0", "consistent", "EpiR1", "NUIS_F"), p,
        {"variant": "M1_m1.0", "mode": "consistent", "policy": "EpiR1", "metric": "NUIS_F"}, "diff")
    put("syncB_m1_hold_unw", sd("M1_m1.0", "consistent", "HoldLast", "UNW_all"), p,
        {"variant": "M1_m1.0", "mode": "consistent", "policy": "HoldLast", "metric": "UNW_all"}, "diff")
    put("syncB_m1_geo_live", sd("M1_m1.0", "misspecified", "EpiR1", "live_F_post"), p,
        {"variant": "M1_m1.0", "mode": "misspecified", "metric": "live_F_post"}, "diff")
    put("syncB_m1_geo_nuis", sd("M1_m1.0", "misspecified", "EpiR1", "NUIS_F"), p,
        {"variant": "M1_m1.0", "mode": "misspecified", "policy": "EpiR1", "metric": "NUIS_F"}, "diff")
    dl = [float(r["diff"]) for r in rs if r["condition"] == "Ccal" and r["policy"] in ("Bernoulli", "Persistence")
          and r["metric"] == "DEL" and r["variant"] != "baseline"]
    put("sync_filters_del_min", min(dl), p, {"condition": "Ccal", "policy": "Bernoulli|Persistence", "metric": "DEL"},
        "diff", "min over all shifts and modes")
    put("sync_filters_del_max", max(dl), p, {"condition": "Ccal", "policy": "Bernoulli|Persistence", "metric": "DEL"},
        "diff", "max over all shifts and modes")
    p = T / "t_twinB_sync_tracks.csv"; rs = rows(p)
    put_row("syncB_m1_pd", p, rs, "P_D_global", variant="M1_m1.0", mode="consistent")

    p = T / "t_twinB_filter_sweep.csv"; rs = rows(p)
    def fs(ident, marg, gam, pol, f):
        return float(pick(rs, identity=ident, margin_deg=marg, gamma_warn=gam, policy=pol)[f])
    put("fs_oofa_d0_g05", fs("blind_tracks", "0.0", "0.5", "Bernoulli", "OOFA_mean"), p,
        {"identity": "blind_tracks", "margin_deg": "0.0", "gamma_warn": "0.5", "policy": "Bernoulli"}, "OOFA_mean")
    put("fs_oofa_d8_g095", fs("blind_tracks", "8.0", "0.95", "Bernoulli", "OOFA_mean"), p,
        {"identity": "blind_tracks", "margin_deg": "8.0", "gamma_warn": "0.95", "policy": "Bernoulli"}, "OOFA_mean")
    put("fs_reproj_oofa_d0", fs("dense_G_reprojection", "0.0", "0.5", "Bernoulli", "OOFA_mean"), p,
        {"identity": "dense_G_reprojection", "margin_deg": "0.0", "gamma_warn": "0.5", "policy": "Bernoulli"}, "OOFA_mean")
    for f, k in (("retire_fp_tot_mean", "fp"), ("retire_detected_mean", "det"), ("OOFA_mean", "oofa")):
        put(f"fs_d4_g095_{k}", fs("blind_tracks", "4.0", "0.95", "Bernoulli", f), p,
            {"identity": "blind_tracks", "margin_deg": "4.0", "gamma_warn": "0.95", "policy": "Bernoulli"}, f)
    for marg in ("0.0", "8.0"):
        for f in ("UNW_all_mean", "NUIS_F_mean", "OOFA_mean"):
            put(f"fs_rule_d{marg[0]}_{f}", fs("blind_tracks", marg, "", "EpiR1", f), p,
                {"identity": "blind_tracks", "margin_deg": marg, "policy": "EpiR1"}, f)
    pers = [abs(float(a["OOFA_mean"]) - float(b["OOFA_mean"])) for a in rs for b in rs
            if a["identity"] == b["identity"] == "blind_tracks" and a["policy"] == "Bernoulli" and b["policy"] == "Persistence"
            and a["margin_deg"] == b["margin_deg"] and a["gamma_warn"] == b["gamma_warn"]]
    if pers:
        put("fs_pers_vs_bern_oofa_maxdiff", max(pers), p, {"identity": "blind_tracks"}, "OOFA_mean",
            "max |Persistence - Bernoulli|")


def channel_and_vv():
    p = T / "t_cell_c2_ad_mc.csv"; rs = rows(p)
    for st in ("lost_time", "span", "good_run", "loss_frac_interval"):
        put_row(f"c2_ad_mc_{st}", p, rs, "ad_p_mc", statistic=st)
    p = T / "t_channel_loss_by_distance.csv"; rs = rows(p)
    for b, k in (("[0, 150)", "0_150"), ("[450, 600)", "450_600"), ("[600, 800)", "600_800")):
        put(f"loss_share_{k}", 100 * float(pick(rs, flight="pooled", dist_bin_m=b)["bad_share"]), p,
            {"flight": "pooled", "dist_bin_m": b}, "bad_share", "x100")
    p = T / "t_channel_distance_glm.csv"; rs = rows(p)
    for f in ("odds_ratio", "or_ci95_lo", "or_ci95_hi"):
        put_row(f"glm_{f}", p, rs, f, model="distance")
    p = T / "t_channel_validation.csv"; rs = rows(p)
    r = pick(rs, config="pooled_params")
    for f in ("span_p_mc", "loss_frac_interval_p_mc", "lost_time_p_mc", "good_run_p_mc", "good_run_p_asym",
              "good_run_ad_p_capped", "acf5_obs", "acf5_sim_q025", "acf5_sim_q975", "dispersion_obs",
              "dispersion_sim_median", "n_episodes_obs", "n_episodes_sim_q025", "n_episodes_sim_q975", "R"):
        put(f"c2val_{f}", float(r[f]), p, {"config": "pooled_params"}, f)
    put("c2val_share_far_obs", 100 * float(r["share_far_obs"]), p, {"config": "pooled_params"}, "share_far_obs", "x100")
    put("c2val_share_far_sim", 100 * float(r["share_far_sim_median"]), p, {"config": "pooled_params"},
        "share_far_sim_median", "x100")
    put("c2val_pmc_bound", 1.0 / float(r["R"]), p, {"config": "pooled_params"}, "R",
        "smallest attainable Monte Carlo p = 1/R (observed p_mc = 0)")
    p = T / "t_channel_calibration.json"; d = jload(p)
    put("c2_T_obs_s", d["airborne"]["pooled"]["observed"]["T_obs_s"] if "T_obs_s" in d["airborne"]["pooled"]["observed"]
        else sum(v["observed"]["T_obs_s"] for k, v in d["airborne"].items() if k != "pooled"), p, None,
        "airborne/*/observed/T_obs_s", "sum over flights")
    put("c2_n_outages", sum(v["observed"]["n_episodes"] for k, v in d["airborne"].items() if k != "pooled"), p, None,
        "airborne/*/observed/n_episodes", "sum over flights")
    # Cellular (DUCC)
    p = T / "t_cell_flights.csv"; rs = rows(p)
    put("ducc_n_flights", len({r["flight"] for r in rs}), p, None, "flight", "distinct flights")
    put("ducc_n_links_airborne", sum(float(r["airborne_obs_s"]) > 0 for r in rs), p, None, "airborne_obs_s > 0",
        "flight-links with airborne observable time")
    p = T / "t_cell_characterization.json"; d = jload(p)
    a = d["pooled"]["all"]
    put("ducc_hours", a["T_obs_s"] / 3600, p, None, "pooled/all/T_obs_s", "/3600")
    put("ducc_mdatagrams", a["sent"] / 1e6, p, None, "pooled/all/sent", "/1e6")
    for s in ("A", "B", "C"):
        put(f"ducc_p_{s}", 100 * d["pooled"][s]["p"], p, None, f"pooled/{s}/p", "x100")
    put("ducc_p_all", 100 * a["p"], p, None, "pooled/all/p", "x100")
    p = T / "t_cell_validation.json"; d = jload(p)
    put("cellval_pmc_bound", 1.0 / d["R"], p, None, "R", "smallest attainable Monte Carlo p = 1/R (observed p_mc = 0)")
    p = T / "t_cell_loss_periods.csv"; rs = rows(p)
    dur = [float(r["dur_s"]) for r in rs]; lost = [float(r["lost"]) for r in rs]
    long_ = [i for i, x in enumerate(dur) if x >= 2.0 - 1e-9]
    put("ducc_long_period_share", 100 * len(long_) / len(rs), p, None, "dur_s >= 2", "x100 share of loss periods")
    put("ducc_long_period_loss_share", 100 * sum(lost[i] for i in long_) / sum(lost), p, None, "lost",
        "x100 share of lost datagrams in periods >= 2 s")

    # Verification
    p = T / "t_ground_service_vs_plugin.csv"; rs = rows(p)
    for f, k in (("M_20_1RR", "rr"), ("M_20_1R", "r"), ("M_1_LiDAR+RGB", "m1")):
        s = pick(rs, scenario="authors_wire_lossless", flight_id=f)["fov_at_arrival_agrees_with_expected_visible"]
        a_, b_ = s.split("/")
        flt = {"scenario": "authors_wire_lossless", "flight_id": f}
        put(f"onboardflag_{k}_agree", float(a_), p, flt, "fov_at_arrival_agrees_with_expected_visible", "numerator")
        put(f"onboardflag_{k}_n", float(b_), p, flt, "fov_at_arrival_agrees_with_expected_visible", "denominator")
    p = T / "t_ue3_state_agreement.csv"; rs = rows(p)
    for sc, k in (("authors_wire_lossless", "ll"), ("authors_wire_GE_p15_TB1.03s_seed4242", "ge")):
        sub = [r for r in rs if r["scenario"] == sc]
        n = sum(int(r["n_matched"]) for r in sub)
        ag = sum(round(float(r["state_agree_pct"]) * int(r["n_matched"]) / 100) for r in sub)
        put(f"ue_{k}_matched", n, p, {"scenario": sc}, "n_matched", "sum over flights")
        put(f"ue_{k}_agree", ag, p, {"scenario": sc}, "state_agree_pct*n_matched/100", "sum over flights")
        put(f"ue_{k}_agree_pct", 100 * ag / n, p, {"scenario": sc}, "state_agree_pct", "pooled")
    dense = [float(r["state_agree_pct"]) for r in rs if r["scenario"].startswith("dense_detector")]
    put("ue_dense_agree_min", min(dense), p, {"scenario": "dense_detector_*"}, "state_agree_pct", "min over flights")
    put("ue_dense_agree_max", max(dense), p, {"scenario": "dense_detector_*"}, "state_agree_pct", "max over flights")
    put("ue_impl_state_agree_min", min(float(r["impl_state_agree_pct"]) for r in rs), p, None, "impl_state_agree_pct",
        "min over all replays")
    short = [float(r["belief_piecewise_max_abs_err_same_obs"]) for r in rs
             if r["scenario"].startswith("authors") and r["flight_id"] in ("M_20_1RR", "M_20_1R")]
    put("ue_belief_err_short_max", max(short), p, {"scenario": "authors_*", "flight_id": "M_20_1RR|M_20_1R"},
        "belief_piecewise_max_abs_err_same_obs", "max")
    lng = [float(r["belief_piecewise_max_abs_err_same_obs"]) for r in rs
           if r["scenario"].startswith("authors") and r["flight_id"] == "M_1_LiDAR+RGB"]
    put("ue_belief_err_long_max", max(lng), p, {"scenario": "authors_*", "flight_id": "M_1_LiDAR+RGB"},
        "belief_piecewise_max_abs_err_same_obs", "max")
    leg = [float(r["legacy_plugin_rule_vs_ue_agree_pct"]) for r in rs]
    put("ue_legacy_agree_min", min(leg), p, None, "legacy_plugin_rule_vs_ue_agree_pct", "min over replays")
    put("ue_legacy_agree_max", max(leg), p, None, "legacy_plugin_rule_vs_ue_agree_pct", "max over replays")
    jmp = [float(r["ue_eq5_shipped_max_jump_at_switch"]) for r in rs if r["scenario"].startswith("authors")]
    put("ue_closed_form_jump_max", max(jmp), p, {"scenario": "authors_*"}, "ue_eq5_shipped_max_jump_at_switch", "max")
    p = T / "t_ue3_frustum_cpp_vs_python.csv"; rs = rows(p)
    r = pick(rs, subset="all")
    put("cpp_cases", float(r["n_cases"]), p, {"subset": "all"}, "n_cases")
    put("cpp_max_err_e13", float(r["max_abs_err_cam_xyz_m"]) * 1e13, p, {"subset": "all"}, "max_abs_err_cam_xyz_m", "x1e13")
    p = T / "t_ue3_frustum_cpp_timing.txt"; FILES[rel(p)] = sha(p)
    txt = p.read_text(encoding="utf-8")
    ns = float(re.search(r"ns_per_call_median=([\d.]+)", txt).group(1))
    put("cpp_ns_per_call", ns, p, None, "ns_per_call_median")
    put("cpp_rounds", float(re.search(r"rounds=(\d+)", txt).group(1)), p, None, "rounds")
    put("cpp_us_per_tick_100", ns * 100 / 1000, p, None, "ns_per_call_median", "x100 entities /1000")
    p = T / "t_ue58_frame_time_measured.csv"; rs = rows(p)
    for n in ("0", "1", "10", "100"):
        put_row(f"ue_fps_N{n}", p, rs, "fps_mean", n_proxies=n)
    put_row("ue_frame_median_N100", p, rs, "csv_FrameTime_median_ms", n_proxies="100")
    put_row("ue_update_ms_N100", p, rs, "python_setter_update_ms_mean", n_proxies="100")
    put_row("ue_update_us_per_proxy_N100", p, rs, "update_us_per_proxy", n_proxies="100")
    put_row("ue_frames", p, rs, "frames_python", n_proxies="100")
    fps = float(pick(rs, n_proxies="100")["fps_mean"])
    put("frame_wait_mean_ms", 1000 / fps / 2, p, {"n_proxies": "100"}, "fps_mean", "half a frame at the measured rate")
    put("frame_wait_max_ms", 1000 / fps, p, {"n_proxies": "100"}, "fps_mean", "one frame at the measured rate")
    p = T / "t_detector_rerun_reproducibility.json"; d = jload(p)
    for k, m in (("yoloe", "YOLOE"), ("v11", "YOLOv11n")):
        x = d[m]
        put(f"det_rerun_{k}_presence_pct", 100 * (x["both"] + x["neither"]) / x["frames"], p, None,
            f"{m}/both+neither over frames", "x100")
        put(f"det_rerun_{k}_iou", x["median_iou"], p, None, f"{m}/median_iou")
    put("det_rerun_frames", d["YOLOE"]["frames"], p, None, "YOLOE/frames")
    p = LD / "F" / "timeline_blind_selected.json"; d = jload(p)
    put("timeline_t_warn", d["t_a_s"], p, None, "t_a_s")
    put("timeline_t_switch", d["t_b_s"], p, None, "t_b_s")
    p = LD / "F" / "timeline_blind_selected.csv"; rs = rows(p)
    i = min(range(len(rs)), key=lambda i: abs(float(rs[i]["t_s"]) - d["t_b_s"]))
    put("timeline_b_before", float(rs[i - 1]["belief_closed_form"]), p, {"t_s": rs[i - 1]["t_s"]}, "belief_closed_form")
    put("timeline_b_after", float(rs[i]["belief_closed_form"]), p, {"t_s": rs[i]["t_s"]}, "belief_closed_form")


def geo():
    p = T / "t_geo_mount_sensitivity.csv"; rs = rows(p)
    r = pick(rs, frameset="dense5hz", config="C2_heldout")
    put("geo_median", float(r["median"]), p, {"frameset": "dense5hz", "config": "C2_heldout"}, "median")
    lo, hi = ci(r["median_ci95_pass"])
    put("geo_median_lo", lo, p, {"frameset": "dense5hz", "config": "C2_heldout"}, "median_ci95_pass")
    put("geo_median_hi", hi, p, {"frameset": "dense5hz", "config": "C2_heldout"}, "median_ci95_pass")
    put("geo_p95", float(r["p95"]), p, {"frameset": "dense5hz", "config": "C2_heldout"}, "p95")
    put_row("geo_pitch_p2_median", p, rs, "median", frameset="dense5hz", config="S_pitch+2")
    put_row("geo_pitch_m2_median", p, rs, "median", frameset="dense5hz", config="S_pitch-2")
    p = T / "t_geo_disputed_identity_sensitivity.csv"; rs = rows(p)
    for sub, k in (("all associated", "all"), ("excluding disputed P1/P2 and P10/P9", "excl")):
        for c in ("A", "B"):
            put_row(f"geo_{k}_{c}_median", p, rs, "median", frameset="dense5hz", subset=sub, corridor=c)
    put_row("geo_excl_A_p95", p, rs, "p95", frameset="dense5hz", subset="excluding disputed P1/P2 and P10/P9", corridor="A")
    put_row("geo_disputed_n", p, rs, "n_disputed_removed", frameset="dense5hz",
            subset="excluding disputed P1/P2 and P10/P9", corridor="A")
    p = T / "t_geo_f03_contrasts.csv"; rs = rows(p)
    flt = {"contrast": "A3 vs A4 (A4 base contact, both detectors)", "frameset": "dense5hz", "config": "C2_heldout",
           "corridor": "A"}
    r = pick(rs, **flt)
    put("geo_poles_centre_median", float(r["median_A3"]), p, flt, "median_A3")
    put("geo_poles_base_median", float(r["median_A4"]), p, flt, "median_A4")
    m = re.search(r"n=(\d+), W=[\d.]+, p=([\d.]+); A4 worse in (\d+)/(\d+)", r["block5s_wilcoxon"])
    put("geo_poles_blocks_worse", float(m.group(3)), p, flt, "block5s_wilcoxon", "A4 worse in k/n: k")
    put("geo_poles_blocks_n", float(m.group(4)), p, flt, "block5s_wilcoxon", "A4 worse in k/n: n")
    put("geo_poles_blocks_p", float(m.group(2)), p, flt, "block5s_wilcoxon", "p")
    m = re.search(r"A4-A3=([\d.]+) m \(SE ([\d.]+)\)", r["mixed_(1+cond|block)"])
    put("geo_poles_mixed", float(m.group(1)), p, flt, "mixed_(1+cond|block)", "estimate")
    put("geo_poles_mixed_se", float(m.group(2)), p, flt, "mixed_(1+cond|block)", "SE")
    flt = {"contrast": "LOFO vs YOLOE (same base-contact rule, same identity)", "frameset": "dense5hz",
           "config": "C2_heldout", "corridor": "ALL"}
    r = pick(rs, **flt)
    m = re.search(r"LOFO-YOLOE=(-?[\d.]+) m \(SE [\d.]+\), p=[\d.e-]+, 90%CI \[(-?[\d.]+), (-?[\d.]+)\]",
                  r["mixed_(1+cond|block)"])
    put("geo_lofo_diff", float(m.group(1)), p, flt, "mixed_(1+cond|block)", "estimate")
    put("geo_lofo_ci_lo", float(m.group(2)), p, flt, "mixed_(1+cond|block)", "90% CI")
    put("geo_lofo_ci_hi", float(m.group(3)), p, flt, "mixed_(1+cond|block)", "90% CI")
    p = T / "t_geo_r95_oos.csv"; rs = rows(p)
    flt = {"set": "dense5hz/tau3", "heldout_flight": "POOLED (LOFO)"}
    r = pick(rs, **flt)
    put("r95_e0_cov", 100 * float(r["cov_E0"]), p, flt, "cov_E0", "x100")
    put("r95_e0_k", float(r["k_E0"]), p, flt, "k_E0")
    put("r95_e1_cov", 100 * float(r["cov_E1"]), p, flt, "cov_E1", "x100")
    put("r95_e1_k", float(r["k_E1"]), p, flt, "k_E1")
    put("r95_n", float(r["n_test"]), p, flt, "n_test")
    for f, k in (("passboot95_E0", "e0"), ("passboot95_E1", "e1")):
        lo, hi = ci(r[f])
        put(f"r95_{k}_lo", 100 * lo, p, flt, f, "x100")
        put(f"r95_{k}_hi", 100 * hi, p, flt, f, "x100")
    p = T / "t_geo_old_vs_new.csv"; rs = rows(p)
    r = next(r for r in rs if r[next(iter(r))].startswith("R95 coverage"))
    m = re.search(r"\((\d+)/(\d+)\) in-sample", " ".join(r.values()))
    put("r95_insample_pct", 100 * int(m.group(1)) / int(m.group(2)), p, {"row": "R95 coverage"}, "earlier paper",
        "k/n x100 of the in-sample coverage of the earlier version")
    p = LD / "G" / "r95_envelopes.json"; d = jload(p)
    put("r95_scale_q", d["dense5hz/tau3"]["E1_q"], p, None, "dense5hz/tau3 -> E1_q")
    put("r95_at_215", d["dense5hz/tau3"]["E1_R95_at_215"], p, None, "dense5hz/tau3 -> E1_R95_at_215")
    p = T / "t_geo_discovery.csv"; rs = rows(p)
    put_row("p8_in_frustum_s", p, rs, "s_in_true_frustum", setting="C2_heldout", flight_id="M_20_1RR", support="P8")
    hit = {r["support"] for r in rs if r["setting"] == "C2_heldout" and float(r["ticks_hit_reproj3"] or 0) > 0}
    put("n_supports_reproj_assoc", len(hit), p, {"setting": "C2_heldout"}, "ticks_hit_reproj3 > 0", "distinct supports")


# ================================================================================================
# Round 4 (agent W3): matched video/twin task (agent V4, t_v4_*) and policy uncertainty (agent T5, t_t5_*)
# ================================================================================================
def _f(x):
    return float(x)


def v4_values():
    p = T / "t_v4_task_main.csv"; rs = rows(p)
    for r in rs:
        if r["clipset"] != "neutral" or r["metric"] not in ("recall", "precision", "F1", "fa_inst"):
            continue
        k = f"v4_{r['cond']}_{r['stream']}_{r['ident']}{r['mem']}_{r['metric']}"
        flt = {f: r[f] for f in ("clipset", "cond", "stream", "ident", "mem", "metric")}
        put(k, _f(r["mean"]), p, flt, "mean")
        for f in ("chan_lo", "chan_hi", "clip_lo", "clip_hi"):
            if r[f] not in ("", "nan"):
                put(f"{k}_{f}", _f(r[f]), p, flt, f)
    p = T / "t_v4_diff_main.csv"; rs = rows(p)
    for r in rs:
        if r["clipset"] != "neutral" or r["metric"] not in ("recall", "F1", "precision"):
            continue
        k = f"v4d_{r['cond']}_{r['video']}_{r['ident']}{r['mem']}_{r['metric']}"
        flt = {f: r[f] for f in ("clipset", "cond", "video", "ident", "mem", "metric")}
        put(k, _f(r["mean"]), p, flt, "mean")
        for f in ("chan_lo", "chan_hi", "clip_lo", "clip_hi", "clip_pos", "clip_neg"):
            if r[f] not in ("", "nan"):
                put(f"{k}_{f}", _f(r[f]), p, flt, f)
    ccal_h265 = [_f(r["mean"]) for r in rs if r["clipset"] == "neutral" and r["cond"] == "Ccal" and
                 r["video"] == "h265_500" and r["metric"] == "recall"]
    put("v4d_Ccal_h265_modes_min", min(ccal_h265), p, {"cond": "Ccal", "video": "h265_500", "metric": "recall"}, "mean",
        "min over the identity/memory modes")
    put("v4d_Ccal_h265_modes_max", max(ccal_h265), p, {"cond": "Ccal", "video": "h265_500", "metric": "recall"}, "mean",
        "max over the identity/memory modes")
    b = [r for r in rs if r["clipset"] == "neutral" and r["cond"] == "Ccal" and r["ident"] == "B" and r["mem"] == "W1"
         and r["metric"] == "recall"]
    put("v4d_chan_halfwidth_max", max((_f(r["chan_hi"]) - _f(r["chan_lo"])) / 2 for r in b), p,
        {"cond": "Ccal", "ident": "B", "mem": "W1", "metric": "recall"}, "chan_lo, chan_hi", "max half-width")
    hw = [(_f(r["clip_hi"]) - _f(r["clip_lo"])) / 2 for r in b]
    put("v4d_clip_halfwidth_min", min(hw), p, {"cond": "Ccal", "ident": "B", "mem": "W1", "metric": "recall"},
        "clip_lo, clip_hi", "min half-width")
    put("v4d_clip_halfwidth_max", max(hw), p, {"cond": "Ccal", "ident": "B", "mem": "W1", "metric": "recall"},
        "clip_lo, clip_hi", "max half-width")

    p = T / "t_v4_decomp.csv"; rs = rows(p)
    tag = {"twin link": "twinlink", "instants (twin ticks vs video frames, 4K)": "instants",
           "source resolution (4K vs 720p downscale)": "resolution", "reference compression (crf 12)": "refcomp",
           "video link": "vidlink", "TOTAL twin - video": "total"}
    comp = {"h264_500": [], "h265_500": []}
    for r in rs:
        if r["cond"] != "Ccal" or r["metric"] != "recall":
            continue
        st = "streamcomp" if r["step"].startswith("stream compression") else tag[r["step"]]
        k = f"v4c_{r['video']}_{r['ident']}{r['mem']}_{st}"
        flt = {f: r[f] for f in ("ident", "mem", "video", "cond", "metric", "step")}
        put(k, _f(r["mean"]), p, flt, "mean")
        if st == "streamcomp":
            comp[r["video"]].append(_f(r["mean"]))
    for v, xs in comp.items():
        put(f"v4c_{v}_streamcomp_min", min(xs), p, {"cond": "Ccal", "step": "stream compression"}, "mean", "min over modes")
        put(f"v4c_{v}_streamcomp_max", max(xs), p, {"cond": "Ccal", "step": "stream compression"}, "mean", "max over modes")

    p = T / "t_v4_stale.csv"; rs = rows(p)
    for r in rs:
        if r["clipset"] != "neutral" or r["arm"] != "video-row" or r["ident"] != "B":
            continue
        k = f"v4s_{r['cond']}_{r['video']}_{r['metric']}"
        flt = {f: r[f] for f in ("clipset", "video", "cond", "ident", "arm", "metric")}
        put(k, _f(r["mean"]), p, flt, "mean")
        for f in ("clip_lo", "clip_hi"):
            if r[f] not in ("", "nan"):
                put(f"{k}_{f}", _f(r[f]), p, flt, f)
    r = pick(rs, clipset="neutral", video="h264_500", cond="Ccal", ident="B", arm="twin", metric="none_live_all")
    put("v4s_Ccal_twin_none_live_all", _f(r["mean"]), p, {"arm": "twin", "metric": "none_live_all"}, "mean")

    p = T / "t_v4_rates.csv"; rs = rows(p)
    for r in rs:
        if r["cond"] != "Ccal" or r["metric"] not in ("recall", "d_recall_twin_minus"):
            continue
        k = f"v4r_{r['stream']}_{r['ident']}{r['mem']}_{r['metric']}"
        flt = {f: r[f] for f in ("stream", "cond", "ident", "mem", "metric")}
        put(k, _f(r["mean"]), p, flt, "mean")
        for f in ("clip_lo", "clip_hi"):
            if r[f] not in ("", "nan"):
                put(f"{k}_{f}", _f(r[f]), p, flt, f)
    p = T / "t_v4_rate10hz.csv"; rs = rows(p)
    for s in ("h264_500", "h265_500"):
        put_row(f"v4_10hz_{s}", p, rs, "mean", stream=s, cond="Ccal", ident="B", mem="W1", rate="10Hz", metric="recall")

    p = T / "t_v4_bridge.csv"; rs = rows(p)
    def br(cs, v, arm, step, field="recall"):
        r = pick(rs, clipset=cs, cond="Ccal", video=v, arm=arm, step=step)
        return _f(r[field]), {"clipset": cs, "cond": "Ccal", "video": v, "arm": arm, "step": step}
    pubv = "published video (V3 detector, R3, current, 10 Hz, delta 4)"
    pubt = "published twin (T4 tracks, whole flight, delta 4)"
    for cs in ("secondary", "neutral"):
        for v in ("h264_500", "h265_500"):
            x, flt = br(cs, v, "video", pubv); put(f"br_{cs}_{v}_asym", x, p, flt, "recall")
            y, flt2 = br(cs, v, "twin", pubt); put(f"br_{cs}_twin_asym_{v}", y, p, flt2, "recall")
            put(f"br_{cs}_ratio_{v}", y / x, p, {"clipset": cs, "video": v}, "recall", "asymmetric twin / asymmetric video")
            x, flt = br(cs, v, "video", "1 s memory (matched video, B/W1)"); put(f"br_{cs}_{v}_matched", x, p, flt, "recall")
            x, flt = br(cs, v, "twin", "window-only tracks (matched twin, B/W1)"); put(f"br_{cs}_twin_matched_{v}", x, p, flt, "recall")
    for st, k in (("blind tracks (B)", "ident"), ("matched detector (LOFO+YOLOE, imgsz 1280)", "det"),
                  ("1 s memory (matched video, B/W1)", "mem"), ("frustum delta 0", "delta")):
        x, flt = br("secondary", "h265_500", "video", st, "step_delta"); put(f"br_sec_h265_step_{k}", x, p, flt, "step_delta")
    x, flt = br("secondary", "h265_500", "twin", "frustum delta 0", "step_delta"); put("br_sec_twin_step_delta", x, p, flt, "step_delta")
    a, _ = br("secondary", "h265_500", "twin", pubt); b_, _ = br("secondary", "h265_500", "video", pubv)
    put("br_sec_gap_h265", a - b_, p, {"clipset": "secondary", "video": "h265_500"}, "recall", "asymmetric twin - video")

    p = T / "t_v4_sens.csv"; rs = rows(p)
    def sens(var, s, i="B", m="W1"):
        return _f(pick(rs, variant=var, scope="all neutral", cond="Ccal", ident=i, mem=m, stream=s,
                       metric="d_recall_twin_minus")["mean"])
    allv = ["main", "delta4", "hB35", "hB45", "dtB+0.5", "dtB-0.5", "dtB-1.0"]
    x = [sens(v, "h265_500") for v in allv]
    put("v4sens_h265_min", min(x), p, {"variant": "all", "stream": "h265_500", "ident": "B", "mem": "W1"}, "mean", "min")
    put("v4sens_h265_max", max(x), p, {"variant": "all", "stream": "h265_500", "ident": "B", "mem": "W1"}, "mean", "max")
    x = [sens(v, "h264_500") for v in ("dtB+0.5", "dtB-0.5", "dtB-1.0")]
    put("v4sens_h264_dt_min", min(x), p, {"variant": "dtB*", "stream": "h264_500"}, "mean", "min")
    put("v4sens_h264_dt_max", max(x), p, {"variant": "dtB*", "stream": "h264_500"}, "mean", "max")
    p = T / "t_v4_diff_secondary.csv"; rs = rows(p)
    for v in ("h264_500", "h265_500"):
        put_row(f"v4sec_Ccal_{v}_BW1", p, rs, "mean", clipset="secondary", cond="Ccal", video=v, ident="B", mem="W1",
                metric="recall")
    p = T / "t_v4_history.csv"; rs = rows(p)
    r = pick(rs, clipset="neutral", cond="Ccal", stream_a="twin_T4 (whole-flight tracks)", stream_b="twin", metric="recall")
    put("v4hist_Ccal_twinT4", _f(r["A"]), p, {"cond": "Ccal", "stream_b": "twin"}, "A")
    put("v4hist_Ccal_gain", _f(r["mean"]), p, {"cond": "Ccal", "stream_b": "twin"}, "mean")
    p = T / "t_v4_per_clip.csv"; rs = rows(p)
    for s in ("twin", "h264_500"):
        put_row(f"v4clip_N12_{s}", p, rs, "recall", clip="N12_m1_260", cond="Ccal", stream=s, ident="B", mem="W1")
    p = T / "t_v4_clips.json"; d = jload(p)
    put("v4_n_eligible", d["n_eligible"], p, None, "n_eligible")
    put("v4_n_clips", len(d["clips"]), p, None, "clips", "count")
    p = T / "t_v4_matched_checks.json"; d = jload(p)
    put("v4chk_rollouts_copy", d["1_rollout_copy_vs_s95b_s113"]["rollouts_compared"], p, None, "1/rollouts_compared")
    put("v4chk_bridge_n", d["2_v3_bridge_vs_s95c"]["rollouts_compared"], p, None, "2/rollouts_compared")
    put("v4chk_bridge_mism", d["2_v3_bridge_vs_s95c"]["mismatches"], p, None, "2/mismatches")
    put("v4chk_bridge_ok", d["2_v3_bridge_vs_s95c"]["rollouts_compared"] - d["2_v3_bridge_vs_s95c"]["mismatches"], p,
        None, "2/rollouts_compared - mismatches")
    put("v4chk_det_ticks", sum(v["ticks_checked"] for v in d["6_detector"].values()), p, None, "6/ticks_checked", "sum")


def t5_values():
    p = T / "t_t5_claims.csv"; rs = rows(p)
    for q, pp, m, k in (("Bernoulli", "EpiR1", "UNW_all", "bern_rule_unw"), ("AoI30", "Bernoulli", "OOFA", "aoi30_bern_oofa")):
        r = pick(rs, condition="Ccal", policy_q=q, policy_p=pp, metric=m)
        put(f"t5c_{k}", _f(r["diff_q_minus_p"]), p, {"policy_q": q, "policy_p": pp, "metric": m}, "diff_q_minus_p")
        lo, hi = ci(r["pass_ci"])
        put(f"t5c_{k}_lo", lo, p, {"policy_q": q, "policy_p": pp, "metric": m}, "pass_ci[0]")
        put(f"t5c_{k}_hi", hi, p, {"policy_q": q, "policy_p": pp, "metric": m}, "pass_ci[1]")
    p = T / "t_t5_breakeven.csv"; rs = rows(p)
    for cond, kind, k in (("Ccal", "named EpiR1 vs HoldLast", "rule_hl"), ("Ccal", "named EpiPD vs EpiR1", "pd_rule"),
                          ("Ccal", "named AoI30 vs EpiR1", "aoi30_rule"), ("Ccell", "named EpiR1 vs HoldLast", "cell_rule_hl")):
        r = pick(rs, variant="paper", condition=cond, kind=kind)
        put(f"t5b_{k}", _f(r["value"]), p, {"condition": cond, "kind": kind}, "value")
        lo, hi = ci(r["pass_ci"])
        put(f"t5b_{k}_lo", lo, p, {"condition": cond, "kind": kind}, "pass_ci[0]")
        put(f"t5b_{k}_hi", hi, p, {"condition": cond, "kind": kind}, "pass_ci[1]")
    r = pick(rs, variant="paper", condition="Ccal", d="1.0", kind="breakeven EpiPD->HoldLast")
    put("t5b_pd_hl", _f(r["value"]), p, {"d": "1.0", "kind": "breakeven EpiPD->HoldLast"}, "value")
    p = T / "t_t5_cheapest_prob.csv"; rs = rows(p)
    v = [_f(r["P_EpiR1"]) for r in rs if r["variant"] == "paper" and r["condition"] == "Ccal" and _f(r["d"]) >= 0.1
         and 0.05 <= _f(r["a"]) <= 0.5]
    put("t5p_rule_cheapest_min_pct", 100 * min(v), p, {"variant": "paper", "condition": "Ccal", "d": ">=0.1",
                                                        "a": "[0.05, 0.5]", "scheme": "pass|hier"}, "P_EpiR1", "min x100")
    p = T / "t_t5_phantom_cheapest_prob.csv"; rs = rows(p)
    r = pick(rs, variant="PH_f=0.5_g=0", condition="Ccal", scheme="pass", d="1.0", a="1.0")
    put("t5p_filter_f05_d1_a1_pct", 100 * _f(r["P_Bernoulli"]), p,
        {"variant": "PH_f=0.5_g=0", "scheme": "pass", "d": "1.0", "a": "1.0"}, "P_Bernoulli", "x100")
    p = T / "t_t5_phantom_cost.csv"; rs = rows(p)
    for kind, k in (("breakeven AoI30->Bernoulli", "aoi30_bern"), ("breakeven Bernoulli->AoI2", "bern_aoi2")):
        r = pick(rs, variant="PH_f=0.5_g=0", condition="Ccal", d="1.0", kind=kind)
        put(f"t5ph_f05_d1_{k}", _f(r["value"]), p, {"variant": "PH_f=0.5_g=0", "d": "1.0", "kind": kind}, "value")
    p = T / "t_t5_phantom_objective.csv"; rs = rows(p)
    for pol in ("HoldLast", "EpiR1", "Bernoulli", "AoI2"):
        r = pick(rs, condition="Ccal", policy=pol)
        put(f"t5ph_{pol}", _f(r["PH_unwarned_s"]), p, {"condition": "Ccal", "policy": pol}, "PH_unwarned_s")
        lo, hi = ci(r["PH_unwarned_s_pass_ci"])
        put(f"t5ph_{pol}_lo", lo, p, {"condition": "Ccal", "policy": pol}, "PH_unwarned_s_pass_ci[0]")
        put(f"t5ph_{pol}_hi", hi, p, {"condition": "Ccal", "policy": pol}, "PH_unwarned_s_pass_ci[1]")
    p = T / "t_t5_retire.csv"; rs = rows(p)
    fields = ("fp_unwarned_s", "fp_unwarned_in_fov_s", "on_screen_warned_s", "on_screen_total_s", "pre_deleted_pct",
              "sensitivity_pct", "false_alarm_placebo_pct", "flag_in_fov_share_retired_pct",
              "flag_in_fov_share_placebo_pct", "flag_time_share_placebo_pct", "detected_after_pct_reviewed_G2")
    for pol in ("HoldLast", "AoI2", "AoI5", "AoI10", "AoI30", "EpiR1", "Bernoulli"):
        r = pick(rs, condition="Ccal", policy=pol)
        for f in fields:
            put(f"t5r_{pol}_{f}", _f(r[f]), p, {"condition": "Ccal", "policy": pol}, f)
    r = pick(rs, condition="Ccal", policy="EpiR1")
    for f in ("n_events", "n_observable_s85", "n_in_fov_at_ret", "n_reviewed_new_visit_G0"):
        put(f"t5r_{f}", _f(r[f]), p, {"condition": "Ccal", "policy": "EpiR1"}, f)
    put("t5r_reviewed_pct", 100 * _f(r["n_reviewed_new_visit_G0"]) / _f(r["n_events"]), p,
        {"condition": "Ccal"}, "n_reviewed_new_visit_G0 / n_events", "x100")
    p = T / "t_t5_retire_pairs.csv"; rs = rows(p)
    r = pick(rs, condition="Ccal", policy_q="Bernoulli", policy_p="EpiR1", measure="ret_unw_s")
    put("t5rp_bern_rule_unw", _f(r["diff_per_event"]), p, {"measure": "ret_unw_s"}, "diff_per_event")
    put("t5rp_bern_rule_unw_lo", _f(r["pass_ci_lo"]), p, {"measure": "ret_unw_s"}, "pass_ci_lo")
    put("t5rp_bern_rule_unw_hi", _f(r["pass_ci_hi"]), p, {"measure": "ret_unw_s"}, "pass_ci_hi")
    p = T / "t_t5_denominators.csv"; rs = rows(p)
    r = pick(rs, condition="Ccal", policy="EpiR1")
    put("t5d_undisc", _f(r["UNDISC"]), p, {"condition": "Ccal"}, "UNDISC")
    put("t5d_undisc_F", _f(r["UNDISC_F"]), p, {"condition": "Ccal"}, "UNDISC_F")
    put("t5d_UF_post", _f(r["U_F_post_mean"]), p, {"condition": "Ccal"}, "U_F_post_mean")
    p = T / "t_t5_tower_height.csv"; rs = rows(p)
    r = pick(rs, support="ALL", estimator="h_extent_m", filter="inside, any base offset") if any(
        x["support"] == "ALL" for x in rs) else None
    if r is None:
        r = next(x for x in rs if x["estimator"] == "h_extent_m" and x["support"] in ("all", "pooled", "ALL")
                 and "any base" in x["filter"])
    flt = {"support": r["support"], "estimator": "h_extent_m", "filter": r["filter"]}
    put("t5h_median", _f(r["median_m"]), p, flt, "median_m")
    put("t5h_q25", _f(r["q25_m"]), p, flt, "q25_m")
    put("t5h_q75", _f(r["q75_m"]), p, flt, "q75_m")
    put("t5h_n", _f(r["n_boxes"]), p, flt, "n_boxes")
    p = T / "t_t5_tower_twin.csv"; rs = rows(p)
    be = []
    for h in ("26.0", "35.0", "45.0"):
        r1 = pick(rs, h_top_B_m=h, condition="Ccal", policy="EpiR1"); hl = pick(rs, h_top_B_m=h, condition="Ccal", policy="HoldLast")
        put(f"t5t_{h}_rule_unw", _f(r1["UNW_all"]), p, {"h_top_B_m": h, "policy": "EpiR1"}, "UNW_all")
        put(f"t5t_{h}_UF", _f(r1["U_F"]), p, {"h_top_B_m": h, "policy": "EpiR1"}, "U_F")
        uf, uo = _f(r1["U_F"]), _f(r1["U_O"])
        a = (_f(hl["UNW_all"]) - _f(r1["UNW_all"])) * uf / (_f(r1["NUIS_F"]) * uf + _f(r1["OOFA"]) * uo)
        put(f"t5t_{h}_breakeven", a, p, {"h_top_B_m": h, "policy": "EpiR1|HoldLast"}, "UNW_all, NUIS_F, OOFA, U_F, U_O",
            "(UNW_HL - UNW_rule) U_F / (NUIS_rule U_F + OOFA_rule U_O): break-even weight of a warning, no deletions")
        be.append(a)
    u26 = _f(pick(rs, h_top_B_m="26.0", condition="Ccal", policy="EpiR1")["U_F"])
    sh = [100 * (1 - _f(pick(rs, h_top_B_m=h, condition="Ccal", policy="EpiR1")["U_F"]) / u26) for h in ("35.0", "45.0")]
    put("t5t_UF_shrink_min", min(sh), p, {"h_top_B_m": "35|45"}, "U_F", "100 (1 - U_F(h) / U_F(26))")
    put("t5t_UF_shrink_max", max(sh), p, {"h_top_B_m": "35|45"}, "U_F", "100 (1 - U_F(h) / U_F(26))")
    put("t5t_breakeven_min", min(be[1:]), p, {"h_top_B_m": "35|45"}, "derived", "min over 35, 45 m")
    put("t5t_breakeven_max", max(be[1:]), p, {"h_top_B_m": "35|45"}, "derived", "max over 35, 45 m")
    p = T / "t_t5_bern_pers.csv"; rs = rows(p)
    m = [r for r in rs if r["metric"] in ("UNW_all", "NUIS_F", "OOFA", "DEL")
         and r["source"] in ("t_twinB_metrics_long", "t_cell_twin_main")]
    put("t5bp_links_max", max(_f(r["abs_diff"]) for r in m), p, {"source": "metrics_long|cell_twin_main",
                                                                 "metric": "UNW_all|NUIS_F|OOFA|DEL"}, "abs_diff", "max")
    m = [r for r in rs if r["source"] == "t_twinB_filter_sweep" and r["key"].startswith("blind")
         and r["metric"].replace("_mean", "") in ("UNW_all", "NUIS_F", "OOFA", "DEL")]
    put("t5bp_tunings_max", max(_f(r["abs_diff"]) for r in m), p, {"source": "t_twinB_filter_sweep", "key": "blind*"},
        "abs_diff", "max")
    p = T / "t_t5_bern_pers_summary.json"; d = jload(p)
    put("t5bp_retire_fp_max", d["max_abs_diff_false_presence_s"]["abs_diff"], p, None,
        "max_abs_diff_false_presence_s/abs_diff")
    p = T / "t_t5_pairs.csv"; rs = rows(p)
    r = pick(rs, variant="paper", condition="Ccal", policy_q="EpiR2", policy_p="EpiR1", metric="live_F_post")
    put("t5pr_r2_live", _f(r["diff_q_minus_p"]), p, {"policy_q": "EpiR2", "metric": "live_F_post"}, "diff_q_minus_p")
    put("t5pr_r2_live_lo", _f(r["channel_ci_lo"]), p, {"policy_q": "EpiR2", "metric": "live_F_post"}, "channel_ci_lo")
    put("t5pr_r2_live_hi", _f(r["channel_ci_hi"]), p, {"policy_q": "EpiR2", "metric": "live_F_post"}, "channel_ci_hi")
    x = [abs(_f(pick(rs, variant="paper", condition="Ccal", policy_q="EpiR2", policy_p="EpiR1", metric=mm)["diff_q_minus_p"]))
         for mm in ("UNW_all", "NUIS_F", "OOFA", "DEL")]
    put("t5pr_r2_static_max", max(x), p, {"policy_q": "EpiR2", "metric": "UNW_all|NUIS_F|OOFA|DEL"}, "diff_q_minus_p",
        "max |diff|")


def r4_misc_values():
    p = T / "t_videoW_residual.csv"; rs = rows(p)
    d = {(r["stream"], r["p_good"]): _f(r["mean"]) for r in rs
         if r["metric"] == "recall_fresh_pct" and r["clips"] == "ALL4" and r["weight"] == "PW"}
    gaps = [d[("h264", pg)] - d[(s, pg)] for pg in ("0.0", "0.0056", "0.02") for s in ("h264ir", "h264fec")]
    put("prot_gap_all_min", min(gaps), p, {"metric": "recall_fresh_pct", "p_good": "0|0.0056|0.02"}, "mean",
        "min of plain H.264 minus protected stream")
    put("prot_gap_all_max", max(gaps), p, {"metric": "recall_fresh_pct", "p_good": "0|0.0056|0.02"}, "mean",
        "max of plain H.264 minus protected stream")
    p = T / "t_cell_video_means.csv"; rs = rows(p)
    fr = [_f(pick(rs, condition="Ccal", stream=s, metric="frozen_pct", clips="ALL4", weight="EW")["mean"])
          for s in ("h264", "h265", "h264ir", "h264fec")]
    put("vid_frozen_Ccal_min", min(fr), p, {"condition": "Ccal", "metric": "frozen_pct"}, "mean", "min over streams")
    put("vid_frozen_Ccal_max", max(fr), p, {"condition": "Ccal", "metric": "frozen_pct"}, "mean", "max over streams")
    put_row("vid_frozen_Ccell_h265", p, rs, "mean", condition="Ccell", stream="h265", metric="frozen_pct", clips="ALL4",
            weight="EW")
    p = T / "t_wire_bitrate_G.csv"; rs = rows(p)
    put_row("wire_tot_mission_hdr", p, rs, "total_kbps_mission_avg", obstacle_feed="dense_G_feed", R="1", headers_B_per_packet="40")
    put_row("wire_tot_active_hdr", p, rs, "total_kbps_active_pass", obstacle_feed="dense_G_feed", R="1", headers_B_per_packet="40")
    put("tick_rate_hz", 1 / VALUES["tick_dt_s"]["value"], Path(ROOT / VALUES["tick_dt_s"]["source"]), None, "tick_dt_s",
        "1 / tick_dt_s")
    p = LD / "F" / "timeline_blind_selected.json"; d = jload(p)
    tr = d["transitions"]
    put("timeline_t_live_again", next(t for t, a, b in tr if a == 2 and b == 0), p, None, "transitions",
        "first transition from warning (2) to live (0)")
    put("timeline_t_warn2", [t for t, a, b in tr if a == 0 and b == 2][1], p, None, "transitions",
        "second transition from live (0) to warning (2)")
    src = Path(ROOT / VALUES["tick_dt_s"]["source"])
    put("copy_delay_s", 3 * VALUES["tick_dt_s"]["value"], src, None, "tick_dt_s", "k_int = 3 cycles x tick_dt_s")
    put("obstacle_rate_overestimate_pct", 100 * (1 - VALUES["tick_rate_hz"]["value"] / 5), src, None, "tick_dt_s",
        "100 (1 - real rate / nominal 5 Hz)")
    p = T / "t_wire_bitrate_G.csv"; rs = rows(p)
    for hdr, h in (("0", ""), ("40", "_hdr")):
        put_row(f"wire_obs_mission{h}", p, rs, "obstacle_kbps_mission_avg", obstacle_feed="dense_G_feed", R="1",
                headers_B_per_packet=hdr)
        put_row(f"wire_obs_active{h}", p, rs, "obstacle_kbps_active_5hz", obstacle_feed="dense_G_feed", R="1",
                headers_B_per_packet=hdr)
        if not h:
            put_row("wire_tot_mission", p, rs, "total_kbps_mission_avg", obstacle_feed="dense_G_feed", R="1",
                    headers_B_per_packet=hdr)
            put_row("wire_tot_active", p, rs, "total_kbps_active_pass", obstacle_feed="dense_G_feed", R="1",
                    headers_B_per_packet=hdr)
    p = T / "t_v4_task_main.csv"; rs = rows(p)
    put_row("v4_pairs", p, rs, "pairs", clipset="neutral", cond="Ccal", stream="twin", ident="B", mem="W1", metric="recall")
    put("syncB_m1_live_drop", -VALUES["syncB_m1_live"]["value"], Path(ROOT / VALUES["syncB_m1_live"]["source"]), None,
        "syncB_m1_live", "sign changed (a fall)")


def v5_values():
    """Round 5: single inferential criterion, symmetric staleness, identity radius, Shapley, detector-independent bound,
    rates on the same basis, recounts (tables t_v5a_*), and the Latin-hypercube experiment, channel conditions that keep
    the position of the outages, calibration recovery, retirement partition and repeatability (tables t_v5b_*)."""
    # ---------------- single criterion (hierarchical bootstrap)
    p = T / "t_v5a_summary.csv"; rs = rows(p)
    sel = {
        "c264": ("central", "recall", "Ccal", "B", "W1", "gemelo − H.264 500"),
        "c265": ("central", "recall", "Ccal", "B", "W1", "gemelo − H.265 500"),
        "p264": ("central", "precision", "Ccal", "B", "W1", "gemelo − H.264 500"),
        "p265": ("central", "precision", "Ccal", "B", "W1", "gemelo − H.265 500"),
        "l264": ("LTE", "recall", "Ccell", "B", "W1", "gemelo − H.264 500"),
        "l265": ("LTE", "recall", "Ccell", "B", "W1", "gemelo − H.265 500"),
        "s264r3w0": ("settings", "recall", "Ccal", "R3", "W0", "gemelo − H.264 500"),
        "r264_250": ("rate", "recall", "Ccal", "B", "W1", "gemelo − H.264 250"),
        "r265_250": ("rate", "recall", "Ccal", "B", "W1", "gemelo − H.265 250"),
        "r264_1000": ("rate", "recall", "Ccal", "B", "W1", "gemelo − H.264 1000"),
        "r265_1000": ("rate", "recall", "Ccal", "B", "W1", "gemelo − H.265 1000"),
        "resBW1": ("resolution", "recall", "lossless", "B", "W1", "4K − 720p sin comprimir"),
        "resBW0": ("resolution", "recall", "lossless", "B", "W0", "4K − 720p sin comprimir"),
        "resR3W1": ("resolution", "recall", "lossless", "R3", "W1", "4K − 720p sin comprimir"),
        "resR3W0": ("resolution", "recall", "lossless", "R3", "W0", "4K − 720p sin comprimir"),
        "g264": ("graded", "recall_g:c35a75", "Ccal", "B", "W1", "gemelo − H.264 500"),
        "g265": ("graded", "recall_g:c35a75", "Ccal", "B", "W1", "gemelo − H.265 500"),
        "st264": ("stale", "Q_ref, por el enlace", "Ccal", "B", "W1", "gemelo − H.264 500"),
        "st265": ("stale", "Q_ref, por el enlace", "Ccal", "B", "W1", "gemelo − H.265 500"),
        "sta265": ("stale", "Q_any, por el enlace", "Ccal", "B", "W1", "gemelo − H.265 500"),
        "stc1_265": ("stale", "Q_ref, por el enlace", "C1", "B", "W1", "gemelo − H.265 500"),
        "stl265": ("stale", "Q_ref, por el enlace", "Ccell", "B", "W1", "gemelo − H.265 500"),
    }
    for tag, key in sel.items():
        flt = dict(zip(("family", "metric", "cond", "ident", "mem", "comparison"), key))
        r = pick(rs, **flt)
        for f in ("point", "hier_lo95", "hier_hi95", "hier_lo90", "hier_hi90", "A", "B", "loco_min", "loco_max", "flightEW"):
            if r[f] not in ("", "nan"):
                put(f"v5s_{tag}_{f}", _f(r[f]), p, flt, f)
    # ---------------- identity radius
    p = T / "t_v5a_radius.csv"; rs = rows(p)
    diffs = {"h264_500": [], "h265_500": []}
    for var in ("rad25", "rad35", "rad50", "rad75"):
        for v in ("h264_500", "h265_500"):
            flt = {"kind": "diff", "cond": "Ccal", "mem": "W1", "variant": var, "stream": v, "metric": "recall"}
            r = pick(rs, **flt)
            for f in ("value", "hier_lo95", "hier_hi95"):
                put(f"v5rad_{var}_{v}_{f}", _f(r[f]), p, flt, f)
            diffs[v].append(_f(r["value"]))
    put("v5rad_h264_other_min", min(diffs["h264_500"][0:1] + diffs["h264_500"][2:]), p, {"variant": "rad25|rad50|rad75"},
        "value", "min over the radii other than 35 m")
    put("v5rad_h264_other_max", max(diffs["h264_500"][0:1] + diffs["h264_500"][2:]), p, {"variant": "rad25|rad50|rad75"},
        "value", "max over the radii other than 35 m")
    put("v5rad_h265_min", min(diffs["h265_500"]), p, {"variant": "rad25..rad75"}, "value", "min over the radii")
    put("v5rad_h265_max", max(diffs["h265_500"]), p, {"variant": "rad25..rad75"}, "value", "max over the radii")
    # ---------------- detector-independent bound
    p = T / "t_v5a_upper_bound.csv"; rs = rows(p)
    def ub(stream, measure, f="value", cond="Ccal"):
        r = pick(rs, cond=cond, stream=stream, measure=measure)
        return _f(r[f]), {"cond": cond, "stream": stream, "measure": measure}
    x, flt = ub("twin", "tick entregado ≤ 1 s, apoyo en el cuadro, ≥ 16 px"); put("v5ub_twin_opp", x, p, flt, "value")
    for v in ("h264_500", "h265_500"):
        x, flt = ub(v, "cur_N16_P0"); put(f"v5ub_{v}_opp", x, p, flt, "value")
        x, flt = ub(v, "cur_N16_P30"); put(f"v5ub_{v}_p30", x, p, flt, "value")
        x, flt = ub(v, "cur_N16_P25"); put(f"v5ub_{v}_p25", x, p, flt, "value")
        for f in ("value", "hier_lo95", "hier_hi95"):
            x, flt = ub(v, "tw_N16 − cur_N16_P30", f); put(f"v5ub_d_{v}_{f}", x, p, flt, f)
    opp = [VALUES[k]["value"] for k in ("v5ub_twin_opp", "v5ub_h264_500_opp", "v5ub_h265_500_opp")]
    put("v5ub_opp_min", min(opp), p, {"measure": "fresh view, support in frame"}, "value", "min over the three arms")
    put("v5ub_opp_max", max(opp), p, {"measure": "fresh view, support in frame"}, "value", "max over the three arms")
    p = T / "t_v5a_upper_bound_psnr.csv"; rs = rows(p)
    put_row("v5ub_hpx_p05", p, rs, "hpx_p05", stream="h264_500", cond="Ccal")
    # ---------------- Shapley
    p = T / "t_v5a_shapley.csv"; rs = rows(p)
    sh = {}
    for r in rs:
        k = (r["clipset"], r["video"], r["factor"])
        sh[k] = r
    tagf = {"identidad": "ident", "memoria": "mem", "detector": "det", "historia": "hist"}
    for f, t in tagf.items():
        vals = [_f(sh[(cs, v, f)]["removed"]) for cs in ("old", "neutral") for v in ("h264_500", "h265_500")]
        put(f"v5sh_{t}_min", min(vals), p, {"factor": f}, "removed", "min over clip sets and codecs")
        put(f"v5sh_{t}_max", max(vals), p, {"factor": f}, "removed", "max over clip sets and codecs")
    gaps = [_f(sh[(cs, v, "SUMA")]["removed"]) for cs in ("old", "neutral") for v in ("h264_500", "h265_500")]
    put("v5sh_gap_min", min(gaps), p, {"factor": "SUMA"}, "removed", "min of the gap reduction")
    put("v5sh_gap_max", max(gaps), p, {"factor": "SUMA"}, "removed", "max of the gap reduction")
    put("v5sh_hist_old", _f(sh[("old", "h264_500", "historia")]["removed"]), p, {"clipset": "old", "factor": "historia"}, "removed")
    put("v5sh_hist_neutral", _f(sh[("neutral", "h264_500", "historia")]["removed"]), p,
        {"clipset": "neutral", "factor": "historia"}, "removed")
    for cs in ("old", "neutral"):
        for v in ("h264_500", "h265_500"):
            r = sh[(cs, v, "razón publicada (gemelo/vídeo)")]
            put(f"v5sh_ratio_{cs}_{v}", _f(r["shapley"]), p, {"clipset": cs, "video": v, "factor": "ratio"}, "shapley")
    r = sh[("neutral", "h264_500", "razón publicada (gemelo/vídeo)")]
    put("v5sh_ratio_neutral_h264_500_lo", _f(r["hier_lo95"]), p, {"clipset": "neutral", "factor": "ratio"}, "hier_lo95")
    put("v5sh_ratio_neutral_h264_500_hi", _f(r["hier_hi95"]), p, {"clipset": "neutral", "factor": "ratio"}, "hier_hi95")
    p = T / "t_v5a_shapley_orders.csv"; rs = rows(p)
    det = [_f(r["removed"]) for r in rs if r["clipset"] == "old" and r["video"] == "h264_500" and r["factor"] == "detector"]
    put("v5sho_old_h264_det_min", min(det), p, {"clipset": "old", "video": "h264_500", "factor": "detector"}, "removed", "min over orders")
    put("v5sho_old_h264_det_max", max(det), p, {"clipset": "old", "video": "h264_500", "factor": "detector"}, "removed", "max over orders")
    p = T / "t_v5a_shapley7.csv"; rs = rows(p)
    for v in ("h264_500", "h265_500"):
        put_row(f"v5sh7_sel_{v}", p, rs, "removed", video=v, factor="selección de clips")
    # ---------------- rates on the same basis and pose in band
    p = T / "t_v5a_rates_same_basis.csv"; rs = rows(p)
    r = pick(rs, arm="gemelo", pose="JSON (registrado)", headers="IPv4/UDP/RTP 40 B")
    put("v5rate_twin_json_mission", _f(r["total_mission"]), p, {"arm": "gemelo", "pose": "JSON", "headers": "RTP 40 B"}, "total_mission")
    put("v5rate_twin_json_active", _f(r["total_active"]), p, {"arm": "gemelo", "pose": "JSON", "headers": "RTP 40 B"}, "total_active")
    put("v5rate_twin_pose_share", 100 * _f(r["pose_kbps"]) / _f(r["total_mission"]), p,
        {"arm": "gemelo", "pose": "JSON", "headers": "RTP 40 B"}, "pose_kbps / total_mission", "x100")
    r = pick(rs, arm="gemelo", pose="binario mínimo (24 B)", headers="IPv4/UDP 28 B")
    put("v5rate_twin_bin_mission", _f(r["total_mission"]), p, {"arm": "gemelo", "pose": "binary 24 B", "headers": "UDP 28 B"}, "total_mission")
    put("v5rate_twin_bin_active", _f(r["total_active"]), p, {"arm": "gemelo", "pose": "binary 24 B", "headers": "UDP 28 B"}, "total_active")
    for v in ("h264_500", "h265_500"):
        r = pick(rs, arm=f"vídeo {v}", pose="JSON (registrado) (datagramas 19,4 Hz)", headers="RTP 40 B/paquete; pose IPv4/UDP 28 B")
        put(f"v5rate_{v}_json", _f(r["total_mission"]), p, {"arm": v, "pose": "JSON datagrams"}, "total_mission")
        r = pick(rs, arm=f"vídeo {v}", pose="binario mínimo (24 B) (datagramas 19,4 Hz)", headers="RTP 40 B/paquete; pose IPv4/UDP 28 B")
        put(f"v5rate_{v}_bin", _f(r["total_mission"]), p, {"arm": v, "pose": "binary datagrams"}, "total_mission")
    p = T / "t_v5a_pose_inband.csv"; rs = rows(p)
    put("v5pose_lost_max", max(_f(r["share_obs_pose_lost"]) for r in rs), p, None, "share_obs_pose_lost", "max over links (%)")
    put("v5pose_drecall_max", max(abs(_f(r["d_inband"])) for r in rs), p, None, "d_inband", "max |change of recall| (pp)")
    # ---------------- staleness: symmetric levels and the analytic prediction
    p = T / "t_v5a_stale_sym.csv"; rs = rows(p)
    for m_, k in (("tw_pred_link_cond", "pred"), ("tw_ref_nl_link_cond", "sim"), ("qref_share", "qref_share")):
        put_row(f"v5st_tw_{k}", p, rs, "value", cond="Ccal", video="h264_500", ident="B", measure=m_)
    # ---------------- design facts, tile 13, recounts
    p = T / "t_v5a_meta.json"; d = jload(p)
    for f, n in d["pairs_per_flight"].items():
        put(f"v5meta_pairs_{f}", n, p, None, f"pairs_per_flight/{f}")
    for f, n in d["clips_per_flight"].items():
        put(f"v5meta_clips_{f}", n, p, None, f"clips_per_flight/{f}")
    put("v5meta_kish_flights", d["kish_effective_flights"], p, None, "kish_effective_flights")
    put("v5meta_multisets", d["hier_distinct_flight_multisets"], p, None, "hier_distinct_flight_multisets")
    put("v5meta_B", d["B"], p, None, "B")
    put("v5meta_shap_cells", d["checks"]["s150_shap_cells_present_in_V4"]["rows"], p, None, "checks/s150_shap_cells_present_in_V4/rows")
    p = T / "t_v5a_tile13.csv"; rs = rows(p)
    flt = {"clipset": "13 clips (+ tesela 13)", "metric": "recall", "ident": "R3", "mem": "W0", "cond": "Ccal",
           "comparison": "gemelo − h264_500"}
    r = pick(rs, **flt)
    for f in ("point", "hier_lo95", "hier_hi95"):
        put(f"v5t13_r3w0_h264_{f}", _f(r[f]), p, flt, f)
    p = T / "t_v5a_recounts.json"; d = jload(p)["recounts"]
    put("v5rc_ticks_S1", d["total_S1_ticks"], p, None, "recounts/total_S1_ticks")
    put("v5rc_ticks_G", d["total_ticks_kept_G_clock"], p, None, "recounts/total_ticks_kept_G_clock")
    put("v5rc_ticks_dropped", d["total_S1_ticks"] - d["total_ticks_kept_G_clock"], p, None,
        "recounts/total_S1_ticks - total_ticks_kept_G_clock")
    put("v5rc_ticks_grid", d["t_twin_meta_n_ticks"], p, None, "recounts/t_twin_meta_n_ticks")
    # ---------------- Latin-hypercube experiment
    p = T / "t_v5b_doe_propagation.csv"; rs = rows(p)
    for resp, t in (("diff_twin_h265_500_BW1_Ccal", "d265"), ("diff_twin_h264_500_BW1_Ccal", "d264"),
                    ("diff_twin_h264_500_R3W0_Ccal", "d264r3"), ("rule_UNW_all", "unw"), ("rule_NUIS_F", "nuis"),
                    ("phantom_share_215_pct", "ph"), ("breakeven_rule_hold", "astar")):
        r = pick(rs, response=resp)
        for f in ("nominal", "median", "p2.5", "p97.5"):
            put(f"v5doe_{t}_{f}", _f(r[f]), p, {"response": resp}, f)
        put(f"v5doe_{t}_pos_pct", 100 * _f(r["share_runs_positive"]), p, {"response": resp}, "share_runs_positive", "x100")
    p = T / "t_v5b_doe_runs.csv"; rs = rows(p)
    runs = [r for r in rs if r["kind"] in ("lhs", "validation")]
    nom = _f(pick(rs, kind="nominal")["diff_twin_h264_500_BW1_Ccal"])
    put("v5doe_d264_nominal_quantile_pct", 100 * sum(_f(r["diff_twin_h264_500_BW1_Ccal"]) < nom for r in runs) / len(runs), p,
        {"kind": "lhs|validation"}, "diff_twin_h264_500_BW1_Ccal", "share of the 224 runs below the nominal value, x100")
    put("v5doe_n_lhs", sum(r["kind"] == "lhs" for r in rs), p, {"kind": "lhs"}, "run", "count")
    put("v5doe_n_val", sum(r["kind"] == "validation" for r in rs), p, {"kind": "validation"}, "run", "count")
    p = T / "t_v5b_doe_fit.csv"; rs = rows(p)
    r = pick(rs, response="diff_twin_h265_500_BW1_Ccal", form="M4")
    put("v5doe_d265_valR2", _f(r["val_R2"]), p, {"response": "diff_twin_h265_500_BW1_Ccal", "form": "M4"}, "val_R2")
    r = pick(rs, response="rule_UNW_all", form="M4")
    for f in ("dtB", "dgs", "dref"):
        put(f"v5doe_unw_share_{f}", 100 * _f(r[f"varshare_{f}"]), p, {"response": "rule_UNW_all", "form": "M4"}, f"varshare_{f}", "x100")
    sh = [100 * _f(pick(rs, response=x, form="M4")["varshare_rsc"]) for x in
          ("rule_NUIS_F", "phantom_share_215_pct", "hold_UNW_all", "rule_live_F_post")]
    put("v5doe_rsc_share_min", min(sh), p, {"form": "M4", "response": "NUIS|phantom|hold UNW|live"}, "varshare_rsc", "min x100")
    put("v5doe_rsc_share_max", max(sh), p, {"form": "M4", "response": "NUIS|phantom|hold UNW|live"}, "varshare_rsc", "max x100")
    p = T / "t_v5b_doe_design_quality.json"; d = jload(p)
    put("v5doe_corr_main", d["max_abs_corr_main_effects"], p, None, "max_abs_corr_main_effects")
    put("v5doe_corr_2fi", d["max_abs_corr_main_plus_2FI_columns"], p, None, "max_abs_corr_main_plus_2FI_columns")
    # ---------------- link conditions that keep the position of the outages
    p = T / "t_v5b_channel_alignment.csv"; rs = rows(p)
    for c in ("Ccal", "Ctrace", "CGEd"):
        r = pick(rs, condition=c, flight="pooled")
        put(f"v5al_{c}_all", 100 * _f(r["all_ticks"]), p, {"condition": c, "flight": "pooled"}, "all_ticks", "x100")
        put(f"v5al_{c}_view", 100 * _f(r["in_view_ticks"]), p, {"condition": c, "flight": "pooled"}, "in_view_ticks", "x100")
    p = T / "t_v5b_channel_task.csv"; rs = rows(p)
    r = pick(rs, condition="Ctrace", ident_mem="B/W1")
    for f in ("recall_twin", "recall_h264_500", "recall_h265_500"):
        put(f"v5ch_Ctrace_{f}", _f(r[f]), p, {"condition": "Ctrace", "ident_mem": "B/W1"}, f)
    p = T / "t_v5b_channel_stale.csv"; rs = rows(p)
    for c in ("Ctrace", "CGEd", "Ccal", "Ccell_contig"):
        for v in ("h264_500", "h265_500"):
            r = pick(rs, condition=c, video=v)
            put(f"v5chs_{c}_{v}_video", _f(r["video_disp_stale_pct"]), p, {"condition": c, "video": v}, "video_disp_stale_pct")
        put(f"v5chs_{c}_twin", _f(pick(rs, condition=c, video="h264_500")["twin_link_stale_pct"]), p,
            {"condition": c, "video": "h264_500"}, "twin_link_stale_pct")
    put("v5chs_contig_max", max(VALUES["v5chs_Ccell_contig_twin"]["value"], VALUES["v5chs_Ccell_contig_h264_500_video"]["value"],
                                VALUES["v5chs_Ccell_contig_h265_500_video"]["value"]), p, {"condition": "Ccell_contig"},
        "twin_link_stale_pct, video_disp_stale_pct", "max over the arms")
    p = T / "t_v5b_channel_frozen.csv"; rs = rows(p)
    for c in ("Ctrace", "Ccal", "Ccell_contig"):
        for v in ("h264_500", "h265_500"):
            put_row(f"v5fr_{c}_{v}", p, rs, "frozen_pct", condition=c, video=v)
    p = T / "t_v5b_channel_twin.csv"; rs = rows(p)
    put_row("v5ct_Ctrace_live", p, rs, "live_F_post", condition="Ctrace", policy="HoldLast")
    put_row("v5ct_Ctrace_hold_unwloss", p, rs, "UNW_loss", condition="Ctrace", policy="HoldLast")
    put_row("v5ct_Ccal_hold_unwloss", p, rs, "UNW_loss", condition="Ccal", policy="HoldLast")
    put_row("v5ct_Ctrace_astar", p, rs, "UNW_all", condition="Ctrace", policy="breakeven EpiR1/HoldLast (d=1)")
    p = T / "t_v5b_channel_orders.csv"; rs = rows(p)
    for c in ("Ccal", "Ctrace"):
        r = pick(rs, condition=c, claim="Bernoulli - EpiR1, UNW_all")
        for f in ("diff_pp", "pass_lo", "pass_hi"):
            put(f"v5co_{c}_bern_rule_{f}", _f(r[f]), p, {"condition": c, "claim": "Bernoulli - EpiR1, UNW_all"}, f)
    put_row("v5co_Ccal_aoi30_bern", p, rs, "diff_pp", condition="Ccal", claim="AoI30 - Bernoulli, OOFA")
    # ---------------- synthetic recovery of the calibration
    p = T / "t_v5b_smm_recovery.csv"; rs = rows(p)
    r = pick(rs, p_true="0.0580", TB_true="2.3900")
    for f in ("p_rel_bias_pct", "TB_rel_bias_pct", "p_rel_rmse_pct", "logTB_rmse", "cover_p_pct", "cover_TB_pct",
              "cover_joint_pct", "n_datasets", "mean_outages"):
        put(f"v5smm_{f}", _f(r[f]), p, {"p_true": "0.0580", "TB_true": "2.3900"}, f)
    r = pick(rs, p_true="0.0200", TB_true="5.0000")
    for f in ("cover_p_pct", "cover_TB_pct", "mean_outages"):
        put(f"v5smm_lo_{f}", _f(r[f]), p, {"p_true": "0.0200", "TB_true": "5.0000"}, f)
    # ---------------- retirements: partition and placebo of the cells with a new view
    p = T / "t_v5b_retire_contingency.csv"; rs = rows(p)
    r = pick(rs, G_s="0.0")
    for f, k in (("in_view_and_new_view (re-entry)", "reentry"), ("in_view_no_new_view (rest of current pass only)", "rest"),
                 ("not_in_view_new_view", "newview_out"), ("not_in_view_no_later_view", "never"), ("in_view_at_ret", "in_view"),
                 ("new_view", "new_view"), ("later_view_s85", "later"), ("total", "total")):
        put(f"v5ret_{k}", _f(r[f]), p, {"G_s": "0.0"}, f)
    put("v5ret_not_in_view", _f(r["total"]) - _f(r["in_view_at_ret"]), p, {"G_s": "0.0"}, "total - in_view_at_ret")
    p = T / "t_v5b_retire_cells.csv"; rs = rows(p)
    pl = [_f(pick(rs, policy="EpiR1", cell=c)["placebo_flag_after_pct"]) for c in ("A_in_view_reentry", "C_new_view")]
    put("v5ret_rule_placebo_min", min(pl), p, {"policy": "EpiR1", "cell": "A|C"}, "placebo_flag_after_pct", "min")
    put("v5ret_rule_placebo_max", max(pl), p, {"policy": "EpiR1", "cell": "A|C"}, "placebo_flag_after_pct", "max")
    # ---------------- repeatability
    p = T / "t_v5b_repeat_gpu.json"; d = jload(p)
    put("v5rep_pictures", d["pictures_compared"], p, None, "pictures_compared")
    put("v5rep_same", d["pictures_same_model_set"], p, None, "pictures_same_model_set")
    put("v5rep_maxpx", d["max_box_diff_px"], p, None, "max_box_diff_px")
    p = T / "t_v5b_repeat_gpu.csv"; rs = rows(p)
    put_row("v5rep_rollouts", p, rs, "n_rollouts", ident_mem="B/W1")
    put("v5rep_tp_changes", sum(_f(r["rollouts_with_tp_diff"]) for r in rs), p, None, "rollouts_with_tp_diff", "sum over modes")
    p = T / "t_v5b_repeat_perturb.csv"; rs = rows(p)
    for o, k in (("twin_rule_UNW_all", "unw"), ("twin_rule_NUIS_F", "nuis"), ("task_diff_twin_h265_500_BW1_Ccal", "d265"),
                 ("twin_bern_DEL", "del")):
        put_row(f"v5rep_{k}_sd", p, rs, "sd", output=o)
    put_row("v5rep_del_mean", p, rs, "mean", output="twin_bern_DEL")
    put_row("v5rep_del_nominal", p, rs, "nominal", output="twin_bern_DEL")
    put_row("v5rep_draws", p, rs, "draws", output="twin_bern_DEL")


# ------------------------------------------------------------------------------------------------
# Registry of the manuscript numbers (claims_ledger.py format). A claim is a literal snippet of the .tex in which
# the registered numbers are written between double angle quotes; each one is matched to a key of the
# claims_sources JSON (or to a JSON file and pointer, written "file#/pointer"). Decimals are taken from the
# number as written; "|tol" after a number gives an explicit tolerance (for rounded statements such as "about").
# ------------------------------------------------------------------------------------------------
REG = ROOT / "reproducibility" / "claims_registry_simpat.json"
NUMG = r"(?P<v{i}>-?\d+(?:(?:\{{,\}}|[.,])\d+)*)"
MARK = re.compile(r"«([^»]+)»")


def snippet_claim(cid, snippet, keys, doc="pipeline_b_concept.tex"):
    parts = MARK.split(snippet)
    lits, nums = parts[0::2], parts[1::2]
    if len(nums) != len(keys):
        raise ValueError(f"{cid}: {len(nums)} marked numbers, {len(keys)} keys")
    rx, vals = "", []
    for i, lit in enumerate(lits):
        rx += re.escape(lit)
        if i < len(nums):
            txt, _, tol = nums[i].partition("|")
            rx += NUMG.format(i=i + 1)
            dec = len(txt.split(".")[1]) if "." in txt else 0
            k = keys[i]
            if "#" in k:
                f, ptr = k.split("#", 1)
                src = {"file": f, "pointer": ptr}
            else:
                if k not in VALUES:
                    raise KeyError(f"{cid}: unknown key {k}")
                src = {"file": rel(OUT), "pointer": f"/values/{k}/value"}
            v = {"sources": [src], "decimals": dec}
            if tol:
                v["tol"] = float(tol)
            vals.append(v)
    return {"id": cid, "doc": doc, "locale": "en", "locate": {"regex": rx}, "values": vals,
            "note": "round 5, generated by s121_claims_sources.py"}


def _locates_once(c, text):
    try:
        ms = list(re.finditer(c["locate"]["regex"], text, re.S))
    except re.error:
        return False
    if len(ms) != 1:
        return False
    return len([k for k in ms[0].groupdict() if re.fullmatch(r"v\d+", k)]) == len(c["values"])


def build_registry():
    texts = {}

    def text_of(doc):
        if doc not in texts:
            texts[doc] = (ROOT / doc).read_text(encoding="utf-8")
        return texts[doc]
    old = json.loads(REG.read_text(encoding="utf-8")) if REG.exists() else {"claims": []}
    new = [snippet_claim(*c) for c in CLAIMS]
    ids = {c["id"] for c in new}
    keep, dropped = [], []
    for c in old["claims"]:
        if c["id"].startswith(("R4-", "R5-")) or c["id"] in ids:
            continue
        (keep if _locates_once(c, text_of(c.get("doc", "pipeline_b_concept.tex"))) else dropped).append(c)
    bad = [c["id"] for c in new if not _locates_once(c, text_of(c["doc"]))]
    if bad:
        raise SystemExit(f"claims that do not locate exactly once: {bad}")
    out = {"description": "Numbers of pipeline_b_concept.tex and supplementary.tex against their sources (claims_ledger.py). "
                          "Claims R4-* and R5-* are "
                          "generated by evidence_20261028/scripts/s121_claims_sources.py from literal snippets of the "
                          "manuscript; the other claims were written in round 3 and are kept while their text is unchanged.",
           "claims": keep + new,
           "dropped_last_run": sorted(c["id"] for c in dropped)}
    REG.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {rel(REG)}: {len(keep)} kept + {len(new)} new claims; {len(dropped)} dropped (text rewritten)")


_TW = "evidence_20261028/tables/"
_SUP = "supplementary.tex"
CLAIMS = [
    # ---------------------------------------------------------------- abstract
    ("R5-ABS-1", r"four inspection flights with $«13»$ surveyed supports", ["n_supports"]),
    ("R5-ABS-2", r"On $«12»$ clips from three flights, selected from geometry alone, the twin and $500$~kbps H.265 video were "
                 r"equivalent within $\pm 10$ points on the LTE trace ($+«0.5»$ points, $95\,\%$ hierarchical interval "
                 r"[$«-7.3»$, $+«5.9»$])",
     ["v4_n_clips", "v5s_l265_point", "v5s_l265_hier_lo95", "v5s_l265_hier_hi95"]),
    ("R5-ABS-3", r"the twin led by a median of $«6.6»$ points. Both streams delivered a fresh view of $«95»$--$«96»\,\%$ of the "
                 r"in-view supports; the shared perception chain, not the link, set the recall of about $«45|1»\,\%$",
     ["v5doe_d264_median", "v5ub_opp_min", "v5ub_opp_max", "v4_Ccal_twin_BW1_recall"]),
    ("R5-ABS-4", r"suggested an advantage of up to $«5.9»$ times, mostly from the identity rule and memory.",
     ["br_secondary_ratio_h264_500"]),
    # ---------------------------------------------------------------- model, inputs, wire
    ("R5-MOD-1", r"every twelfth video frame ($\Delta t = «0.206»$~s), nominally $5$~Hz and in fact $«4.85»$~Hz",
     ["tick_dt_s", "tick_rate_hz"]),
    ("R5-MOD-2", r"The four flights give $«2{,}989»$ ticks: the $«2{,}995»$ cycles on which the detector ran, less $«6»$ whose "
                 r"synchronized pose falls beyond the end of the logged trajectory (a grid of one tick per twelve trajectory rows "
                 r"would give $«3{,}006»$)", ["v5rc_ticks_G", "v5rc_ticks_S1", "v5rc_ticks_dropped", "v5rc_ticks_grid"]),
    ("R4-INP-1", r"the $«253»$ detector boxes of Corridor~B that lie fully inside the frame to the projected towers gives a "
                 r"median of $«38.4»$~m (interquartile range $«36.0»$--$«41.8»$~m)", ["t5h_n", "t5h_median", "t5h_q25", "t5h_q75"]),
    ("R4-INP-2", r"its $«53»$ obstacle datagrams become phantom tracks", [_TW + "t_wire_bitrate_G.json#/dense_G_per_flight/M_20_1"]),
    ("R5-WIRE-1", r"(at the real $«4.85»$~Hz the obstacle rate is about $«3»\,\%$ lower)",
     ["tick_rate_hz", "obstacle_rate_overestimate_pct"], _SUP),
    ("R5-WIRE-2", r"Obstacles & $«4.55»$ & $«23.01»$ & $«4.87»$ & $«24.61»$ \\",
     ["wire_obs_mission", "wire_obs_active", "wire_obs_mission_hdr", "wire_obs_active_hdr"], _SUP),
    ("R5-WIRE-3", r"Total & $«38.88»$ & $«57.34»$ & $«45.41»$ & $«65.15»$ \\",
     ["wire_tot_mission", "wire_tot_active", "wire_tot_mission_hdr", "wire_tot_active_hdr"], _SUP),
    ("R4-WIRE-4", r"the $95\,\%$ radius ($«575.3»$~B mean logged line). With no geofence the four flights produce $«612»$ "
                  r"obstacle datagrams; $«53»$ of them come from flight M\_20\_1",
     [_TW + "t_wire_bitrate_G.json#/obstacle_size_B_mean", _TW + "t_wire_bitrate_G.json#/n_datagrams/dense_G_feed",
      _TW + "t_wire_bitrate_G.json#/dense_G_per_flight/M_20_1"]),
    ("R4-DUCC-1", r"$«69»$ LTE uplink traces from $«54»$ flights", ["ducc_n_links_airborne", "ducc_n_flights"]),
    ("R4-CAP-1", r"within $«0.07»$ points of the lossless values", ["cell_vs_lossless_maxdiff"]),
    ("R5-CAP-2", r"the persistence filter lies within $«0.3»$ points of it at every setting", ["t5bp_tunings_max"], _SUP),
    ("R5-CAP-3", r"(a) Share of the $«1{,}902»$ instant--support pairs shown", ["v4_pairs"], _SUP),
    ("R4-CLIP-1", r"Twelve of the $«13»$ eligible tiles", ["v4_n_eligible"]),
    ("R4-CLIP-2", r"both corridors (no tile of M\_20\_1 has a support in view) and contain $«1{,}902»$ pairs", ["v4_pairs"]),
    ("R5-POL-1", r"differ from the Bernoulli filter by at most $«0.1»$ points on every support objective and link ($«0.30»$ "
                 r"across nine tunings), and their retirement results agree within $«0.03»$~s",
     ["t5bp_links_max", "t5bp_tunings_max", "t5bp_retire_fp_max"]),
    ("R4-MEAS-1", r"(UNDISC $= «59.6»\,\%$ of $U$ and $«37.5»\,\%$ of $U_F$)", ["t5d_undisc", "t5d_undisc_F"]),
    # ---------------------------------------------------------------- verification and validation
    ("R4-VER-1", r"onboard candidates of $«1{,}548»$ ticks", ["v4chk_det_ticks"]),
    ("R4-VER-2", r"main video rollouts in $«1{,}608»$ of $«1{,}608»$ rollouts; and the asymmetric scoring is reproduced "
                 r"rollout by rollout in $«1{,}632»$ of $«1{,}640»$ rollouts. The $«8»$ exceptions",
     ["v4chk_rollouts_copy", "v4chk_rollouts_copy", "v4chk_bridge_ok", "v4chk_bridge_n", "v4chk_bridge_mism"]),
    ("R5-VER-3", r"by up to $«0.67»$ in the plugin replays and from $«0.37»$ to $«0.88»$ in the logged example",
     ["ue_closed_form_jump_max", "timeline_b_before", "timeline_b_after"]),
    ("R4-VER-4", r"and on $«97.3»$--$«100»\,\%$ per flight with the real detector", ["ue_dense_agree_min", "ue_dense_agree_max"]),
    ("R4-VER-5", r"raised live confirmation by $«0.08»$ points ([$«0.04»$, $«0.12»$]) on the C2 stress link and changed the "
                 r"four static objectives by at most $«0.01»$ points",
     ["t5pr_r2_live", "t5pr_r2_live_lo", "t5pr_r2_live_hi", "t5pr_r2_static_max"]),
    ("R5-VER-6", r"a bad state lasts $«2.39»$~s on average, so a copy sent $«0.62»$~s later",
     [_TW + "t_channel_calibration.json#/airborne/pooled/smm/T_B_s", "copy_delay_s"]),
    ("R5-VER-8", r"The Shapley factorial reproduces the $«25{,}600»$ cells", ["v5meta_shap_cells"]),
    ("R5-VER-9", r"Re-detecting the $«1{,}339»$ pictures altered by loss in the $«1{,}200»$ C2-stress rollouts of the matched "
                 r"task one picture per GPU batch, instead of batches of up to $16$, returned the same top-1 boxes for "
                 r"$«1{,}338»$ of them (largest coordinate difference $«0.52»$~px)",
     ["v5rep_pictures", "v5rep_rollouts", "v5rep_same", "v5rep_maxpx"]),
    ("R5-VER-10", r"agrees in $«93»\,\%$ (YOLOE-26s-seg) and $«92»\,\%$ (YOLOv11n) of $«619»$ frames. Propagating disagreement "
                  r"of that size into both arms ($«20»$ draws) moved the rule's unwarned staleness and nuisance warnings by a "
                  r"standard deviation of $«0.20»$ and $«0.37»$ points and the twin $-$ H.265 difference by $«1.46»$ points, but "
                  r"the existence filter's deletions by $«1.78»$ points (mean $«5.87»$ against $«7.97»\,\%$)",
     ["det_rerun_yoloe_presence_pct", "det_rerun_v11_presence_pct", "det_rerun_frames", "v5rep_draws", "v5rep_unw_sd",
      "v5rep_nuis_sd", "v5rep_d265_sd", "v5rep_del_sd", "v5rep_del_mean", "v5rep_del_nominal"]),
    ("R5-VER-11", r"($«100»$ data sets per point; \supp{Table~\ref{S-tab:smm}}). At $p = 0.058$, $T_B = 2.39$~s the estimator "
                  r"is nearly unbiased ($+«3.0»\,\%$ in $p$, $+«1.7»\,\%$ in $T_B$; relative RMSE $«28»\,\%$ in $p$, RMSE "
                  r"$«0.26»$ in $\log T_B$), but the block-bootstrap intervals under-cover: $«86»\,\%$ for $p$, $«90»\,\%$ for "
                  r"$T_B$ and $«80»\,\%$ jointly",
     ["v5smm_n_datasets", "v5smm_p_rel_bias_pct", "v5smm_TB_rel_bias_pct", "v5smm_p_rel_rmse_pct", "v5smm_logTB_rmse",
      "v5smm_cover_p_pct", "v5smm_cover_TB_pct", "v5smm_cover_joint_pct"]),
    ("R5-VER-12", r"$T_B$ is poorly identified (coverage $«74»$--$«82»\,\%$)", ["v5smm_lo_cover_p_pct", "v5smm_lo_cover_TB_pct"]),
    ("R5-VAL-1", r"they remove $«9.0»\,\%$ of the obstacle datagrams over the four flights but only $«2.0»\,\%$ of those sent "
                 r"with a support in the reference frustum, against $«5.5»$ and $«5.8»\,\%$ under the stationary GE",
     ["v5al_Ctrace_all", "v5al_Ctrace_view", "v5al_Ccal_all", "v5al_Ccal_view"]),
    ("R5-VAL-2", r"the calibrated $p$) gives $«9.1»$ and $«2.2»\,\%$.", ["v5al_CGEd_all", "v5al_CGEd_view"]),
    ("R4-G-02", r"covers only $«64.3»\,\%$ of the errors when evaluated leaving one flight out ($«144»/«224»$); the scaled "
                r"conformal envelope covers $«92.9»\,\%$ ($«208»/«224»$), with a radius of $«89»$~m",
     ["r95_e0_cov", "r95_e0_k", "r95_n", "r95_e1_cov", "r95_e1_k", "r95_n", "r95_at_215"]),
    ("R4-G-03", r"has a median of $«19.25»$~m (95\,\% CI $«14.72»$--$«26.92»$~m, cluster bootstrap over nine flight--support "
                r"passes) and a p95 of $«59.5»$~m. Of the $«612»$ frames with a detection, $«388»$ are not associated",
     ["geo_median", "geo_median_lo", "geo_median_hi", "geo_p95", "geo_frames", "geo_unassoc3"]),
    ("R4-G-04", r"The median is $«15.39»$~m in Corridor~A and $«20.76»$~m in Corridor~B", ["geo_all_A_median", "geo_all_B_median"]),
    # ---------------------------------------------------------------- design
    ("R5-DES-1", r"($«2»$, $«2»$ and $«8»$ clips; $«905»$, $«83»$ and $«914»$ pairs)",
     ["v5meta_clips_M_20_1RR", "v5meta_clips_M_20_1R", "v5meta_clips_M_1_LiDAR+RGB", "v5meta_pairs_M_20_1RR",
      "v5meta_pairs_M_20_1R", "v5meta_pairs_M_1_LiDAR+RGB"]),
    ("R5-DES-2", r"($«2000»$ draws). With three flights this bootstrap has only $«10»$ distinct multisets of flights and can "
                 r"under-cover; the Kish effective number of flights is $«2.2»$.",
     ["v5meta_B", "v5meta_multisets", "v5meta_kish_flights"]),
    ("R5-DES-3", r"The design has $«192»$ runs chosen for near-orthogonality (largest absolute correlation $«0.03»$ between "
                 r"factors and $«0.17»$ among the main-effect and interaction columns) and $«32»$ independent validation runs",
     ["v5doe_n_lhs", "v5doe_corr_main", "v5doe_corr_2fi", "v5doe_n_val"]),
    # ---------------------------------------------------------------- matched task
    ("R5-V-01", r"the twin showed $«46.8»\,\%$ of the $«1{,}902»$ pairs, H.264 $«45.4»\,\%$ and H.265 $«46.3»\,\%$ "
                r"(Table~\ref{tab:v4}). Against H.265 the paired difference was $+«0.5»$ points ($95\,\%$ hierarchical interval "
                r"[$«-7.3»$, $+«5.9»$])",
     ["v4_Ccell_twin_BW1_recall", "v4_pairs", "v4_Ccell_h264_500_BW1_recall", "v4_Ccell_h265_500_BW1_recall",
      "v5s_l265_point", "v5s_l265_hier_lo95", "v5s_l265_hier_hi95"]),
    ("R5-V-02", r"Against H.264 it was $+«1.4»$ points ([$«-20.6»$, $+«19.2»$]); no difference",
     ["v5s_l264_point", "v5s_l264_hier_lo95", "v5s_l264_hier_hi95"]),
    ("R5-V-03", r"On the aligned C2 trace the values were $«46.4»$, $«45.0»$ and $«45.9»\,\%$, and on the C2 stress link "
                r"$«44.7»$, $«43.3»$ and $«44.5»\,\%$, and the differences $+«1.4»$ ([$«-20.1»$, $+«18.6»$]) and $+«0.3»$ "
                r"points ([$«-7.5»$, $+«5.5»$]; $90\,\%$ [$«-5.9»$, $+«4.8»$])",
     ["v5ch_Ctrace_recall_twin", "v5ch_Ctrace_recall_h264_500", "v5ch_Ctrace_recall_h265_500", "v4_Ccal_twin_BW1_recall",
      "v4_Ccal_h264_500_BW1_recall", "v4_Ccal_h265_500_BW1_recall", "v5s_c264_point", "v5s_c264_hier_lo95",
      "v5s_c264_hier_hi95", "v5s_c265_point", "v5s_c265_hier_lo95", "v5s_c265_hier_hi95", "v5s_c265_hier_lo90",
      "v5s_c265_hier_hi90"]),
    ("R5-V-04", r"Leaving out one clip moves the difference against H.264 from $«-4.4»$ to $+«8.1»$ points, and the "
                r"flight-equal-weight differences were $+«5.0»$ and $+«0.2»$ points.",
     ["v5s_c264_loco_min", "v5s_c264_loco_max", "v5s_c264_flightEW", "v5s_c265_flightEW"]),
    ("R5-V-05", r"(with the $3^\circ$ gate and the latest observation, $+«6.9»$ points, [$«-0.2»$, $+«20.8»$])",
     ["v5s_s264r3w0_point", "v5s_s264r3w0_hier_lo95", "v5s_s264r3w0_hier_hi95"]),
    ("R5-V-06", r"the twin led by $«6.1»$ to $«8.6»$ points, and at $50$~m the difference was detected ([$+«0.7»$, $+«23.2»$])",
     ["v5rad_h264_other_min", "v5rad_h264_other_max", "v5rad_rad50_h264_500_hier_lo95", "v5rad_rad50_h264_500_hier_hi95"]),
    ("R5-V-07", r"Against H.265 the difference stayed between $+«0.3»$ and $+«4.2»$ points for every radius. With the graded "
                r"recall, which does not depend on a hard radius, the differences were $+«5.4»$ points ([$«-1.9»$, $+«17.1»$]) "
                r"and $+«1.1»$ points ([$«-5.1»$, $+«5.8»$]",
     ["v5rad_h265_min", "v5rad_h265_max", "v5s_g264_point", "v5s_g264_hier_lo95", "v5s_g264_hier_hi95", "v5s_g265_point",
      "v5s_g265_hier_lo95", "v5s_g265_hier_hi95"]),
    ("R5-V-08", r"the twin's precision was $«68.2»\,\%$ against $«76.7»$ and $«74.7»\,\%$ (differences $«-8.5»$, "
                r"[$«-34.8»$, $+«48.5»$], and $«-6.5»$, [$«-20.6»$, $+«34.8»$])",
     ["v4_Ccal_twin_BW1_precision", "v4_Ccal_h264_500_BW1_precision", "v4_Ccal_h265_500_BW1_precision", "v5s_p264_point",
      "v5s_p264_hier_lo95", "v5s_p264_hier_hi95", "v5s_p265_point", "v5s_p265_hier_lo95", "v5s_p265_hier_hi95"]),
    ("R5-V-09", r"contained the support for $«95»$--$«96»\,\%$ of the pairs on the C2 stress link ($«94.7»\,\%$ twin, $«96.3»$ "
                r"and $«95.7»\,\%$ video), and the $5$th percentile of the height of the supports in the picture was $«55»$ "
                r"pixels. The recall of about $«45|1»\,\%$",
     ["v5ub_opp_min", "v5ub_opp_max", "v5ub_twin_opp", "v5ub_h264_500_opp", "v5ub_h265_500_opp", "v5ub_hpx_p05",
      "v4_Ccal_twin_BW1_recall"]),
    ("R5-V-10", r"reached a local luma PSNR of $30$~dB in $«56.5»\,\%$ (H.264) and $«72.9»\,\%$ (H.265) of the pairs, so the "
                r"bound of the twin exceeded that of the video by $+«38.2»$ ([$+«19.0»$, $+«62.8»$]) and $+«21.9»$ points "
                r"([$+«1.9»$, $+«48.6»$])",
     ["v5ub_h264_500_p30", "v5ub_h265_500_p30", "v5ub_d_h264_500_value", "v5ub_d_h264_500_hier_lo95",
      "v5ub_d_h264_500_hier_hi95", "v5ub_d_h265_500_value", "v5ub_d_h265_500_hier_lo95", "v5ub_d_h265_500_hier_hi95"]),
    ("R5-V-11", r"($«86.8»$--$«94.1»\,\%$ at $25$~dB)", ["v5ub_h264_500_p25", "v5ub_h265_500_p25"]),
    ("R5-V-12", r"$+«3.5»$ ([$«-7.5»$, $+«21.2»$]) and $+«0.7»$ points with blind tracks, and $«-2.2»$ and $«-2.8»$ points",
     ["v5s_resBW1_point", "v5s_resBW1_hier_lo95", "v5s_resBW1_hier_hi95", "v5s_resBW0_point", "v5s_resR3W1_point",
      "v5s_resR3W0_point"]),
    ("R4-V-09", r"it cost H.264 $«4.9»$--$«10.7»$ points and H.265 $«1.3»$--$«5.2»$ points",
     ["v4c_h264_500_streamcomp_min", "v4c_h264_500_streamcomp_max", "v4c_h265_500_streamcomp_min",
      "v4c_h265_500_streamcomp_max"]),
    ("R4-V-10", r"($«-2.1»$ for the twin, $+«2.1»$ and $+«2.0»$ for the video)",
     ["v4c_h264_500_BW1_twinlink", "v4c_h264_500_BW1_vidlink", "v4c_h265_500_BW1_vidlink"]),
    ("R5-V-13", r"gave the twin up to $«5.9»$ times the recall of the video: $«5.9»$ (H.264) and $«4.2»$ (H.265) times on the "
                r"four secondary clips, which were selected on the twin's detections, and $«5.2»$ ([$«3.2»$, $«10.7»$]) and "
                r"$«3.4»$ times",
     ["v5sh_ratio_old_h264_500", "v5sh_ratio_old_h264_500", "v5sh_ratio_old_h265_500", "v5sh_ratio_neutral_h264_500",
      "v5sh_ratio_neutral_h264_500_lo", "v5sh_ratio_neutral_h264_500_hi", "v5sh_ratio_neutral_h265_500"]),
    ("R5-V-14", r"attributes $«17.7»$--$«24.5»$ points of the $«32»$--$«37»$-point reduction of the gap to the identity rule, "
                r"$«5.5»$--$«10.3»$ to the memory, $«2.5»$--$«14.5»$ to the detector configuration and $«0.5»$ (secondary "
                r"clips) or $«6.8»$ points (geometry-selected clips)",
     ["v5sh_ident_min", "v5sh_ident_max", "v5sh_gap_min", "v5sh_gap_max", "v5sh_mem_min", "v5sh_mem_max", "v5sh_det_min",
      "v5sh_det_max", "v5sh_hist_old", "v5sh_hist_neutral"]),
    ("R5-V-15", r"the detector configuration takes $«7.2»$ or $«26.1»$ points", ["v5sho_old_h264_det_min", "v5sho_old_h264_det_max"]),
    ("R5-V-16", r"the selection of clips accounts for $«1.1»$ and $«2.0»$ points", ["v5sh7_sel_h264_500", "v5sh7_sel_h265_500"]),
    ("R5-V-17", r"at $250$~kbps the twin led H.264 by $«18.7»$ points ([$+«3.3»$, $+«39.7»$]), and no difference was detected "
                r"against H.265 ($+«5.5»$, [$«-3.1»$, $+«13.7»$]) or at $1000$~kbps ($«-7.4»$, [$«-28.6»$, $+«4.3»$], and "
                r"$«-8.8»$, [$«-28.5»$, $+«1.7»$])",
     ["v5s_r264_250_point", "v5s_r264_250_hier_lo95", "v5s_r264_250_hier_hi95", "v5s_r265_250_point",
      "v5s_r265_250_hier_lo95", "v5s_r265_250_hier_hi95", "v5s_r264_1000_point", "v5s_r264_1000_hier_lo95",
      "v5s_r264_1000_hier_hi95", "v5s_r265_1000_point", "v5s_r265_1000_hier_lo95", "v5s_r265_1000_hier_hi95"]),
    ("R5-V-18", r"the twin needs $«45.4»$~kbps on average and $«65.2»$~kbps during an active pass, against $«604»$ and $«617»$~kbps",
     ["v5rate_twin_json_mission", "v5rate_twin_json_active", "v5rate_h264_500_json", "v5rate_h265_500_json"]),
    ("R5-V-19", r"The JSON pose takes $«89»\,\%$ of the twin's mean rate; a $24$-byte binary pose over UDP would bring the twin "
                r"to $«12.8»$~kbps ($«32.2»$~kbps during a pass) against $«573»$ and $«586»$~kbps",
     ["v5rate_twin_pose_share", "v5rate_twin_bin_mission", "v5rate_twin_bin_active", "v5rate_h264_500_bin",
      "v5rate_h265_500_bin"]),
    ("R5-V-20", r"lost it for at most $«0.3»\,\%$ of the displayed pictures and changed no recall by more than $«0.08»$ points",
     ["v5pose_lost_max", "v5pose_drecall_max"]),
    ("R5-V-21", r"the twin showed none live because of the link at $«2.9»\,\%$ of them on the C2 stress link, H.264 at "
                r"$«2.9»\,\%$ and H.265 at $«3.1»\,\%$; the paired differences ($«0.0»$, [$«-0.7»$, $+«1.0»$], and $«-0.3»$, "
                r"[$«-0.8»$, $+«0.9»$])",
     ["v5s_st264_A", "v5s_st264_B", "v5s_st265_B", "v5s_st264_point", "v5s_st264_hier_lo95", "v5s_st264_hier_hi95",
      "v5s_st265_point", "v5s_st265_hier_lo95", "v5s_st265_hier_hi95"]),
    ("R5-V-22", r"($«-0.6»$, [$«-1.0»$, $«-0.1»$]; $«-1.8»$, [$«-2.8»$, $«-0.3»$])",
     ["v5s_sta265_point", "v5s_sta265_hier_lo95", "v5s_sta265_hier_hi95", "v5s_stc1_265_point", "v5s_stc1_265_hier_lo95",
      "v5s_stc1_265_hier_hi95"]),
    ("R5-V-23", r"On the LTE trace both were at most $«0.2»\,\%$.", ["v5s_stl265_B"]),
    ("R5-V-24", r"the prediction ($«4.45»\,\%$ for the twin given a support it would show) matched the simulation ($«4.53»\,\%$)",
     ["v5st_tw_pred", "v5st_tw_sim"]),
    ("R5-V-25", r"($Q_{\mathrm{ref}}$, $«57.5»\,\%$ of the instants)", ["v5st_tw_qref_share"]),
    ("R5-V-26", r"the twin had no support live because of the link at $«0.9»\,\%$ of them under both conditions, and the video "
                r"showed a picture older than $1$~s at $«0.1»$--$«0.2»\,\%$ (aligned trace) and $«0.8»$--$«1.1»\,\%$ "
                r"(range-dependent GE), against $«2.4»$ and $«2.3»$--$«2.9»\,\%$ under the stationary GE",
     ["v5chs_Ctrace_twin", "v5chs_Ctrace_h264_500_video", "v5chs_Ctrace_h265_500_video", "v5chs_CGEd_h264_500_video",
      "v5chs_CGEd_h265_500_video", "v5chs_Ccal_twin", "v5chs_Ccal_h264_500_video", "v5chs_Ccal_h265_500_video"]),
    ("R5-V-27", r"The video froze on $«2.6»$--$«3.8»\,\%$ of the frames instead of $«5.3»$--$«6.2»\,\%$.",
     ["v5fr_Ctrace_h264_500", "v5fr_Ctrace_h265_500", "v5fr_Ccal_h264_500", "v5fr_Ccal_h265_500"]),
    ("R5-V-28", r"left H.264 almost without freezing ($«0.04»\,\%$), H.265 freezing on $«2.3»\,\%$ of the frames and "
                r"link-caused staleness below $«0.05|0.02»\,\%$",
     ["v5fr_Ccell_contig_h264_500", "v5fr_Ccell_contig_h265_500", "v5chs_contig_max"]),
    ("R5-V-29", r"(validation $R^2 = «0.10»$), and the difference stayed between $«-0.8»$ and $+«3.5»$ points ($2.5$th--$97.5$th "
                r"percentile; median $+«0.9»$)",
     ["v5doe_d265_valR2", "v5doe_d265_p2.5", "v5doe_d265_p97.5", "v5doe_d265_median"]),
    ("R5-V-30", r"the difference ranged from $«-1.6»$ to $+«8.6»$ points (median $+«6.6»$) and was positive in $«97»\,\%$ of the "
                r"runs, with the nominal geometry at the $«4.5»$th percentile",
     ["v5doe_d264_p2.5", "v5doe_d264_p97.5", "v5doe_d264_median", "v5doe_d264_pos_pct", "v5doe_d264_nominal_quantile_pct"]),
    ("R5-V-31", r"($2.5$th--$97.5$th percentile $+«3.6»$ to $+«8.2»$ points)", ["v5doe_d264r3_p2.5", "v5doe_d264r3_p97.5"]),
    ("R5-V-32", r"($+«7.3»$ points, [$+«0.3»$, $+«20.8»$]; \supp{Table~\ref{S-tab:tile13}})",
     ["v5t13_r3w0_h264_point", "v5t13_r3w0_h264_hier_lo95", "v5t13_r3w0_h264_hier_hi95"]),
    ("R5-V-33", r"On the four secondary clips the matched differences were $+«1.5»$ and $«-0.2»$ points.",
     ["v4sec_Ccal_h264_500_BW1", "v4sec_Ccal_h265_500_BW1"]),
    ("R5-V-34", r"the $500$~kbps streams froze on $«5.7»$--$«6.7»\,\%$ of the frames on the C2 stress link",
     ["vid_frozen_Ccal_min", "vid_frozen_Ccal_max"]),
    ("R4-V-23", r"froze on $«2.5»\,\%$ of the frames: the HEVC decoder", ["vid_frozen_Ccell_h265"]),
    ("R4-V-24", r"stayed $«10.6»$--$«14.6»$ points below plain H.264", ["prot_gap_all_min", "prot_gap_all_max"]),
    ("R5-V-35", r"on the $12$ geometry-selected clips ($«1{,}902»$ instant--support pairs in the reference frustum", ["v4_pairs"]),
    # ---------------------------------------------------------------- policies
    ("R5-P-00", r"The detection probability per in-view tick after discovery is $«0.67»$.",
     [_TW + "t_twinB_meta_main.json#/P_D_global_blind"]),
    ("R5-P-01", r"in $«83.3»\,\%$ of the post-discovery in-frustum support--ticks without loss and on the LTE trace, "
                r"$«83.2»\,\%$ on the aligned C2 trace and $«80.3»\,\%$ on the C2 stress link (between passes [$«74.9»$, "
                r"$«87.8»$]). It varies more across flights than across links: $«86.0»\,\%$ in M\_20\_1RR, $«57.1»\,\%$ in "
                r"M\_20\_1R and $«79.1»\,\%$ in M\_1\_LiDAR+RGB.",
     ["live_post_C0", "v5ct_Ctrace_live", "live_post_Ccal", "pass_EpiR1_live_F_post_lo", "pass_EpiR1_live_F_post_hi",
      "live_post_flight_rr", "live_post_flight_r", "live_post_flight_m1"]),
    ("R5-P-02", r"The three-state rule leaves $«3.98»\,\%$ of $U_F$ stale without a warning, only $«0.04»\,\%$ because of the "
                r"link: the ground frustum is evaluated on the track position, which lies $«11»$--$«18»$~m",
     ["par_Ccal_EpiR1_UNW_all", "par_Ccal_EpiR1_UNW_loss", "assigned_dist_min", "assigned_dist_max"]),
    ("R5-P-03", r"It warns $«99.1»\,\%$ of the link-caused silences, as expected, and its nuisance warnings cover $«6.4»\,\%$",
     ["par_Ccal_EpiR1_warned", "par_Ccal_EpiR1_NUIS_F"]),
    ("R5-P-04", r"but shows $«12.3»\,\%$ of $U_F$ as live while stale; $«1.87»\,\%$ is caused by the link",
     ["par_Ccal_HoldLast_UNW_all", "par_Ccal_HoldLast_UNW_loss"]),
    ("R5-P-05", r"The existence filter leaves $«5.5»\,\%$ of $U_F$ unwarned, warns on $«1.6»\,\%$ in view and on $«4.1»\,\%$ "
                r"of $U_O$, and deletes $«8.0»\,\%$ of the support--ticks of supports that still exist. It warns only $«8.7»\,\%$",
     ["par_Ccal_Bernoulli_UNW_all", "par_Ccal_Bernoulli_NUIS_F", "par_Ccal_Bernoulli_OOFA", "par_Ccal_Bernoulli_DEL",
      "par_Ccal_Bernoulli_warned"]),
    ("R4-P-06", r"deletions fall from $«27.8»$ to $«3.9»\,\%$ and out-of-view alarms rise from $«0.4»$ to $«29.8»\,\%$",
     ["par_Ccal_AoI2_DEL", "par_Ccal_AoI30_DEL", "par_Ccal_AoI2_OOFA", "par_Ccal_AoI30_OOFA"]),
    ("R5-P-07", r"Epistemic-PD removes $«0.24»$ points of nuisance warnings and adds $«0.24»$ points of unwarned staleness.",
     ["epipd_nuis_removed", "crn_epipd_unw"]),
    ("R5-P-08", r"($+«1.51»$ points, between passes [$«0.14»$, $«2.87»$]), and the $30$~s timeout raised more out-of-view alarms "
                r"than the filter ($+«25.7»$ points). The first is driven by the link and disappears when the outages keep their "
                r"positions ($«-0.34»$ points, [$«-1.71»$, $«1.07»$], on the aligned trace): the link-caused unwarned staleness "
                r"of hold-last falls from $«1.87»\,\%$ to $«0.08»\,\%$",
     ["v5co_Ccal_bern_rule_diff_pp", "v5co_Ccal_bern_rule_pass_lo", "v5co_Ccal_bern_rule_pass_hi", "v5co_Ccal_aoi30_bern",
      "v5co_Ctrace_bern_rule_diff_pp", "v5co_Ctrace_bern_rule_pass_lo", "v5co_Ctrace_bern_rule_pass_hi",
      "v5ct_Ccal_hold_unwloss", "v5ct_Ctrace_hold_unwloss"]),
    ("R5-P-09", r"the rule's unwarned staleness ranged from $«0.4»$ to $«5.1»\,\%$ of $U_F$ (median $«2.3»$; nominal $«4.0»$), "
                r"driven by the Corridor~B synchronization offset ($«30»\,\%$ of the explained variance) and by the margins of "
                r"the ground ($«21»\,\%$) and reference ($«20»\,\%$) frusta",
     ["v5doe_unw_p2.5", "v5doe_unw_p97.5", "v5doe_unw_median", "v5doe_unw_nominal", "v5doe_unw_share_dtB",
      "v5doe_unw_share_dgs", "v5doe_unw_share_dref"]),
    ("R5-P-10", r"Nuisance warnings ($«4.9»$--$«19.3»\,\%$), the phantom share of the displayed proxy time ($«42»$--$«77»\,\%$), "
                r"hold-last's unwarned staleness and live confirmation depended mostly on the scoring gate "
                r"($«54|1»$--$«72»\,\%$ of the explained variance)",
     ["v5doe_nuis_p2.5", "v5doe_nuis_p97.5", "v5doe_ph_p2.5", "v5doe_ph_p97.5", "v5doe_rsc_share_min", "v5doe_rsc_share_max"]),
    ("R5-P-11", r"hold-last wins above the break-even $a^\ast = «1.14»$ (between passes [$«1.03»$, $«1.57»$]), and Epistemic-PD "
                r"in the narrow window below it ($«0.99» < a < «1.14»$)",
     ["t5b_rule_hl", "t5b_rule_hl_lo", "t5b_rule_hl_hi", "t5b_pd_rule", "t5b_pd_hl"]),
    ("R5-P-12", r"ranging from $«0.58»$ to $«1.24»$ over the geometric uncertainty (median $«0.81»$) and falling to $«0.94»$ on "
                r"the aligned trace and $«0.93»$ on the LTE trace",
     ["v5doe_astar_p2.5", "v5doe_astar_p97.5", "v5doe_astar_median", "v5ct_Ctrace_astar", "t5b_cell_rule_hl"]),
    ("R4-P-13", r"for $«875»$ proxy-seconds per run ([$«700»$, $«1{,}060»$]) and hold-last for $«1{,}211»$ ([$«910»$, "
                r"$«1{,}559»$]), against $«183»$ ([$«88»$, $«317»$]) for the existence filter and $«56»$ for the timeouts",
     ["t5ph_EpiR1", "t5ph_EpiR1_lo", "t5ph_EpiR1_hi", "t5ph_HoldLast", "t5ph_HoldLast_lo", "t5ph_HoldLast_hi",
      "t5ph_Bernoulli", "t5ph_Bernoulli_lo", "t5ph_Bernoulli_hi", "t5ph_AoI2"]),
    ("R4-P-14", r"the cheapest policy for $«0.51» < a < «5.71»$ ($«93»\,\%$ of the draws at $a = 1$)",
     ["t5ph_f05_d1_aoi30_bern", "t5ph_f05_d1_bern_aoi2", "t5p_filter_f05_d1_a1_pct"]),
    ("R4-P-20", r"They form $«20»$ phantom tracks, none within $35$~m of a surveyed support (the nearest is $«56.7»$~m away); "
                r"$«7»$ come from the flight with no support in view. Corridor~B also produces $«3»$ duplicate tracks",
     ["n_phantom", "phantom_nearest_m", "n_phantom_m201", "n_duplicate"]),
    ("R4-P-21", r"phantom tracks take $«64.0»\,\%$ of the proxy time displayed within $215$~m, duplicates $«8.8»\,\%$ and the "
                r"tracked supports $«27.3»\,\%$",
     ["cls_Ccal_EpiR1_phantom_share", "cls_Ccal_EpiR1_duplicate_share", "cls_Ccal_EpiR1_assigned_share"]),
    ("R4-P-22", r"reduces the phantom share to $«34»\,\%$ by the same deletion mechanism that removes real supports; the "
                r"persistence filter, with its different initialization, to $«38»\,\%$",
     ["cls_Ccal_Bernoulli_phantom_share", "cls_Ccal_Persistence_phantom_share"]),
    # ---------------------------------------------------------------- retirements
    ("R5-R-01", r"The same $«200»$ retirements were used for every policy and link.", ["t5r_n_events"]),
    ("R5-R-02", r"Of the $«200»$ retirements, $«36»$ happened with the support in view: in $«27»$ the aircraft only saw the rest "
                r"of that pass, and in $«9»$ it left the site and came back. Of the other $«164»$, $«36»$ were followed by a new "
                r"view and $«128»$ never came into view again (Table~\ref{tab:retire-partition}). Thus $«72»$ retirements had "
                r"some later in-view tick ($«27» + «9» + «36»$) and $«45»$ had a new view ($«9» + «36»$).",
     ["v5ret_total", "v5ret_in_view", "v5ret_rest", "v5ret_reentry", "v5ret_not_in_view", "v5ret_newview_out", "v5ret_never",
      "v5ret_later", "v5ret_rest", "v5ret_reentry", "v5ret_newview_out", "v5ret_new_view", "v5ret_reentry",
      "v5ret_newview_out"]),
    ("R4-R-02", r"Hold-last kept a retired support on screen for $«64.4»$~s on average", ["t5r_HoldLast_on_screen_total_s"]),
    ("R4-R-03", r"it showed the support with a warning for $«8.0»$~s and without one for $«56.4»$~s, $«0.5»$~s of them in view. "
                r"The existence filter reduced the time without a warning to $«22.6»$~s (pass-level difference with the rule "
                r"$«-33.8»$~s [$«-60.0»$, $«-11.8»$])",
     ["t5r_EpiR1_on_screen_warned_s", "t5r_EpiR1_fp_unwarned_s", "t5r_EpiR1_fp_unwarned_in_fov_s",
      "t5r_Bernoulli_fp_unwarned_s", "t5rp_bern_rule_unw", "t5rp_bern_rule_unw_lo", "t5rp_bern_rule_unw_hi"]),
    ("R5-R-04", r"their unwarned presence is $«0.1»$~s by construction, for every $\tau$; $\tau$ only sets how long a warned "
                r"proxy stays on screen ($«0.2»$--$«11.6»$~s) and how many supports were deleted before their retirement "
                r"($«82»\,\%$ at $\tau = 2$~s, $«32.5»\,\%$ at $30$~s)",
     ["t5r_AoI30_fp_unwarned_s", "t5r_AoI2_on_screen_warned_s", "t5r_AoI30_on_screen_warned_s", "t5r_AoI2_pre_deleted_pct",
      "t5r_AoI30_pre_deleted_pct"]),
    ("R4-R-05", r"the timeouts warned or deleted $«100»\,\%$ of the retired supports and $«100»\,\%$ of the placebos, the "
                r"existence filter $«39.2»$ and $«32.3»\,\%$, and the rule $«34.8»$ and $«31.3»\,\%$. Discrimination appears only "
                r"in view, in time: the rule warned during $«93.8»\,\%$ of the in-view time after a retirement against "
                r"$«15.2»\,\%$ for the placebo, the filter $«97.2»$ against $«12.9»\,\%$, and the timeouts $«98.6»$ against "
                r"$«19.7»\,\%$. Out of view, the timeouts flagged $«89.3»\,\%$ of the time of supports that still existed, and "
                r"the filter $«38.0»\,\%$. Among the $«45»$ retirements",
     ["t5r_AoI30_sensitivity_pct", "t5r_AoI30_false_alarm_placebo_pct", "t5r_Bernoulli_sensitivity_pct",
      "t5r_Bernoulli_false_alarm_placebo_pct", "t5r_EpiR1_sensitivity_pct", "t5r_EpiR1_false_alarm_placebo_pct",
      "t5r_EpiR1_flag_in_fov_share_retired_pct", "t5r_EpiR1_flag_in_fov_share_placebo_pct",
      "t5r_Bernoulli_flag_in_fov_share_retired_pct", "t5r_Bernoulli_flag_in_fov_share_placebo_pct",
      "t5r_AoI30_flag_in_fov_share_retired_pct", "t5r_AoI30_flag_in_fov_share_placebo_pct",
      "t5r_AoI30_flag_time_share_placebo_pct", "t5r_Bernoulli_flag_time_share_placebo_pct", "t5r_n_reviewed_new_visit_G0"]),
    ("R5-R-06", r"but it also warned $«78»$--$«86»\,\%$ of the corresponding placebos",
     ["v5ret_rule_placebo_min", "v5ret_rule_placebo_max"]),
    # ---------------------------------------------------------------- discussion, conclusions
    ("R5-D-01", r"between about $«-2|0.5»$ and $+«9|0.5»$ points in favour of the twin (median $+«6.6»$)",
     ["v5doe_d264_p2.5", "v5doe_d264_p97.5", "v5doe_d264_median"]),
    ("R5-D-02", r"suggested an advantage of up to $«5.9»$ times ($«5.2»$ times on the geometry-selected clips)",
     ["v5sh_ratio_old_h264_500", "v5sh_ratio_neutral_h264_500"]),
    ("R5-D-03", r"selecting clips on the twin's detections changed the matched result by $«1»$--$«2»$ points",
     ["v5sh7_sel_h264_500", "v5sh7_sel_h265_500"]),
    ("R5-D-04", r"With blind tracks it leaves about $«4»\,\%$ of in-view support--ticks unwarned even without loss",
     ["par_C0_EpiR1_UNW_all"]),
    ("R4-C-01", r"would have suggested an advantage of up to $«5.9»$ times", ["br_secondary_ratio_h264_500"]),
    ("R5-C-02", r"over the geometric uncertainty the twin led by a median of $«6.6»$ points. No difference in precision",
     ["v5doe_d264_median"]),
    # ---------------------------------------------------------------- supplementary material
    ("R5-S-G01", r"(medians $«6.9»$ against $«15.4»$~m; it loses in $«7»$ of $«8»$ five-second blocks, Wilcoxon $p = «0.016»$)",
     ["geo_poles_centre_median", "geo_poles_base_median", "geo_poles_blocks_worse", "geo_poles_blocks_n", "geo_poles_blocks_p"],
     _SUP),
    ("R5-S-P18", r"the rule warns at $«23.0»$~s and the support is live again at $«26.1»$~s",
     ["timeline_t_warn", "timeline_t_live_again"], _SUP),
    ("R5-S-P19", r"the rule warns at $«37.6»$~s and switches to retained when the entity leaves the ground frustum at "
                 r"$«40.2»$~s. At that switch the closed-form belief jumps from $«0.37»$ to $«0.88»$",
     ["timeline_t_warn2", "timeline_t_switch", "timeline_b_before", "timeline_b_after"], _SUP),
    ("R5-S-UE1", r"rendered at $«40.0»$~fps with no proxies and $«39.8»$~fps with $N = 100$ proxies", ["ue_fps_N0", "ue_fps_N100"],
     _SUP),
    ("R5-S-UE2", r"cost $«1.59»$~ms, about $«16»~\mu$s per proxy. The ground-side frustum test costs $«106»$~ns per call",
     ["ue_update_ms_N100", "ue_update_us_per_proxy_N100", "cpp_ns_per_call"], _SUP),
    ("R5-S-UE3", r"has a median of $«90.9»$~ms and a p95 of $«137.1»$~ms", ["lat_R1_median", "lat_R1_p95"], _SUP),
]



def main():
    flights_and_inputs(); wire(); video(); twin(); channel_and_vv(); geo()
    v4_values(); t5_values(); r4_misc_values(); v5_values()
    out = {"generated_by": "evidence_20261028/scripts/s121_claims_sources.py",
           "note": "one entry per manuscript number whose source is a CSV, a string cell, a derived quantity or "
                   "a git-ignored local_data file; JSON sources in tables/ are referenced directly by the registry",
           "inputs_sha256": dict(sorted(FILES.items())),
           "values": dict(sorted(VALUES.items()))}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {rel(OUT)}: {len(VALUES)} values from {len(FILES)} files")
    build_registry()


if __name__ == "__main__":
    main()
