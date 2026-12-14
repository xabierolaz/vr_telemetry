# -*- coding: utf-8 -*-
"""S87 (agent T4) - Sensitivity of the blind-track twin to the video-telemetry offset dt_sync (REVD-06).

Variants (fixed before running): every flight shifted by -0.5 s and by +0.5 s; M_1_LiDAR+RGB alone shifted by -1 s and
by +1 s (its GT-free bootstrap CI is [-1.07, 1.20] s, t_geo_sync.csv). A shift of s seconds = round(s * fps) trajectory
rows added to G's dt_G of that flight (fps of the trajectory meta file, ~58.3 rows/s).
Two readings of a wrong offset are reported:
  (a) 'consistent'   : the whole chain uses dt_G + shift (geolocation, blind tracks, clock, true frustum and ground
                       frustum), i.e. what the paper would report if the true offset were dt_G + shift. Built by re-running
                       the unmodified s73 feed with the shifted calibration (s83.build_feed). Its clock differs from the
                       baseline, so the channel realisations are not common: differences carry a Welch CI.
  (b) 'misspecified' : the truth stays at dt_G (clock, true frustum, received pose and ground frustum), but the aircraft
                       geolocates every detection with the pose of row f + dt_G + shift, so the blind tracks, their
                       positions and the scoring assignment change. Same clock as the baseline: common random numbers,
                       differences paired by rollout.
Links: Ccal (50 rollouts, s84 seeds) with lossless counterfactual; lossless (C0).
Usage: PY s87_twinB_sync.py    (from evidence_20261028/scripts/)
Outputs: tables/t_twinB_sync.csv/.tex, t_twinB_meta_sync.json, T4/feed_<variant>/, T4/tracks_<variant>.pkl, T4/s87.log
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s83_twinB_core as B  # noqa: E402
from common import FLIGHT_ORDER  # noqa: E402

VARIANTS = {"all_m0.5": {f: -0.5 for f in FLIGHT_ORDER}, "all_p0.5": {f: +0.5 for f in FLIGHT_ORDER},
            "M1_m1.0": {"M_1_LiDAR+RGB": -1.0}, "M1_p1.0": {"M_1_LiDAR+RGB": +1.0}}
POLS = ["EpiR1", "EpiPD", "HoldLast", "Bernoulli", "Persistence", "AoI5"]
KEYS = ["live_F_post", "live_F_all", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "ep_loss_warned_pct"]


def misspecified(TLbase, det):
    """Baseline clock/truth/pose, tracks from detections geolocated with the shifted offset (matched by video frame)."""
    TLm = [{k: tl[k] for k in ("fid", "pids", "t", "V", "D", "pose_t", "rows", "frames", "corridor", "mount_G", "h_top_m", "geom", "feeds")}
           for tl in TLbase]
    rows = B.build_tracks(TLm, det, log=lambda *a: None)
    for tl in TLm:
        tl["_visV"] = {}
    return TLm, rows


def run(TL, cal, masks=None):
    TLs = B.support_feed_TL(TL)
    pdp = C.pd_params(TLs, "dense"); PDg = C.pd_global(TLs, "dense")
    cfg = dict(C.BASE_CFG)
    m0 = B.lossless(TL)
    masks = masks if masks is not None else C.channel_T(TL, cal["p"], cal["TB"], C.N_MC)
    sim0 = B.sim_blind(TL, m0, cfg, pdp, PDg, keep_hv=False)
    sim = B.sim_blind(TL, masks, cfg, pdp, PDg, keep_hv=False)
    acc = B.score(TL, sim, sim0, pols=POLS); acc0 = B.score(TL, sim0, sim0, pols=POLS)
    return {"Ccal": {p: B.per_rollout(acc[p]) for p in POLS}, "C0": {p: B.per_rollout(acc0[p]) for p in POLS},
            "acc": acc, "PDg": PDg, "masks": masks,
            "tracks": {k: sum(tl["role"].count(k) for tl in TL) for k in ("assigned", "duplicate", "phantom")},
            "U_F": int(acc["EpiR1"]["n_F"][0].sum())}


def main():
    log, fh = B.logger(B.T4 / "s87.log")
    t0 = time.time()
    cal = B.calibration(log)
    TL0, _ = B.load_blind("dt0", log=log)
    base = run(TL0, cal)
    log(f"baseline: tracks {base['tracks']}, U_F {base['U_F']}")
    out = {"baseline": base}
    meta_v = {}
    for v, sh in VARIANTS.items():
        shift_frames = {f: int(round(s * B.fps_of(f))) for f, s in sh.items()}
        meta_v[v] = {"shift_s": sh, "shift_frames": shift_frames}
        TLa, _ = B.load_blind(v, shift_frames=shift_frames, log=log)
        out[v + "|consistent"] = run(TLa, cal)
        _, det = B.build_feed(v, shift_frames, log=log)          # cached by s73 (no rebuild)
        TLm, _ = misspecified(TL0, det)
        out[v + "|misspecified"] = run(TLm, cal, masks=base["masks"])
        log(f"{v} {shift_frames}: consistent tracks {out[v + '|consistent']['tracks']} U_F {out[v + '|consistent']['U_F']}; "
            f"misspecified tracks {out[v + '|misspecified']['tracks']} ({time.time() - t0:.0f} s)")
    rows = []
    for key, o in out.items():
        v, mode = (key.split("|") + ["-"])[:2]
        for lab in ("Ccal", "C0"):
            for pol in POLS:
                for k in KEYS:
                    if lab == "C0" and k in ("UNW_loss", "ep_loss_warned_pct"):
                        continue
                    x = np.asarray(o[lab][pol][k], float); xb = np.asarray(base[lab][pol][k], float)
                    if k == "ep_loss_warned_pct":
                        a = o["acc"][pol]; ab = base["acc"][pol]
                        val = 100 * a["epl_w"].sum() / max(1, a["epl_n"].sum()); vb = 100 * ab["epl_w"].sum() / max(1, ab["epl_n"].sum())
                        rows.append({"variant": v, "mode": mode, "condition": lab, "policy": pol, "metric": k, "value": round(val, 2),
                                     "baseline": round(vb, 2), "diff": round(val - vb, 2), "diff_ci95": "(pooled episodes)", "ci_type": ""})
                        continue
                    xf, xbf = x[np.isfinite(x)], xb[np.isfinite(xb)]
                    if not len(xf):
                        continue
                    d = xf.mean() - xbf.mean()
                    if lab == "C0" or len(xf) < 2:
                        ci, typ = "", "deterministic"
                    elif mode == "misspecified":
                        dd = x - xb; dd = dd[np.isfinite(dd)]
                        hw = st.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / math.sqrt(len(dd)); ci, typ = f"[{d - hw:.3f}, {d + hw:.3f}]", "paired (CRN)"
                    else:
                        va, vb_ = xf.var(ddof=1) / len(xf), xbf.var(ddof=1) / len(xbf); se = math.sqrt(va + vb_)
                        df = se ** 4 / (va ** 2 / (len(xf) - 1) + vb_ ** 2 / (len(xbf) - 1)) if se > 0 else 1
                        hw = st.t.ppf(0.975, df) * se if se > 0 else 0.0; ci, typ = f"[{d - hw:.3f}, {d + hw:.3f}]", "Welch"
                    rows.append({"variant": v, "mode": mode, "condition": lab, "policy": pol, "metric": k, "value": round(float(xf.mean()), 3),
                                 "baseline": round(float(xbf.mean()), 3), "diff": round(float(d), 3), "diff_ci95": ci, "ci_type": typ})
    with (B.TABLES / "t_twinB_sync.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    trk = [{"variant": k.split("|")[0], "mode": (k.split("|") + ["-"])[1], **o["tracks"], "U_F": o["U_F"], "P_D_global": round(o["PDg"], 3)} for k, o in out.items()]
    with (B.TABLES / "t_twinB_sync_tracks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trk[0])); w.writeheader(); w.writerows(trk)
    # compact tex: Ccal, key metrics, value (difference to baseline)
    sel = [("EpiR1", "live_F_post"), ("EpiR1", "UNW_all"), ("EpiR1", "NUIS_F"), ("EpiPD", "UNW_all"), ("EpiPD", "NUIS_F"),
           ("HoldLast", "UNW_all"), ("Bernoulli", "OOFA"), ("Bernoulli", "DEL"), ("Persistence", "OOFA"), ("Persistence", "DEL")]
    MLAB = {"live_F_post": "Live after disc.", "UNW_all": "UNW", "NUIS_F": "NUIS", "OOFA": "OOFA", "DEL": "DEL"}
    L = [r"% generated by evidence_20261028/scripts/s87_twinB_sync.py (Ccal, blind track identity; value and difference to the dt_G baseline)",
         r"\begin{tabular}{@{}ll" + "r" * 9 + r"@{}}", r"\toprule",
         r" & & & \multicolumn{4}{c}{Consistent chain} & \multicolumn{4}{c}{Misspecified offset} \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
         r"Policy & Measure & Baseline & all $-0.5$\,s & all $+0.5$\,s & B $-1$\,s & B $+1$\,s & all $-0.5$\,s & all $+0.5$\,s & B $-1$\,s & B $+1$\,s \\", r"\midrule"]
    for pol, k in sel:
        b = next(r for r in rows if r["variant"] == "baseline" and r["condition"] == "Ccal" and r["policy"] == pol and r["metric"] == k)
        cells = []
        for mode in ("consistent", "misspecified"):
            for v in VARIANTS:
                r = next(x for x in rows if x["variant"] == v and x["mode"] == mode and x["condition"] == "Ccal" and x["policy"] == pol and x["metric"] == k)
                cells.append(f"{r['value']:.1f} ({r['diff']:+.1f})")
        L.append(f"{C.POL_LABEL[pol]} & {MLAB[k]} & {b['value']:.1f} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (B.TABLES / "t_twinB_sync.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = {"script": "s87_twinB_sync.py", "agent": "T4", "variants": meta_v, "calibration": cal,
            "inputs_sha256": {"T4/tracks_dt0.pkl": B.sha(B.T4 / "tracks_dt0.pkl")} | {f"T4/feed_{v}/dense_G_detections.csv": B.sha(B.T4 / f"feed_{v}" / "dense_G_detections.csv") for v in VARIANTS},
            "versions": C.env_versions(), "runtime_s": round(time.time() - t0, 1)}
    (B.TABLES / "t_twinB_meta_sync.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log("done", meta["runtime_s"], "s")
    fh.close()


if __name__ == "__main__":
    main()
