# -*- coding: utf-8 -*-
"""S34 - F-32: one video-telemetry sync offset (df_sync) for the whole pipeline, twin included.

The authors' geolocation pairs video frame f with pose row f + df_sync (run_multiflight_evaluation.py
:456, :484, :592; df_sync = 30 frames = 0.51 s for M_20_1R and 90 frames = 1.54 s for M_1_LiDAR+RGB),
but their twin (run_matched_degradation_benchmark.py:698-716) evaluates the frustum on traj[idx]
with the detections of frame idx, i.e. WITHOUT the offset. S1/S2's dense feed already uses the
synced convention (frame idx - df_sync -> tick with pose row idx). Three variants, same detections,
same channel, same CRN (dense feed, channel T):
  synced          : twin frustum and reference frustum on the pose synced to the frame (S2 dense).
  unsync_twin     : the twin's ground frustum uses pose row (idx - df_sync) - the unsynced pose -
                    while the metric reference stays on the synced (true) pose: error the unsynced twin
                    makes against the truth.
  unsync_authors  : twin AND reference both on the unsynced pose (the authors' convention): what the
                    authors' pipeline would REPORT.
Only M_20_1R and M_1_LiDAR+RGB have df_sync != 0. Lossless and p = 0.15, T_B = 1.03 s.
Output: tables/t_twin2_sync_effect.csv
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402

POLS = ["EpiR1", "EpiPD", "Bernoulli", "AoI5"]
METS = ["live_F_post", "live_F_all", "warn_F_post", "UNW_all", "UNW_loss", "NUIS_F", "OOFA", "DEL", "AOII", "ep_warned_pct"]


def main():
    t0 = time.time()
    TL = C.build_timelines()
    pdp = C.pd_params(TL, "dense"); PDg = C.pd_global(TL, "dense")
    rows = []
    res = {}
    for lab, p, TB in (("C0 lossless", 0.0, 1.0), ("C1 p=0.15 T_B=1.03 s", 0.15, C.TB_L5)):
        for sync in ("synced", "unsync_twin", "unsync_authors"):
            m, _, _ = C.run_condition(TL, p, TB, {"sync": sync}, pdp, PDg, n_mc=(1 if p <= 0 else C.N_MC), alphas=(0.05,))
            res[(lab, sync)] = m
    for lab in ("C0 lossless", "C1 p=0.15 T_B=1.03 s"):
        for pol in POLS:
            for k in METS:
                base = np.asarray(res[(lab, "synced")][pol][k], float)
                row = {"condition": lab, "policy": pol, "metric": k, "synced": C.fmt_ci(base, 2)}
                for v in ("unsync_twin", "unsync_authors"):
                    x = np.asarray(res[(lab, v)][pol][k], float)
                    row[v] = C.fmt_ci(x, 2)
                    row[f"diff_{v}_minus_synced"] = C.fmt_ci(x - base, 2)
                rows.append(row)
    with (C.TABLES / "t_twin2_sync_effect.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # per-flight frustum disagreement (support-ticks within 215 m) between synced and unsynced pose
    dis = {}
    for tl in TL:
        vs = C.vis_from_geom(tl["geom"]["synced"], 4.0); vu = C.vis_from_geom(tl["geom"]["unsync"], 4.0)
        near = tl["D"] <= C.D_NEAR
        dis[tl["fid"]] = {"df_sync_frames": tl["df_sync"], "support_ticks_within_215m": int(near.sum()),
                          "frustum_disagreement_pct": round(100.0 * float((near & (vs != vu)).sum()) / max(1, int(near.sum())), 2)}
    meta = {"script": "s34_twin2_sync.py", "frustum_disagreement": dis, "versions": C.env_versions(), "runtime_s": round(time.time() - t0, 1)}
    (C.TABLES / "t_twin2_meta_sync.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(dis, indent=1))
    for r in rows:
        if r["policy"] == "EpiR1":
            print(r)


if __name__ == "__main__":
    main()
