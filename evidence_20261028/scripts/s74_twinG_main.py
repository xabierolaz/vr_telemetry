# -*- coding: utf-8 -*-
"""S74 (agent T3) - Main twin outputs on the dense_G feed (G's perception chain), headline Ccal.

Runs the UNMODIFIED s36_twin2_cal_main.main() (agent T2) with the s30 core pointed at the dense_G timelines of s73
(G's GT-free dt per flight, flight-held-out mount, A4 base contact for both detectors, authors' horizon/range gate,
no geofence, identity by reprojection with tau = 3 deg; true and ground frustum with the same mount and synced pose).
Same simulator, metrics, policies, conditions and seeds as s36: Ccal (GE calibrated on the measured C2-uplink
outages, t_channel_calibration.json -> proposed_condition; S2 seed rule 77001 + 100*int(1000 p) + round(1000 T_B)),
Ctrace / Ctrace_shift (s64 TraceChannel, seeds 64100 / 64200), C0, C1, Cstress, C2, C3; 50 CRN rollouts each.
The channel realisations depend only on each flight's time window and pose send times, which are those of the dense_G
clock (pose row f + dt_G), so they are common random numbers across policies within this run, not across feeds.

Everything is written first to local_data/evidence_20261028/T3/stage_s74/ and then copied to evidence_20261028/tables
and figures with the suffix _G (s73.publish); no existing file is overwritten.
Usage: PY s74_twinG_main.py      (from evidence_20261028/scripts/)
Outputs: tables/t_twin2_{metrics_long,pareto,live_confirmation,epipd_alpha,crn_variance,output_analysis}_cal_G.*,
         t_twin2_pareto_cal_stress_G.tex, t_twin2_cal_vs_c1_G.csv, t_twin2_meta_main_cal_G.json,
         figures/fig_twin2_pareto_cal_G.pdf/.png, T3/stage_s74/{s36.log, twin2_cal_per_rollout.csv}
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s73_twinG_feed as T3F  # noqa: E402
import s36_twin2_cal_main as S36  # noqa: E402


def main():
    st = T3F.stage_core("s74")
    S36.main()
    T3F.publish(st, "s74_twinG_main.py")


if __name__ == "__main__":
    main()
