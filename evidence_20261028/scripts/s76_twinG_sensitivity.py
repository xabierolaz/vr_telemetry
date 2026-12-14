# -*- coding: utf-8 -*-
"""S76 (agent T3) - Sensitivity (OFAT + 2^5 factorial) around Ccal on the dense_G feed.

Runs the UNMODIFIED s37_twin2_cal_sensitivity.main() (agent T2) with the s30 core pointed at the dense_G timelines of
s73 (s73.stage_core). Base point, levels, seeds and design are those of s37: p = 0.058, T_B = 2.39 s (exact values from
t_channel_calibration.json), tau_s = 1 s, margin 4 deg, k_int = 3, 50 CRN rollouts (S2 seed rule; trace 64200);
factorial on tau_s {0.6, 2}, margin {0, 8}, p and T_B at the 95 % CI ends of the calibration, and the association
factor. For dense_G the association factor reads: 'dense' = identity by reprojection (tau = 3 deg) vs 'dense_g' =
the same AND geolocation error <= r95_authors(d) (the analogue of S2's r95-gated association; P_D refitted on it).
Outputs (suffix _G, via s73.publish): tables/t_twin2_sens_ofat_cal_G.csv/.tex, t_twin2_sens_factorial_effects_cal_G.csv/.tex,
t_twin2_meta_sensitivity_cal_G.json, figures/fig_twin2_sensitivity_cal_G.pdf/.png; log in T3/stage_s76/s37.log
Usage: PY s76_twinG_sensitivity.py   (from evidence_20261028/scripts/)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s73_twinG_feed as T3F  # noqa: E402
import s37_twin2_cal_sensitivity as S37  # noqa: E402


def main():
    st = T3F.stage_core("s76")
    S37.main()
    T3F.publish(st, "s76_twinG_sensitivity.py")


if __name__ == "__main__":
    main()
