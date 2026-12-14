# -*- coding: utf-8 -*-
"""S77 (agent T3) - Modelled packet-to-viewport latency on the dense_G feed (Ccal, Ctrace_shift, C0, C1, Cstress).

Runs the UNMODIFIED s38_twin2_cal_latency.main() (agent T2; same terms as s35/s38, seed 38038, inference NOT
re-measured: the authors' 200 timings, 640 px, PC of unrecorded hardware, not onboard) with the s30 core pointed at
the dense_G timelines of s73. Samples: one per delivered ASSOCIATED dense_G datagram (s38.counts uses feed 'dense').
The unassociated datagrams (phantoms, s75) have the same per-datagram latency model, so adding them would only change
the number of samples, not the distribution.
Outputs (suffix _G): tables/t_twin2_latency_modelled_cal_G.csv/.tex, t_twin2_meta_latency_cal_G.json
Usage: PY s77_twinG_latency.py [--tinf-json FILE]   (from evidence_20261028/scripts/)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s73_twinG_feed as T3F  # noqa: E402
import s38_twin2_cal_latency as S38  # noqa: E402


def main():
    st = T3F.stage_core("s77")
    S38.main()
    T3F.publish(st, "s77_twinG_latency.py")


if __name__ == "__main__":
    main()
