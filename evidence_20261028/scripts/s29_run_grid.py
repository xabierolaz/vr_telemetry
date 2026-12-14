# -*- coding: utf-8 -*-
"""S29 - F-01 (agent V): runs the S21 encodes and the S22 Monte Carlo grid with at most N parallel processes.

Usage (from local_data/evidence_20261028/weights):
  PY s29_run_grid.py --clips B1 A1 A2 A3 --kbps 500 --configs h264ir h264 h265 h264fec [--workers 8] [--mc 50]
Jobs are (clip, config, kbps); each job runs p in (0, 0.15, 0.30, 0.05) x T_B in s20.TB_GRID x mc rollouts
(order chosen so that the headline condition finishes first). Everything is resumable. Logs: V/logs/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s20_select_clips import TB_GRID, VDIR  # noqa: E402

PY = sys.executable
S = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True); ap.add_argument("--kbps", type=int, nargs="+", default=[500])
    ap.add_argument("--configs", nargs="+", default=["h264ir", "h264", "h265", "h264fec"])
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--mc", type=int, default=50)
    ap.add_argument("--p", type=float, nargs="+", default=[0.0, 0.15, 0.30, 0.05])
    ap.add_argument("--tb", type=float, nargs="+", default=list(TB_GRID))
    a = ap.parse_args()
    logs = VDIR / "logs"; logs.mkdir(parents=True, exist_ok=True)
    jobs = [(c, cfg, k) for k in a.kbps for c in a.clips for cfg in a.configs]
    running = []
    t0 = time.time()
    while jobs or running:
        running = [(j, pr) for j, pr in running if pr.poll() is None]
        while jobs and len(running) < a.workers:
            c, cfg, k = jobs.pop(0)
            # encode (idempotent; skipped when the files exist)
            if not (VDIR / c / f"clean_{cfg}_{k}.json").exists():
                subprocess.run([PY, str(S / "s21_encode.py"), c, str(k)], stdout=open(logs / f"s21_{c}_{k}.log", "a"), stderr=subprocess.STDOUT)
            cmd = [PY, str(S / "s22_video_mc.py"), "--clip", c, "--config", cfg, "--kbps", str(k), "--p", *map(str, a.p),
                   "--tb", *map(str, a.tb), "--mc", str(a.mc)]
            pr = subprocess.Popen(cmd, stdout=open(logs / f"s22_{c}_{cfg}_{k}.log", "a"), stderr=subprocess.STDOUT)
            running.append(((c, cfg, k), pr))
            print(f"[{time.time() - t0:6.0f} s] start {c} {cfg} {k}", flush=True)
        time.sleep(5)
    print(f"all done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
