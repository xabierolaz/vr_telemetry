# -*- coding: utf-8 -*-
"""S25 - F-01 (agent V): SHA-256 manifest and software versions of every input, intermediate and output of S20-S29.

Output: tables/t_video2_manifest_sha256.csv, tables/t_video2_versions.json
"""
from __future__ import annotations

import csv
import glob
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, FLIGHTS, FLIGHTS_CFG, HEAVY, sha256  # noqa: E402
from s20_select_clips import VDIR  # noqa: E402


def main():
    rows = []

    def add(kind, p):
        p = Path(p)
        if p.exists() and p.is_file():
            rows.append({"kind": kind, "path": str(p.relative_to(EVID.parent)) if str(p).startswith(str(EVID.parent)) else str(p),
                         "bytes": p.stat().st_size, "sha256": sha256(p)})

    for fid, cfg in FLIGHTS_CFG.items():
        if fid != "M_20_1":
            add("input:video", cfg["video"]); add("input:trajectory", cfg["traj"])
    add("input:gt", FLIGHTS / "corridor_ground_truth.csv"); add("input:weights", FLIGHTS / "yoloe-26s-seg.pt")
    add("input:weights", HEAVY / "weights" / "mobileclip2_b.ts")
    add("input:dense_detector", HEAVY / "dense_candidates_5hz.json")
    add("input:channel_calibration(agent C)", EVID / "tables" / "t_channel_calibration.json")
    for f in sorted(glob.glob(str(HEAVY / "C" / "link_trace_*.csv"))):
        add("input:link_trace(agent C)", f)
    add("input:agentC_code", EVID / "scripts" / "s64_channel_traces.py"); add("input:agentC_code", EVID / "scripts" / "s69_channel_lib.py")
    for s in sorted(glob.glob(str(EVID / "scripts" / "s2[0-9]_*.py"))):
        add("code", s)
    add("intermediate", VDIR / "twin_timelines.pkl"); add("intermediate", VDIR / "twin_rollouts.jsonl")
    for f in sorted(glob.glob(str(VDIR / "*" / "*"))):
        if Path(f).suffix in (".h264", ".h265", ".mp4", ".jsonl", ".json"):
            add("intermediate", f)
    for f in sorted(glob.glob(str(EVID / "tables" / "t_video2_*"))) + sorted(glob.glob(str(EVID / "figures" / "fig_video2_*"))):
        if "manifest" not in f:
            add("output", f)
    with open(EVID / "tables" / "t_video2_manifest_sha256.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=["kind", "path", "bytes", "sha256"]); w.writeheader(); w.writerows(rows)
    sys.path.insert(0, str(HEAVY / "pylibs"))
    import av, numpy, pandas, scipy, cv2, torch, ultralytics, matplotlib  # noqa: E401
    ff = shutil.which("ffmpeg")
    ver = {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
           "opencv": cv2.__version__, "torch": torch.__version__, "ultralytics": ultralytics.__version__, "matplotlib": matplotlib.__version__,
           "pyav": av.__version__, "libavcodec(pyav)": str(av.library_versions.get("libavcodec")),
           "ffmpeg": subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0],
           "ffmpeg_config_x264_x265": [l for l in subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines() if "configuration" in l][0][:400],
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (EVID / "tables" / "t_video2_versions.json").write_text(json.dumps(ver, indent=2), encoding="utf-8")
    print(len(rows), "files hashed"); print(json.dumps(ver, indent=1))


if __name__ == "__main__":
    main()
