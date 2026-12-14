# -*- coding: utf-8 -*-
"""S137 (agent V4) - Track-history sensitivity of the matched task: the twin with T4's WHOLE-FLIGHT blind tracks
(stream twin_T4 of s134: tracks, roles and Hungarian of T4 over the full flight; delta = 0) against the matched twin
(window-only tracks) and against the 500 kbps video (window-only tracks: the simulated video exists only inside the
20 s clip, so a whole-flight ground-side tracker for the video could not be simulated). Mode B, memory W1.
Output: tables/t_v4_history.csv (twin_T4 minus stream, recall, channel / clip / flight intervals as in s135).
Usage: PY s137_v4_history.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s135_v4_tables as T  # noqa: E402


def main():
    rows = []
    for kind in ("neutral", "secondary"):
        D = pd.concat([pd.read_pickle(f) for f in sorted((T.L.V4 / "score").glob("score_*.pkl"))])
        D = D[D.kind == kind]
        A = T.Agg(D, 2000)
        for cond in ("lossless", "Ccal", "Ccell", "Ctrace_shift", "C1"):
            a = A.sel(stream="twin_T4", det="M", rate="5Hz", variant="main", cond=cond, ident="B", mem="W1")
            for st in ("twin", "h264_500", "h265_500"):
                d = A.diff(a, A.sel(stream=st, det="M", rate="5Hz", variant="main", cond=cond, ident="B", mem="W1"), "recall")
                if d:
                    rows.append(dict(clipset=kind, cond=cond, stream_a="twin_T4 (whole-flight tracks)", stream_b=st, metric="recall", **d))
    pd.DataFrame(rows).round(4).to_csv(T.T / "t_v4_history.csv", index=False)
    print(pd.DataFrame(rows)[["clipset", "cond", "stream_b", "A", "B", "mean", "clip_lo", "clip_hi", "clip_pos", "clip_neg"]].round(1).to_string())


if __name__ == "__main__":
    main()
