# -*- coding: utf-8 -*-
"""S93 - agent V3 (REVC-10): appendix table of the video side at 250, 500 and 1000 kbps, Ccal and C1.

Inputs (read only): the s22 rows V/{A1,A2,A3,B1}/mc_<config>_<kbps>.jsonl (the same rows that s24 aggregated into
tables/t_video2_all.csv; every combination 4 clips x 4 configs x {250, 500, 1000} x {lossless, Ccal, C1} exists,
50 MC each, checked below), tables/t_video2_encodes.csv (actual rates).
Pooling as s92 (per-replicate EW / PW, t interval over 50 replicates). Actual rate = mean over the 4 clips of the
encoded rate (bitstream bytes / 20 s; for RS-FEC source + parity).
Outputs: tables/t_videoW_rate.csv (long, every metric x weighting), tables/t_videoW_rate.tex (appendix table).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s92_videoW_means import CFG_LAB, CFGS, CLIPS, COND, T, cell, load_video, summarise  # noqa: E402

RATES = (250, 500, 1000)


def main():
    V = load_video(kbps_list=RATES)
    n = V.groupby(["clip", "config", "kbps", "p", "tb"]).mc.nunique()
    for c in CLIPS:
        for cfg in CFGS:
            for k in RATES:
                for p, tb in COND.values():
                    assert n.get((c, cfg, k, p, tb), 0) >= 50, (c, cfg, k, p, tb)
                assert n.get((c, cfg, k, 0.0, 0.0), 0) >= 1, (c, cfg, k)
    print("all 4 x 4 x 3 x {lossless, Ccal, C1} combinations present (>= 50 MC)")
    S = summarise(V, COND, RATES)
    E = pd.read_csv(T / "t_video2_encodes.csv")
    E = E[E["clip"].isin(CLIPS) & E.kbps.isin(RATES)]
    act = E.groupby(["config", "kbps"]).total_kbps_incl_parity.mean().to_dict()
    S["actual_kbps_mean4"] = [act.get((r.stream, r.kbps), np.nan) for _, r in S.iterrows()]
    S.round(4).to_csv(T / "t_videoW_rate.csv", index=False)
    L = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Video side versus target rate (appendix). Actual: mean encoded rate over the four clips (RS-FEC: source + parity). "
         r"Task as in Table~\ref{tab:video-weighted-means}: lossless and under loss, pooled over reference-positive instants (PW, four clips), "
         r"and over the two informative clips A1+B1 (PW). Frozen and stale without cue: per-instant shares, equal weight per clip. "
         r"Mean [95\,\% CI] over 50 Monte Carlo replicates. Ccal: $p=0.058$, $T_B=2.39$~s; C1: $p=0.15$, $T_B=1.03$~s.}",
         r"\label{tab:video-rate}", r"\begin{tabular}{llrccccc}", r"\toprule",
         r"Channel & Stream & kbps (actual) & Task lossless & Task PW (4 clips) & Task PW (A1+B1) & Frozen & Stale w/o cue \\", r"\midrule"]
    for cond in COND:
        for cfg in CFGS:
            for k in RATES:
                L.append(f"{cond} & {CFG_LAB[cfg]} & {k} ({act[(cfg, k)]:.0f}) & {cell(S, cond, k, cfg, 'recall_fresh_pct', 'ALL4', 'PW', 'lossless')} & "
                         f"{cell(S, cond, k, cfg, 'recall_fresh_pct', 'ALL4', 'PW')} & {cell(S, cond, k, cfg, 'recall_fresh_pct', 'A1B1', 'PW')} & "
                         f"{cell(S, cond, k, cfg, 'frozen_pct', 'ALL4', 'EW')} & {cell(S, cond, k, cfg, 'stale_new_pct', 'ALL4', 'EW')} \\\\")
            if cfg != CFGS[-1]:
                L.append(r"\addlinespace[2pt]")
        if cond == "Ccal":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (T / "t_videoW_rate.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    for cond in COND:
        for cfg in CFGS:
            print(cond, cfg, " | ".join(
                f"{k}: L {cell(S, cond, k, cfg, 'recall_fresh_pct', 'ALL4', 'PW', 'lossless')} PW {cell(S, cond, k, cfg, 'recall_fresh_pct', 'ALL4', 'PW')} "
                f"EW {cell(S, cond, k, cfg, 'recall_fresh_pct', 'ALL4', 'EW')} A1B1 {cell(S, cond, k, cfg, 'recall_fresh_pct', 'A1B1', 'PW')} "
                f"fz {cell(S, cond, k, cfg, 'frozen_pct', 'ALL4', 'EW')} st {cell(S, cond, k, cfg, 'stale_new_pct', 'ALL4', 'EW')}" for k in RATES))


if __name__ == "__main__":
    main()
