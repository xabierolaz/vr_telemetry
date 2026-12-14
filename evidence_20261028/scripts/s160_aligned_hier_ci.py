# -*- coding: utf-8 -*-
"""S160 - Exact hierarchical bootstrap (flight -> clip -> replicate, B=2000, s153.Engine)
for the position-preserving channel conditions computed in V5b (Ctrace aligned, CGEd range-dependent,
Ccell_contig) plus verification against published V4 Ccal and Ccell rows.
Reads local_data/evidence_20261028/{V4,V5b}/score and writes
evidence_20261028/tables/t_v5b_hier_ci.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FULL_SCRIPTS = REPO_ROOT / "evidence_20261028" / "scripts"
sys.path.insert(0, str(FULL_SCRIPTS))

import numpy as np
import pandas as pd

import s131_v4_lib as L
import s153_v5a_tables as S153
from common import HEAVY

V4_SCORE = HEAVY / "V4" / "score"
V5B_SCORE = HEAVY / "V5b" / "score"
OUT_REPO = REPO_ROOT


def decide(lo95: float, hi95: float, lo90: float, hi90: float):
    delta_star = max(abs(lo90), abs(hi90))
    if lo95 > 0.0 or hi95 < 0.0:
        return "difference detected", None
    if lo90 > -5.0 and hi90 < 5.0:
        return r"equivalent within $\pm 5$", delta_star
    if lo90 > -10.0 and hi90 < 10.0:
        return r"equivalent within $\pm 10$", delta_star
    return "no difference detected", delta_star


def main():
    cids = S153.NEUTRAL
    clips_meta = {c["clip"]: c for c in L.clips("neutral")}
    flight_of = {cid: clips_meta[cid]["flight"] for cid in cids}
    eng = S153.Engine(cids, flight_of, B=2000)

    v4 = pd.concat([pd.read_pickle(V4_SCORE / f"score_{c}.pkl") for c in cids], ignore_index=True)
    v4 = v4[
        (v4.variant == "main")
        & (v4.det == "M")
        & (v4.rate == "5Hz")
        & v4.stream.isin(["twin", "h264_500", "h265_500"])
        & v4.ident.isin(["B", "R3"])
    ]
    v5b = pd.concat([pd.read_pickle(V5B_SCORE / f"score_{c}.pkl") for c in cids], ignore_index=True)
    allr = pd.concat([v4, v5b[v5b.cond != "lossless"]], ignore_index=True)

    rows = []
    for cond in ["Ccell", "Ccell_contig", "Ctrace", "CGEd", "Ctrace_shift", "Ccal", "C1"]:
        sub_c = allr[allr.cond == cond]
        if not len(sub_c):
            continue
        for ident, mem in [("B", "W1"), ("R3", "W0")]:
            g = sub_c[(sub_c.ident == ident) & (sub_c.mem == mem)]
            ct = S153.Cube(g[g.stream == "twin"], ["pairs", "tp", "ov", "fa", "n"], cids)
            for stream in ["h264_500", "h265_500"]:
                cv = S153.Cube(g[g.stream == stream], ["pairs", "tp", "ov", "fa", "n"], cids)
                for mname in ["recall", "F1"]:
                    met = S153.MET[mname]
                    pt = eng.point(ct, met, cv)
                    bh = eng.boot(ct, met, cv, "hier")
                    bc = eng.boot(ct, met, cv, "clip")
                    lo95, hi95 = [float(x) for x in np.percentile(bh, [2.5, 97.5])]
                    lo90, hi90 = [float(x) for x in np.percentile(bh, [5.0, 95.0])]
                    clo95, chi95 = [float(x) for x in np.percentile(bc, [2.5, 97.5])]
                    dec, dstar = decide(lo95, hi95, lo90, hi90)
                    rows.append(
                        dict(
                            cond=cond,
                            ident=ident,
                            mem=mem,
                            stream=stream,
                            metric=mname,
                            diff=pt,
                            hier_lo95=lo95,
                            hier_hi95=hi95,
                            hier_lo90=lo90,
                            hier_hi90=hi90,
                            clip_lo95=clo95,
                            clip_hi95=chi95,
                            delta_star=dstar if dstar is not None else np.nan,
                            decision=dec,
                        )
                    )
    df = pd.DataFrame(rows)
    out_csv = REPO_ROOT / "evidence_20261028" / "tables" / "t_v5b_hier_ci.csv"
    df.to_csv(out_csv, index=False)

    # Print recall B/W1 summary
    print("=== RECALL B/W1 HIERARCHICAL BOOTSTRAP ===")
    r = df[(df.ident == "B") & (df.mem == "W1") & (df.metric == "recall")]
    for _, x in r.iterrows():
        ds = f"{x.delta_star:.1f}" if pd.notna(x.delta_star) else "--"
        print(
            f"{x['cond']:13s} | {x['stream']:8s} | diff={x['diff']:+5.2f} | "
            f"95%=[{x['hier_lo95']:+5.1f}, {x['hier_hi95']:+5.1f}] | "
            f"90%=[{x['hier_lo90']:+5.1f}, {x['hier_hi90']:+5.1f}] | "
            f"delta*={ds:4s} | {x['decision']}"
        )

    print("\n=== RECALL R3/W0 HIERARCHICAL BOOTSTRAP ===")
    r2 = df[(df.ident == "R3") & (df.mem == "W0") & (df.metric == "recall")]
    for _, x in r2.iterrows():
        ds = f"{x.delta_star:.1f}" if pd.notna(x.delta_star) else "--"
        print(
            f"{x['cond']:13s} | {x['stream']:8s} | diff={x['diff']:+5.2f} | "
            f"95%=[{x['hier_lo95']:+5.1f}, {x['hier_hi95']:+5.1f}] | "
            f"90%=[{x['hier_lo90']:+5.1f}, {x['hier_hi90']:+5.1f}] | "
            f"delta*={ds:4s} | {x['decision']}"
        )


if __name__ == "__main__":
    main()
