# -*- coding: utf-8 -*-
"""Build data/ducc_lte_bank_extract.npz, the small DUCC-derived LTE trace bank that the demo replays.

Run by the authors once; the output file is committed. It is NOT needed to run the demo.

Source: the trace bank written by evidence_20261028/scripts/s99_cell_trace_channel.py ("bank" step) from the CSV
conversion of the public DUCC dataset (Purucker et al., doi:10.5281/zenodo.10148422, CC BY-NC-SA 4.0) by s96/s97.
It holds only DUCC data (airborne, observable 0.5-s rows of the LTE uplink probes of DUCC flights) and nothing of the
FuVeX flights. The extract keeps a fixed, seeded subset of the bank's stretches (all three DUCC sites), with the same
schema as the bank (t, dt, sent, lost, owl per row; 'meta' JSON with one record per stretch), so that
s99.CellTraceChannel draws from it unchanged.
Licence of the output: CC BY-NC-SA 4.0 (derived from DUCC), see data/NOTICE.md.

usage: python make_ducc_extract.py        (needs local_data/evidence_20261028/C2/cell_trace_bank.npz)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BANK = REPO / "local_data" / "evidence_20261028" / "C2" / "cell_trace_bank.npz"
OUT = HERE / "data" / "ducc_lte_bank_extract.npz"
PER_SITE = {"A": 6, "B": 4, "C": 3}
SEED = 20261029


def main():
    z = np.load(BANK, allow_pickle=False)
    meta = pd.DataFrame(json.loads(str(z["meta"])))
    rng = np.random.default_rng(SEED)
    keep = []
    for site, k in PER_SITE.items():
        idx = meta.index[(meta.site == site) & (meta.dur_s >= 300.0)].to_numpy()
        keep += sorted(rng.choice(idx, size=min(k, len(idx)), replace=False).tolist())
    arrs = {k: [] for k in ("t", "dt", "sent", "lost", "owl")}
    recs, off = [], 0
    for i in keep:
        r = meta.loc[i]
        a, b = int(r.off), int(r.off + r.n_rows)
        for k in arrs:
            arrs[k].append(z[k][a:b])
        recs.append(dict(flight=r.flight, link=r.link, site=r.site, row0=int(r.row0), n_rows=int(r.n_rows),
                         dur_s=float(r.dur_s), off=off))
        off += int(r.n_rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **{k: np.concatenate(v) for k, v in arrs.items()}, meta=pd.DataFrame(recs).to_json(orient="records"))
    m = pd.DataFrame(recs)
    print(f"{OUT.name}: {len(m)} stretches, {m.dur_s.sum():.0f} s, rows {off}, by site {m.groupby('site').dur_s.sum().round(0).to_dict()}")


if __name__ == "__main__":
    main()
