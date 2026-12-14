# `ducc_lte_bank_extract.npz`: licence and provenance

**Licence: CC BY-NC-SA 4.0.** This file is derived from the DUCC dataset:

> Purucker, P., Reil, C., Hoess, A. *DUCC – Dataset for UAS Cellular Communications* [dataset]. Zenodo, 2023, version 1.0.0. doi:[10.5281/zenodo.10148422](https://doi.org/10.5281/zenodo.10148422). Licence CC BY-NC-SA 4.0.

The DUCC authors do not endorse this work. The file may be used for non-commercial purposes only, and derived works must be shared under the same licence. The code in this repository is under its own licence (MIT); this licence does not cover this data file.

**What it contains.** It contains 13 stretches (24,382 rows of about 0.5 s, 12,228 s in total; DUCC sites A, B and C) of the LTE uplink probe series of DUCC flights. For every row it stores the time offset, the duration, the datagrams sent and lost, and the mean one-way delay. A `meta` JSON lists the source DUCC flight, link and site of each stretch. The schema is the same as the trace bank of `evidence_20261028/scripts/s99_cell_trace_channel.py`, so `s99.CellTraceChannel` replays it unchanged.

**How it was made.** `s96` converts DUCC to CSV, `s97` loads the series, `s99` (`bank`) keeps the airborne, observable stretches of 30 s or more, and `make_ducc_extract.py` takes a seeded subset of those stretches (seed 20261029: six from site A, four from B, three from C, each at least 300 s long). The FuVeX flights contribute nothing to this file.

**Difference from the paper.** The paper's LTE condition (Ccell) draws its windows from the full bank (108 stretches). The demo draws from this subset, so its LTE losses follow the same mechanism but not exactly the same distribution.
