# -*- coding: utf-8 -*-
"""S66 - SHA-256 manifest of the inputs and outputs of the channel V&V (agent C, s60-s66).
Writes tables/t_channel_manifest_sha256.csv (does not touch MANIFEST_sha256.csv, which belongs to s11)."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s69_channel_lib as L  # noqa: E402
from pymavlink import mavutil  # noqa: E402


def main():
    rows = []
    for slug in L.FLIGHTS:
        m = L.FLIGHTS_DIR / f"trajectory_{slug}.meta.json"
        rows.append(["input", str(Path(L.meta(slug)["bin"]).relative_to(L.PAPER)), L.sha256(Path(L.meta(slug)["bin"]))])
        rows.append(["input", str(m.relative_to(L.PAPER)), L.sha256(m)])
        t = L.FLIGHTS_DIR / f"trajectory_{slug}.csv"
        rows.append(["input", str(t.relative_to(L.PAPER)), L.sha256(t)])
    hdr = Path(mavutil.__file__).parent / "generator" / "C" / "include_v2.0" / "mavlink_helpers.h"
    rows.append(["input (evidence)", str(hdr), L.sha256(hdr)])
    common = L.EVID / "scripts" / "common.py"
    rows.append(["input (imported, unmodified)", str(common.relative_to(L.PAPER)), L.sha256(common)])
    for p in sorted((L.EVID / "scripts").glob("s6[0-9]_*.py")):
        rows.append(["script", str(p.relative_to(L.PAPER)), L.sha256(p)])
    for sub, pat in ((L.TABLES, "t_channel_*"), (L.FIGS, "fig_channel_*")):
        for p in sorted(sub.glob(pat)):
            if p.name != "t_channel_manifest_sha256.csv":
                rows.append(["output", str(p.relative_to(L.PAPER)), L.sha256(p)])
    for p in sorted(L.CDIR.glob("*")):
        if p.is_file():
            rows.append(["intermediate", str(p.relative_to(L.PAPER)), L.sha256(p)])
    readme = L.EVID / "README_C_channel.md"
    if readme.exists():
        rows.append(["doc", str(readme.relative_to(L.PAPER)), L.sha256(readme)])
    with open(L.TABLES / "t_channel_manifest_sha256.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["role", "path", "sha256"])
        w.writerows(rows)
    for r in rows[:14]:
        print(r)


if __name__ == "__main__":
    main()
