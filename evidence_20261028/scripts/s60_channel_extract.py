# -*- coding: utf-8 -*-
"""S60 - Extract the link counters of the 4 flight DataFlash logs (F-14, agent C).

Reads (read-only) the ArduPilot .bin logs named in reproducibility/flights/trajectory_*.meta.json and
writes, per flight, to local_data/evidence_20261028/C/:
  mav_<slug>.csv     every MAV record (all channels) with t_unix
  rad_<slug>.csv     every RAD (RADIO_STATUS) record with t_unix
  gps_<slug>.csv     GPS instance 0 (lat, lon, alt, t_unix) + distance to Home (ORGN type 1)
  events_<slug>.json MODE / EV / failsafe & GCS MSG lines, ORGN, link parameters
and tables/t_channel_link_identification.json (which link, which direction, evidence).

Usage: PY s60_channel_extract.py         (PY = porce_dynamic_tii/.venv_cuda python, pymavlink 2.4.50)
"""
from __future__ import annotations

import json
import platform
import re
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s69_channel_lib import CDIR, FLIGHTS, PAPER, TABLES, gps_to_unix, meta, sha256  # noqa: E402

from pymavlink import mavutil  # noqa: E402

PARAM_RE = re.compile(r"^(SERIAL\d_(PROTOCOL|BAUD|OPTIONS)|SR\d_.*|FS_GCS.*|FS_THR.*|FS_OPTIONS|RC_OVERRIDE_TIME|"
                      r"RC_OPTIONS|RSSI_TYPE|SYSID_.*|MAV_GCS_SYSID|BRD_SER\d_RTSCTS|LOG_BITMASK)$")
MSG_RE = re.compile(r"failsafe|GCS|radio|link|lost|RC ", re.I)
EV_NAMES = {10: "ARMED", 11: "DISARMED", 15: "AUTO_ARMED", 17: "LAND_COMPLETE_MAYBE", 18: "LAND_COMPLETE",
            28: "NOT_LANDED", 25: "SET_HOME"}


def extract(slug: str) -> dict:
    mt = meta(slug)
    binp = Path(mt["bin"])
    mlog = mavutil.mavlink_connection(str(binp), dialect="ardupilotmega")
    rows = {k: [] for k in ("MAV", "RAD", "GPS", "MODE", "EV", "MSG", "ORGN", "PARM")}
    while True:
        x = mlog.recv_match(type=list(rows))
        if x is None:
            break
        d = x.to_dict()
        t = d.pop("mavpackettype")
        if t == "PARM" and not PARAM_RE.match(d["Name"]):
            continue
        rows[t].append(d)
    gps = pd.DataFrame(rows["GPS"])
    gps = gps[(gps["I"] == 0) & (gps["Status"] >= 3) & (gps["GWk"] > 1000)].copy()
    gps["t_unix"] = gps_to_unix(gps.GWk, gps.GMS)
    # linear map TimeUS -> unix (log write time vs GPS time-of-fix)
    A = np.c_[gps.TimeUS.values / 1e6, np.ones(len(gps))]
    coef, *_ = np.linalg.lstsq(A, gps.t_unix.values, rcond=None)
    resid = gps.t_unix.values - A @ coef

    def to_unix(tus):
        return coef[0] * (np.asarray(tus, float) / 1e6) + coef[1]

    orgn = [o for o in rows["ORGN"] if o["Type"] == 1] or rows["ORGN"]
    home = orgn[0]
    lat0, lon0, alt0 = home["Lat"], home["Lng"], home["Alt"]
    R = 6371000.0
    x = np.radians(gps.Lng - lon0) * R * np.cos(np.radians(lat0))
    y = np.radians(gps.Lat - lat0) * R
    gps["dist_home_2d_m"] = np.hypot(x, y)
    gps["dist_home_3d_m"] = np.sqrt(x ** 2 + y ** 2 + (gps.Alt - alt0) ** 2)
    gps["alt_rel_home_m"] = gps.Alt - alt0
    gps[["TimeUS", "t_unix", "Lat", "Lng", "Alt", "alt_rel_home_m", "dist_home_2d_m", "dist_home_3d_m"]].to_csv(
        CDIR / f"gps_{slug}.csv", index=False)

    mav = pd.DataFrame(rows["MAV"])
    mav["t_unix"] = to_unix(mav.TimeUS)
    mav.to_csv(CDIR / f"mav_{slug}.csv", index=False)
    rad = pd.DataFrame(rows["RAD"])
    rad["t_unix"] = to_unix(rad.TimeUS)
    rad.to_csv(CDIR / f"rad_{slug}.csv", index=False)

    params = {}
    for p in rows["PARM"]:
        params[p["Name"]] = p["Value"]
    ev = [dict(TimeUS=e["TimeUS"], t_unix=float(to_unix(e["TimeUS"])), Id=e["Id"], name=EV_NAMES.get(e["Id"], "")) for e in rows["EV"]]
    modes = [dict(TimeUS=e["TimeUS"], t_unix=float(to_unix(e["TimeUS"])), ModeNum=e["ModeNum"]) for e in rows["MODE"]]
    msgs = [dict(TimeUS=e["TimeUS"], t_unix=float(to_unix(e["TimeUS"])), Message=e["Message"]) for e in rows["MSG"] if MSG_RE.search(e["Message"])]
    tk = [e for e in ev if e["Id"] == 28]
    ld = [e for e in ev if e["Id"] == 18]
    airborne = [tk[0]["t_unix"], ld[-1]["t_unix"]] if tk and ld else None

    # ---- link identification evidence -------------------------------------------------------
    chan = {}
    for c, g in mav.groupby("chan"):
        g = g.sort_values("TimeUS")
        drxp = np.diff(g.rxp.values.astype(int)) % 65536
        chan[int(c)] = dict(n_records=int(len(g)), txp_rate_hz=float(np.median(np.diff(g.txp.values.astype(int)) % 65536 / np.diff(g.TimeUS.values) * 1e6)),
                            rxp_total=int(drxp.sum()), rxp_median_per_interval=float(np.median(drxp)),
                            rxdp_max=int(g.rxdp.max()), rxdp_increments=int((np.diff(g.rxdp.values.astype(int)) != 0).sum()),
                            flags_seen=sorted(int(v) for v in g["flags"].unique()),
                            first_rx_t_unix=float(g.t_unix.values[1:][drxp > 0][0]) if (drxp > 0).any() else None,
                            record_interval_median_s=float(np.median(np.diff(g.TimeUS.values) / 1e6)))
    c1_first = chan.get(1, {}).get("first_rx_t_unix")
    rad_before = int((rad.t_unix < c1_first).sum()) if c1_first else None
    out = dict(slug=slug, flight=FLIGHTS[slug], bin=str(binp.relative_to(PAPER)), bin_sha256=sha256(binp),
               time_map=dict(slope=float(coef[0]), intercept=float(coef[1]), resid_rms_s=float(np.sqrt(np.mean(resid ** 2))),
                             first_gps_unix=float(gps.t_unix.iloc[0]), meta_log_window_unix=mt["log_window_unix"]),
               trajectory_window_unix=mt["video_window_unix"], airborne_window_unix=airborne,
               log_window_unix=[float(to_unix(mav.TimeUS.min())), float(to_unix(mav.TimeUS.max()))],
               home=dict(lat=lat0, lon=lon0, alt=alt0, source="ORGN Type 1 (Home)"),
               params=params, channels=chan, rad=dict(n=int(len(rad)), first_t_unix=float(rad.t_unix.min()),
                                                     n_before_first_chan1_rx=rad_before,
                                                     rssi_range=[int(rad.RSSI.min()), int(rad.RSSI.max())],
                                                     remrssi_range=[int(rad.RemRSSI.min()), int(rad.RemRSSI.max())],
                                                     rxerrors_total=int(rad.RxErrors.max() - rad.RxErrors.min()),
                                                     fixed_total=int(rad.Fixed.max() - rad.Fixed.min()),
                                                     txbuf_min=int(rad.TxBuf.min())),
               events=dict(EV=ev, MODE=modes, MSG=msgs))
    (CDIR / f"events_{slug}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main():
    res = {}
    for slug in FLIGHTS:
        print("extracting", slug, flush=True)
        res[slug] = extract(slug)
    # MAVLink C parser evidence (rxdp semantics): the sequence-gap counter is commented out
    hdr = Path(mavutil.__file__).parent / "generator" / "C" / "include_v2.0" / "mavlink_helpers.h"
    lines = hdr.read_text(errors="replace").splitlines()
    hits = [f"{i + 1}: {l.strip()}" for i, l in enumerate(lines) if "packet_rx_drop_count" in l]
    ident = dict(
        generated_by="s60_channel_extract.py",
        versions=dict(python=platform.python_version(), pymavlink=version("pymavlink"), numpy=np.__version__, pandas=pd.__version__),
        flights={s: {k: v for k, v in r.items() if k != "events"} for s, r in res.items()},
        mavlink_helpers_h=dict(path=str(hdr), sha256=sha256(hdr), packet_rx_drop_count_lines=hits),
        ardupilot_455_source=dict(
            log_mavlink_stats="libraries/GCS_MAVLink/GCS_Common.cpp:1932-1962 logs _channel_status.packet_rx_drop_count as rxdp",
            update_receive="GCS_Common.cpp:1783 status.packet_rx_drop_count = 0 (local copy only)",
            mav_logged_only_if="GCS_Common.cpp:1844 is_active() || is_streaming()",
            radio_status_not_active="GCS_Common.cpp:1731 RADIO/RADIO_STATUS packets do not mark a channel active",
            source_tree="porce_static_mdpi/local_data/ardupilot/local_data/ardupilot_455 (firmware in logs: ArduCopter V4.5.5)"),
    )
    (TABLES / "t_channel_link_identification.json").write_text(json.dumps(ident, indent=1, default=float))
    print("done")


if __name__ == "__main__":
    main()
