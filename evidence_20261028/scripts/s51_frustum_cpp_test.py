# -*- coding: utf-8 -*-
"""S51 - F-06: numerical equivalence of the C++ ground frustum (plugin header PorceGroundFrustum.h)
and the Python reference GeoProjector.frustum_visibility_3d (tools/geo_projector.py).

Grid: (a) random 6-DoF poses and points around the four flights' calibrations (mount, terrain,
archetype heights) plus random camera parameters; (b) every (pose, entity) pair the replay actually
evaluates (20 Hz pose log x the entities of the authors' wire, at the flight calibration); (c)
near-boundary cases (points placed on the frustum edge +/- 1e-6 rad and on d_min/d_max +/- 1 mm).
The C++ test binary is built with MSVC (cl /O2 /fp:precise) from s51_frustum_cpp_test.cpp and the
header copied verbatim from the plugin.
Outputs: tables/t_ue3_frustum_cpp_vs_python.csv, local_data/evidence_20261028/U/s51_*.txt
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import EVID, HEAVY, SITE, GeoProjector  # noqa: E402
import s5_ground_frustum_service as s5  # noqa: E402  (read-only reuse of the log splitter)

_GRID = SITE["s51_frustum_grid"]   # centres of the random test grid (site configuration)

OUT = HEAVY / "U"
OUT.mkdir(parents=True, exist_ok=True)
PLUGIN_HDR = Path(r"D:\Deep-AeroTwin-UE57-Test\Unreal\Plugins\PorceTelemetry\Source\PorceTelemetry\Public")
VCVARS = r"D:\Visual2022\VC\Auxiliary\Build\vcvars64.bat"
CAL = s5.CAL


def build():
    exe = OUT / "s51_frustum_cpp_test.exe"
    bat = OUT / "s51_build.bat"
    bat.write_text(f'@echo off\r\ncall "{VCVARS}" >nul\r\ncl /nologo /O2 /fp:precise /EHsc /I "{PLUGIN_HDR}" '
                   f'"{HERE / "s51_frustum_cpp_test.cpp"}" /Fe:"{exe}" /Fo:"{OUT}\\\\"\r\n', encoding="ascii")
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr); raise SystemExit("cl failed")
    return exe


def cases():
    rng = np.random.default_rng(51)
    rows = []
    fr = CAL["frustum"]
    # (a) random
    for _ in range(20000):
        fid = rng.choice(list(CAL["flights"]))
        c = CAL["flights"][fid]
        lat0, lon0 = tuple(_GRID["centre_by_flight"].get(fid, _GRID["centre_default"]))
        ulat = lat0 + rng.normal(0, 0.001); ulon = lon0 + rng.normal(0, 0.001)
        olat = ulat + rng.normal(0, 0.0012); olon = ulon + rng.normal(0, 0.0015)
        rows.append([ulat, ulon, rng.uniform(5, 120), rng.uniform(-180, 360), rng.uniform(-30, 30), rng.uniform(-30, 30),
                     olat, olon, rng.uniform(0, 30), c["mount_yaw_deg"] + rng.normal(0, 20), c["mount_pitch_deg"] + rng.normal(0, 15),
                     rng.normal(0, 5), rng.uniform(40, 110), rng.choice([fr["aspect"], 16 / 9, 1.0]), fr["d_min_m"], fr["d_max_m"],
                     rng.uniform(0, 8)])
    # (b) replayed pose x entity pairs at the flight calibration
    poses = s5.split_pose_log()
    obs = [json.loads(l) for l in s5.OBS_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    ents = {}
    for o in obs:
        for e in o["obstacles"]:
            ents.setdefault(o["flight_id"], {})[e["entity_id"]] = (e["lat"], e["lon"], e["sppa_archetype"])
    n_b = 0
    for fid, ee in ents.items():
        c = CAL["flights"][fid]
        for p in poses[fid]:
            for lat, lon, arch in ee.values():
                rows.append([p["lat"], p["lon"], p["alt_msl"] - c["terrain_msl"], p["yaw"], p["pitch"], p["roll"], lat, lon,
                             0.5 * CAL["archetype_height_m"][arch], c["mount_yaw_deg"], c["mount_pitch_deg"], c["mount_roll_deg"],
                             fr["vfov_deg"], fr["aspect"], fr["d_min_m"], fr["d_max_m"], fr["margin_deg"]])
                n_b += 1
    # (c) boundary cases: pure-yaw camera geometry, point on the az edge / range edge
    n_c = 0
    for _ in range(4000):
        (ulat, ulon), h = _GRID["boundary_point"], 40.0
        yaw = rng.uniform(0, 360)
        hf = math.degrees(2 * math.atan(math.tan(math.radians(fr["vfov_deg"] / 2)) * fr["aspect"])) / 2 + fr["margin_deg"]
        az = (hf + rng.choice([-1e-6, 1e-6])) * rng.choice([-1, 1])
        rng_m = rng.uniform(30, 200)
        # camera looks at mount yaw/pitch 0 so the optical axis is horizontal along yaw; point at same height
        bearing = math.radians(yaw + az)
        dn = rng_m * math.cos(bearing); de = rng_m * math.sin(bearing)
        olat = ulat + math.degrees(dn / 6371000.0); olon = ulon + math.degrees(de / (6371000.0 * math.cos(math.radians(ulat))))
        rows.append([ulat, ulon, h, yaw, 0.0, 0.0, olat, olon, h, 0.0, 0.0, 0.0, fr["vfov_deg"], fr["aspect"], fr["d_min_m"], fr["d_max_m"], fr["margin_deg"]])
        n_c += 1
    return np.array(rows, dtype=float), {"random": 20000, "replayed_pose_entity_pairs": n_b, "boundary": n_c}


def main():
    exe = build()
    X, parts = cases()
    fin = OUT / "s51_grid_in.txt"; fout = OUT / "s51_grid_cpp_out.txt"
    np.savetxt(fin, X, fmt="%.17g")
    r = subprocess.run([str(exe), str(fin), str(fout)], capture_output=True, text=True, check=True)
    C = np.loadtxt(fout)
    vis_py = np.zeros(len(X), bool); cam_py = np.zeros((len(X), 4))
    for i, v in enumerate(X):
        vis, basis = GeoProjector.frustum_visibility_3d(*v[:9], mount_yaw_deg=v[9], mount_pitch_deg=v[10], mount_roll_deg=v[11],
                                                        vfov_deg=v[12], aspect=v[13], d_min_m=v[14], d_max_m=v[15], margin_deg=v[16])
        vis_py[i] = vis
        # recompute camera coordinates exactly as in geo_projector (for the coordinate error)
        dn = math.radians(v[6] - v[0]) * 6371000.0
        de = math.radians(v[7] - v[1]) * 6371000.0 * math.cos(math.radians(v[0]))
        dd = v[2] - v[8]
        Rb = GeoProjector._ned_from_body(v[3], v[4], v[5])
        Rm = GeoProjector._rot_z(v[9]) @ GeoProjector._rot_y(v[10]) @ GeoProjector._rot_x(v[11])
        A = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        pc = A.T @ (Rm.T @ (Rb.T @ np.array([dn, de, dd])))
        cam_py[i] = [pc[0], pc[1], pc[2], math.sqrt(dn * dn + de * de + dd * dd)]
    vis_c = C[:, 0].astype(bool)
    err = np.abs(C[:, 1:5] - cam_py)
    bounds = [0, parts["random"], parts["random"] + parts["replayed_pose_entity_pairs"], len(X)]
    rows = []
    for name, a, b in zip(["random", "replayed_pose_entity_pairs", "boundary", ], bounds[:-1], bounds[1:]):
        rows.append({"subset": name, "n_cases": b - a, "n_visible_python": int(vis_py[a:b].sum()),
                     "n_visible_cpp": int(vis_c[a:b].sum()), "n_disagree": int((vis_py[a:b] != vis_c[a:b]).sum()),
                     "max_abs_err_cam_xyz_m": float(err[a:b, :3].max()), "max_abs_err_slant_m": float(err[a:b, 3].max())})
    rows.append({"subset": "all", "n_cases": len(X), "n_visible_python": int(vis_py.sum()), "n_visible_cpp": int(vis_c.sum()),
                 "n_disagree": int((vis_py != vis_c).sum()), "max_abs_err_cam_xyz_m": float(err[:, :3].max()),
                 "max_abs_err_slant_m": float(err[:, 3].max())})
    dll = OUT / "s52_grid_ue_dll_out.txt"  # same grid evaluated inside UE by the plugin DLL (s52)
    if dll.exists():
        vis_dll = np.loadtxt(dll).astype(bool)
        if len(vis_dll) == len(X):
            rows.append({"subset": "all_via_UE_plugin_DLL_UFUNCTION", "n_cases": len(X), "n_visible_python": int(vis_py.sum()),
                         "n_visible_cpp": int(vis_dll.sum()), "n_disagree": int((vis_py != vis_dll).sum()),
                         "max_abs_err_cam_xyz_m": "", "max_abs_err_slant_m": ""})
    with (EVID / "tables" / "t_ue3_frustum_cpp_vs_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r_ in rows:
        print(r_)
    print(r.stdout.strip())


if __name__ == "__main__":
    main()
