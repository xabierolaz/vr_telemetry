# -*- coding: utf-8 -*-
"""S52 (runs INSIDE Unreal Editor 5.8 via -ExecCmds="py ...") - F-06: drive the rebuilt plugin against
the replay server (s50_replay_server.py) and record the per-entity, per-tick epistemic state.

Opens /Game/Papers/PipelineB/Maps/PB_EpistemicTwin_v2 (never saved) and for every run in PB_U_RUNS ("flight:scenario,..."):
  1. configures a UPorceTelemetryComponent (instance component of a host AActor spawned once in the
     editor world, never saved; it is duplicated into every Simulate session) with
     bGroundFrustum, bPiecewiseBelief, DespawnAfterS = 600 s, the flight's camera mount / terrain /
     frustum calibration (scripts/ground_calibration.json), SpawnBackend = SemanticProxy and
     EpistemicCsvPath = <OUT>/ue_<scenario>_<flight>.csv;
  2. GET /api/replay/start on the replay server (its clock starts now) and starts Simulate-In-Editor;
  3. waits until the replay is over (+1.5 s) and ends the session (EndPlay closes the CSV).
Then it stops the session and quits the editor WITHOUT saving. No frame timing is measured.
"""
import json
import os
import time
import traceback
import urllib.request

import unreal

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("PB_U_OUT", r"D:\UPNA\papers\vrih_pipeline_b\local_data\evidence_20261028\U")
os.makedirs(OUT, exist_ok=True)
SERVER = os.environ.get("PB_U_SERVER", "http://127.0.0.1:8080")
MAP = "/Game/Papers/PipelineB/Maps/PB_EpistemicTwin_v2"
RUNS = [tuple(r.split(":", 1)) for r in os.environ.get(
    "PB_U_RUNS", "M_20_1RR:authors_wire_lossless,M_20_1RR:authors_wire_GE_p15_TB1.03s_seed4242").split(",") if r]
CAL = json.load(open(os.path.join(HERE, "ground_calibration.json"), encoding="utf-8"))
LOAD_FRAMES = int(os.environ.get("PB_U_LOAD_FRAMES", "400"))
LOG = open(os.path.join(OUT, "ue_driver_log.txt"), "a", encoding="utf-8")


def log(s):
    LOG.write(time.strftime("%H:%M:%S ") + s + "\n"); LOG.flush(); unreal.log("[PB_U] " + s)


def http(path):
    with urllib.request.urlopen(SERVER + path, timeout=2.0) as r:
        return json.loads(r.read().decode("utf-8"))


def cmd(c):
    unreal.SystemLibrary.execute_console_command(None, c)


def ed():
    return unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)


def les():
    return unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)


S = {"phase": "load", "frame": 0, "run": 0, "host": None, "t_wall": time.time(), "results": [], "t_last_status": 0.0}


def set_prop(obj, name, value):
    obj.set_editor_property(name, value)


def configure(comp, fid, scen):
    c = CAL["flights"][fid]; fr = CAL["frustum"]
    csv_path = os.path.join(OUT, f"ue_{scen}_{fid}.csv")
    props = {
        "endpoint_url": SERVER + "/api/ui/data", "poll_rate_hz": 5.0, "request_timeout_s": 0.35,
        "despawn_after_s": float(CAL["plugin_DespawnAfterS_paper"]), "stale_after_s": float(CAL["tau_s"]),
        "spawn_backend": unreal.PorceTwinSpawnBackend.SEMANTIC_PROXY, "show_spawn_backend_switch_ui": False,
        "ground_frustum": True, "piecewise_belief": True,
        "camera_mount_yaw_deg": c["mount_yaw_deg"], "camera_mount_pitch_deg": c["mount_pitch_deg"],
        "camera_mount_roll_deg": c["mount_roll_deg"], "camera_v_fov_deg": fr["vfov_deg"], "camera_aspect": fr["aspect"],
        "frustum_min_range_m": fr["d_min_m"], "frustum_max_range_m": fr["d_max_m"], "frustum_margin_deg": fr["margin_deg"],
        "terrain_msl_m": c["terrain_msl"], "frustum_target_height_fraction": 0.5,
        "lambda_live": 0.08, "lambda_out_of_fov": 0.017, "lambda_in_frustum_unconfirmed": 0.37,
        "epistemic_csv_path": csv_path, "epistemic_csv_period_s": 0.0,
    }
    for k, v in props.items():
        try:
            set_prop(comp, k, v)
        except Exception as e:  # report the exact property name that failed
            log(f"set_editor_property({k}) failed: {e!r}")
            raise
    set_prop(comp, "archetype_height_m", {k: float(v) for k, v in CAL["archetype_height_m"].items()})
    return csv_path


def make_host():
    """Python cannot spawn into the PIE world or call AddComponentByClass, so a plain AActor host is spawned
    in the EDITOR world (never saved) and the component is added as an instance component through the
    SubobjectDataSubsystem; each Simulate session duplicates it with the configuration of that run."""
    host = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).spawn_actor_from_class(
        unreal.Actor, unreal.Vector(0.0, 0.0, 0.0), unreal.Rotator(0.0, 0.0, 0.0))
    host.set_actor_label("PB_U_TelemetryHost_DO_NOT_SAVE")
    sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    handles = sds.k2_gather_subobject_data_for_instance(host)
    params = unreal.AddNewSubobjectParams(parent_handle=handles[0], new_class=unreal.PorceTelemetryComponent)
    res = sds.add_new_subobject(params)
    handle = res[0] if isinstance(res, tuple) else res
    comp = unreal.SubobjectDataBlueprintFunctionLibrary.get_object(unreal.SubobjectDataBlueprintFunctionLibrary.get_data(handle))
    log(f"host {host.get_name()} component {comp.get_name()} ({comp.get_class().get_name()})")
    return host, comp


def inside_editor_frustum_test():
    """Call the compiled UFUNCTION EvaluateGroundFrustumForTest on the s51 grid (if present) and store
    the result next to it, so s51/s53 can compare the plugin DLL itself with the Python reference."""
    grid = os.path.join(OUT, "s51_grid_in.txt")
    if not os.path.exists(grid):
        return
    fn = unreal.PorceTelemetryComponent.evaluate_ground_frustum_for_test
    out = []
    with open(grid, encoding="utf-8") as f:
        for line in f:
            v = [float(x) for x in line.split()]
            out.append("1" if fn(*v) else "0")
    with open(os.path.join(OUT, "s52_grid_ue_dll_out.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    log(f"in-editor frustum test: {len(out)} cases evaluated by the plugin DLL")


def tick(dt):
    s = S
    try:
        s["frame"] += 1
        if s["phase"] == "load":
            if s["frame"] == 2:
                unreal.EditorLoadingAndSavingUtils.load_map(MAP)
                for c in ("t.MaxFPS 30", "r.VSync 0"):
                    cmd(c)
                log("map loaded: " + ed().get_editor_world().get_path_name())
            if s["frame"] == 3:
                inside_editor_frustum_test()
                s["host"], s["comp"] = make_host()
            if s["frame"] > LOAD_FRAMES:
                s["phase"] = "start_run"; s["frame"] = 0
            return
        if s["phase"] == "start_run":
            fid, scen = RUNS[s["run"]]
            s["csv"] = configure(s["comp"], fid, scen)
            # start the replay clock BEFORE the session so the first poll never sees the previous run
            s["anchor"] = http(f"/api/replay/start?flight={urllib.request.quote(fid)}&scenario={urllib.request.quote(scen)}")
            les().editor_play_simulate()
            s["phase"] = "wait_pie"; s["frame"] = 0
            return
        if s["phase"] == "wait_pie":
            if ed().get_game_world() is not None and s["frame"] > 5:
                fid, scen = RUNS[s["run"]]
                log(f"run {fid} {scen}: PIE {ed().get_game_world().get_path_name()} csv {s['csv']} anchor {json.dumps(s['anchor'])}")
                s["phase"] = "running"; s["t_run0"] = time.time(); s["t_finished"] = None
            elif s["frame"] > 3000:
                raise RuntimeError("simulate session never started")
            return
        if s["phase"] == "running":
            now = time.time()
            if now - s["t_last_status"] > 1.0:
                s["t_last_status"] = now
                st = http("/api/replay/status")
                if st.get("finished") and s["t_finished"] is None:
                    s["t_finished"] = now
            if s["t_finished"] is not None and now - s["t_finished"] > 1.5:
                les().editor_request_end_play()  # EndPlay closes the CSV
                s["phase"] = "wait_end"; s["frame"] = 0
            return
        if s["phase"] == "wait_end":
            if ed().get_game_world() is None and s["frame"] > 10:
                fid, scen = RUNS[s["run"]]
                res = {"flight_id": fid, "scenario": scen, "csv": s["csv"], "wall_s": round(time.time() - s["t_run0"], 1)}
                s["results"].append(res); log("run done " + json.dumps(res))
                s["run"] += 1
                s["phase"] = "start_run" if s["run"] < len(RUNS) else "stop"
                s["frame"] = 0
            return
        if s["phase"] == "stop":
            if s["frame"] == 5:
                unreal.get_editor_subsystem(unreal.EditorActorSubsystem).destroy_actor(s["host"])
            if s["frame"] > 30:
                finish()
            return
    except Exception:
        log("ERROR " + traceback.format_exc())
        try:
            les().editor_request_end_play()
            if s.get("host") is not None:
                unreal.get_editor_subsystem(unreal.EditorActorSubsystem).destroy_actor(s["host"])
        except Exception:
            pass
        finish()


def finish():
    S["phase"] = "done"
    info = {"map": MAP, "engine_version": unreal.SystemLibrary.get_engine_version(), "runs": S["results"],
            "requested_runs": RUNS, "wall_s": round(time.time() - S["t_wall"], 1), "saved_anything": False}
    with open(os.path.join(OUT, "ue_driver_summary.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    log("done; quitting without saving")
    unreal.unregister_slate_post_tick_callback(HANDLE)
    unreal.SystemLibrary.quit_editor()


HANDLE = unreal.register_slate_post_tick_callback(tick)
log("callback registered; runs=" + json.dumps(RUNS))
