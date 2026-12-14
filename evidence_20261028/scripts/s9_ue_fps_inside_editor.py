# -*- coding: utf-8 -*-
"""S9 (runs INSIDE Unreal Editor 5.8 via -ExecutePythonScript) - F-07: real frame-time measurement.

Opens /Game/Papers/PipelineB/Maps/PB_EpistemicTwin_v2, never saves it. Per frame (slate post-tick
callback) it records the engine delta time; for N in {0,1,10,50,100,200} transient
APorceSemanticProxyActor instances are spawned in the editor world, every proxy gets
SetUncertaintyRadius + SetStaleAppearance on EVERY frame (worst case; real packets arrive at 5 Hz),
the Python+C++ update cost is timed, and the CSV profiler (FrameTime, GameThread, RenderThread,
GPU) is recorded for each N. Proxies are destroyed after each N; the editor then quits WITHOUT saving.
Output: <OUT>/ue_fps_summary.json (+ CSV profiles in the project's Saved/Profiling/CSV).
"""
import json
import os
import time

import unreal

OUT = os.environ.get("PB_EVID_OUT", r"D:\UPNA\papers\vrih_pipeline_b\local_data\evidence_20261028\ue")
os.makedirs(OUT, exist_ok=True)
MAP = "/Game/Papers/PipelineB/Maps/PB_EpistemicTwin_v2"
SMOKE = os.environ.get("PB_EVID_SMOKE") == "1"
COUNTS = [1] if SMOKE else [0, 1, 10, 50, 100, 200]
WARM, REC = (30, 60) if SMOKE else (240, 600)
LOAD_FRAMES = 200 if SMOKE else 900
LOG = open(os.path.join(OUT, "ue_fps_log.txt"), "a", encoding="utf-8")


def log(s):
    LOG.write(time.strftime("%H:%M:%S ") + s + "\n"); LOG.flush(); unreal.log("[PB_EVID] " + s)


def cmd(c):
    unreal.SystemLibrary.execute_console_command(None, c)


state = {"phase": "load", "frame": 0, "i": 0, "proxies": [], "rec": [], "upd": [], "results": [], "t_wall": time.time()}


def world():
    return unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()


def spawn(n):
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    cls = unreal.load_class(None, "/Script/PorceTelemetry.PorceSemanticProxyActor")
    ps = []
    for i in range(n):
        pos = unreal.Vector(9200.0 + (i // 10) * 120.0, -10600.0 + (i % 10) * 120.0, 410.0)
        p = sub.spawn_actor_from_class(cls, pos, unreal.Rotator(0.0, 0.0, 0.0), transient=True)
        p.configure_proxy("tower" if i % 2 == 0 else "substation", 0.90, True)
        p.set_uncertainty_radius(2.3)
        ps.append(p)
    return ps


def tick(dt):
    s = state
    try:
        if s["phase"] == "load":
            s["frame"] += 1
            if s["frame"] == 2:
                unreal.EditorLoadingAndSavingUtils.load_map(MAP)
                for c in ("t.MaxFPS 0", "r.VSync 0", "r.ScreenPercentage 100", "r.Streamline.DLSSG.Enable 0", "r.Streamline.Reflex.Enable 0"):
                    cmd(c)
                cam = unreal.Vector(7850.0, -12100.0, 1450.0); tgt = unreal.Vector(9600.0, -10280.0, 880.0)
                unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).set_level_viewport_camera_info(
                    cam, unreal.MathLibrary.find_look_at_rotation(cam, tgt))
                log("map loaded: " + world().get_path_name())
            if s["frame"] > LOAD_FRAMES:  # let Cesium tiles / shaders settle
                s["phase"] = "spawn"; s["frame"] = 0
            return
        n = COUNTS[s["i"]]
        if s["phase"] == "spawn":
            t0 = time.perf_counter(); s["proxies"] = spawn(n); sp = (time.perf_counter() - t0) * 1000
            s["spawn_ms"] = sp; s["phase"] = "warm"; s["frame"] = 0; s["rec"] = []; s["upd"] = []
            log(f"N={n} spawned in {sp:.1f} ms")
            return
        # per-frame state update of every proxy (cycling through the three states)
        k = s["frame"]
        stale = (k % 3 != 0); ev = (k % 3 == 2)
        rad = 4.5 if ev else 2.3; age = 0.2 if not stale else (5.0 if ev else 8.0)
        t0 = time.perf_counter()
        for p in s["proxies"]:
            p.set_uncertainty_radius(rad)
            p.set_stale_appearance(stale, age, True, ev)
        u = (time.perf_counter() - t0) * 1000
        s["frame"] += 1
        if s["phase"] == "warm":
            if s["frame"] >= WARM:
                cmd("csvprofile start"); s["phase"] = "rec"; s["frame"] = 0
            return
        if s["phase"] == "rec":
            s["rec"].append(dt * 1000.0); s["upd"].append(u)
            if s["frame"] >= REC:
                cmd("csvprofile stop")
                ft = sorted(s["rec"]); up = sorted(s["upd"])
                res = {"n_proxies": n, "frames": len(ft), "spawn_ms": round(s["spawn_ms"], 2),
                       "frame_ms_mean": round(sum(ft) / len(ft), 3), "frame_ms_median": round(ft[len(ft) // 2], 3),
                       "frame_ms_p95": round(ft[int(0.95 * (len(ft) - 1))], 3), "frame_ms_p99": round(ft[int(0.99 * (len(ft) - 1))], 3),
                       "fps_mean": round(1000.0 * len(ft) / sum(ft), 2),
                       "update_ms_mean": round(sum(up) / len(up), 4), "update_ms_p95": round(up[int(0.95 * (len(up) - 1))], 4),
                       "update_us_per_proxy": round(1000 * (sum(up) / len(up)) / n, 2) if n else None}
                s["results"].append(res); log(json.dumps(res))
                for p in s["proxies"]:
                    p.destroy_actor()
                s["proxies"] = []
                s["i"] += 1; s["frame"] = 0
                if s["i"] >= len(COUNTS):
                    s["phase"] = "done"
                    finish()
                else:
                    s["phase"] = "spawn"
    except Exception as e:  # never leave the editor hanging
        log("ERROR " + repr(e)); s["phase"] = "done"; finish()


def finish():
    info = {"map": MAP, "engine_version": unreal.SystemLibrary.get_engine_version(),
            "rhi": unreal.SystemLibrary.get_rendering_device_name() if hasattr(unreal.SystemLibrary, "get_rendering_device_name") else None,
            "cpu": unreal.SystemLibrary.get_platform_user_name() and os.environ.get("PROCESSOR_IDENTIFIER"),
            "measured_in": "Unreal Editor level viewport (not a packaged 1080p build); t.MaxFPS 0, r.VSync 0",
            "update_pattern": "every proxy updated on every frame (worst case)", "warmup_frames": WARM, "record_frames": REC,
            "results": state["results"], "wall_s": round(time.time() - state["t_wall"], 1)}
    with open(os.path.join(OUT, "ue_fps_summary_smoke.json" if SMOKE else "ue_fps_summary.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    log("done; quitting without saving")
    unreal.unregister_slate_post_tick_callback(HANDLE)
    unreal.SystemLibrary.quit_editor()


HANDLE = unreal.register_slate_post_tick_callback(tick)
log("callback registered")
