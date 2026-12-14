# -*- coding: utf-8 -*-
"""S113 (agent R) - Video Monte Carlo under the cellular-trace condition (Ccell, Ccell_C), 500 kbps, 4 clips x 4 configs.

Both rollouts are imported, not modified; only the channel factory is substituted in-process (as s91 did):
  * s22.rollout   -> the full s22 record (frozen, stale without cue, corruption, slice loss, task recall...)
                     out: R/video/<clip>/mc_<config>_500_<cond>.jsonl
  * s95b.rollout  -> the s95b record with the supports associated with the displayed picture (common GT task, tau 3/8 deg)
                     out: R/gt/<clip>/gt_<config>_500_<cond>.jsonl
Channel of rollout (clip, mc): s110.video_channel_factory(cond) = s99.CellTraceChannel.from_realization(flight, mc, 0.0,
source) on the pose clock (the clock of s20.channel). The SAME realisation drops the RTP source and parity packets of the
video and, in s114, the twin's packets of the same window (s26.to_video_clock). Records carry p = -10 (Ccell) or -13
(Ccell_C), tb = 0, and the s99 seed in 'seed' (the s20 seed is not used).
Extra (GT task only, no new channel): cond 'Ctrace_shift' runs s95b.rollout with the ORIGINAL s20.channel at p = -2 (the
C2 trace with circular shift, s20 seeds), so that the common GT task is also available for Ctrace_shift; its s22 rows
already exist (V/<clip>/mc_<config>_500.jsonl).
Usage (from local_data/evidence_20261028/weights; PY = porce_dynamic_tii/.venv_cuda python):
  PY s113_cell_video_mc.py --launch [--workers 6] [--conds Ccell Ccell_C Ctrace_shift] [--mc 50]
  PY s113_cell_video_mc.py --clip A1 --config h264 --cond Ccell [--mc 50]      (one job; resumable)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import s22_video_mc as s22  # noqa: E402
import s95b_videoW_gt_rollouts as s95b  # noqa: E402
import s110_cell_channels as CC  # noqa: E402
from s20_select_clips import VDIR, load_clips  # noqa: E402
from s21_encode import EXT, load_stream, packetize  # noqa: E402
from common import HEAVY  # noqa: E402
import av  # noqa: E402

RDIR = HEAVY / "R"
S = Path(__file__).resolve().parent
KBPS = 500
CFGS = ("h264", "h265", "h264ir", "h264fec")
TRACE_SHIFT = (-2.0, 0.0)


def _done(path):
    done = set()
    if path.exists():
        for l in path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(l)["mc"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def run_job(clip, config, cond, n_mc):
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    rec_c = [c for c in load_clips() if c["clip"] == clip][0]
    d = VDIR / clip
    st = load_stream(d / f"{config}_{KBPS}.{EXT[config]}")
    t_frame = np.load(d / "t_frame.npy")
    fec = config == "h264fec"
    clean = json.loads((d / f"clean_{config}_{KBPS}.json").read_text())
    ref_box = json.loads((d / "ref_boxes.json").read_text())
    pk = packetize(st, t_frame, fec)
    base = {"clip": clip, "flight": rec_c["flight"], "config": config, "kbps": KBPS, "st": st, "fec": fec, "pk": pk,
            "clean_boxes": clean["boxes"], "ref_box": ref_box, "pos_set": {si for si, b in enumerate(ref_box) if b is not None},
            "cleanY": np.load(d / f"cleanY_{config}_{KBPS}.npy", mmap_mode="r")}
    geo = s95b.clip_geometry(rec_c)
    ctx_gt = dict(base, refY=None, need_set={int(si) for si in np.where(geo["V_q"].any(1))[0]}, geo=geo)
    t0 = time.time()
    if cond == "Ctrace_shift":
        p, tb = TRACE_SHIFT                      # original s20.channel (s95b's own import), no substitution
        out_g = RDIR / "gt" / clip / f"gt_{config}_{KBPS}_{cond}.jsonl"; out_g.parent.mkdir(parents=True, exist_ok=True)
        done = _done(out_g)
        with out_g.open("a", encoding="utf-8") as fo:
            for mc in range(n_mc):
                if mc in done:
                    continue
                r = s95b.rollout(ctx_gt, p, tb, mc); r["condition"] = cond
                fo.write(json.dumps(r) + "\n"); fo.flush()
        print(f"{clip} {config} {cond}: done ({time.time() - t0:.0f} s)", flush=True)
        return
    chan = CC.video_channel_factory(cond)
    s22.channel = chan                           # in-process substitution of the channel factory (s22, s95b unmodified)
    s95b.channel = chan
    code = CC.P_CODE[cond]; src = CC.SOURCES[cond]
    ctx_v = dict(base, refY=np.load(d / "refY_samp.npy", mmap_mode="r"))
    out_v = RDIR / "video" / clip / f"mc_{config}_{KBPS}_{cond}.jsonl"; out_v.parent.mkdir(parents=True, exist_ok=True)
    out_g = RDIR / "gt" / clip / f"gt_{config}_{KBPS}_{cond}.jsonl"; out_g.parent.mkdir(parents=True, exist_ok=True)
    dv, dg = _done(out_v), _done(out_g)
    with out_v.open("a", encoding="utf-8") as fv, out_g.open("a", encoding="utf-8") as fg:
        for mc in range(n_mc):
            ch = CC.cell(rec_c["flight"], mc, src)
            extra = {"condition": cond, "cell_source": src, "seed": int(ch.info["seed"]), "seed_rule": "s99.seed_of(flight, mc, source)",
                     "cell_src_flight": ch.info["src_flight"], "cell_src_link": ch.info["src_link"],
                     "cell_p_bad_time": round(float(ch.p), 6), "cell_n_bursts": len(ch.bursts())}
            if mc not in dv:
                r = s22.rollout(ctx_v, code, 0.0, mc); r.update(extra)
                fv.write(json.dumps(r) + "\n"); fv.flush()
            if mc not in dg:
                r = s95b.rollout(ctx_gt, code, 0.0, mc); r.update(extra)
                fg.write(json.dumps(r) + "\n"); fg.flush()
    print(f"{clip} {config} {cond}: done ({time.time() - t0:.0f} s)", flush=True)


def launch(a):
    logs = RDIR / "logs"; logs.mkdir(parents=True, exist_ok=True)
    clips = [c["clip"] for c in load_clips()]
    jobs = [(c, cfg, cd) for cd in a.conds for c in clips for cfg in CFGS]
    running = []; t0 = time.time()
    while jobs or running:
        running = [(j, pr) for j, pr in running if pr.poll() is None]
        while jobs and len(running) < a.workers:
            c, cfg, cd = jobs.pop(0)
            cmd = [sys.executable, str(S / "s113_cell_video_mc.py"), "--clip", c, "--config", cfg, "--cond", cd, "--mc", str(a.mc)]
            pr = subprocess.Popen(cmd, stdout=open(logs / f"s113_{c}_{cfg}_{cd}.log", "a"), stderr=subprocess.STDOUT)
            running.append(((c, cfg, cd), pr))
            print(f"[{time.time() - t0:6.0f} s] start {c} {cfg} {cd}", flush=True)
        time.sleep(5)
    print(f"all done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--conds", nargs="+", default=["Ccell", "Ccell_C", "Ctrace_shift"])
    ap.add_argument("--clip"); ap.add_argument("--config"); ap.add_argument("--cond")
    ap.add_argument("--mc", type=int, default=50)
    a = ap.parse_args()
    if a.launch:
        assert a.workers <= 7, "at most 8 processes in total for agent R (launcher + workers)"
        launch(a)
    else:
        run_job(a.clip, a.config, a.cond, a.mc)


if __name__ == "__main__":
    main()
