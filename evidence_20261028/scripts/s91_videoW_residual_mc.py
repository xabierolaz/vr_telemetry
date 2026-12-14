# -*- coding: utf-8 -*-
"""S91 - agent V3 (REVC-09): video Monte Carlo under Ccal + i.i.d. residual loss p_G in the Good state.

Usage (from local_data/evidence_20261028/weights; PY = porce_dynamic_tii/.venv_cuda python):
  PY s91_videoW_residual_mc.py --launch [--workers 6] [--pg 0.0056 0.02] [--mc 50]      # all clips x configs, 500 kbps
  PY s91_videoW_residual_mc.py --clip B1 --config h264fec --kbps 500 --pg 0.0056 --mc 50  # one job (worker)

The rollout is EXACTLY s22.rollout (imported, not modified): the only change is the channel object, built by
s90.make_channel(clip, flight, mc, p_G): the Ccal burst realisation of s20 (same seed as the Ccal rows of s22)
OR'ed with the i.i.d. per-packet loss of s90 (stream "video_src" for RTP source packets, "video_par" for FEC
parity packets). s22.rollout calls channel(clip, flight, p, tb, mc) and then ch.lost(pk["t"]) and
ch.lost(pk["par_t"]); the adapter below identifies the stream by object identity of the array (asserted).

Output: local_data/evidence_20261028/V3/<clip>/mc_<config>_<kbps>_pG<p_G:.4f>.jsonl (resumable), one row per
rollout = the s22 record (p, tb = Ccal; seed = s20 seed) + p_good, seed_iid, iid diagnostics:
  ge_loss_src     share of source packets lost by the GE burst part
  iid_loss_good   share of source packets in the Good state lost by the i.i.d. part (should be ~p_G)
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
from s20_select_clips import VDIR, load_clips  # noqa: E402
from s21_encode import EXT, load_stream, packetize  # noqa: E402
from s90_residual_channel import CCAL_P, CCAL_TB, P_G_LIST, make_channel, seed_iid  # noqa: E402
from common import HEAVY  # noqa: E402
import av  # noqa: E402

V3 = HEAVY / "V3"
S = Path(__file__).resolve().parent


class _Adapter:
    """Presents s90.ResidualChannel with the one-argument .lost(times) that s22.rollout expects."""

    def __init__(self, rc, pk):
        self.rc, self.pk, self.diag = rc, pk, {}

    def lost(self, times):
        if times is self.pk["t"]:
            stream = "video_src"
        elif times is self.pk["par_t"]:
            stream = "video_par"
        else:
            raise AssertionError("unexpected packet array passed to channel.lost")
        g, i = self.rc.lost_parts(times, stream)
        if stream == "video_src":
            self.diag = {"ge_loss_src": round(float(g.mean()), 4),
                         "iid_loss_good": round(float(i[~g].mean()), 5) if (~g).any() else None,
                         "iid_lost_src_n": int((i & ~g).sum())}
        return g | i


def run_job(clip, config, kbps, pgs, n_mc):
    try:
        av.logging.set_level(av.logging.PANIC)
    except Exception:
        pass
    rec_c = [c for c in load_clips() if c["clip"] == clip][0]
    d = VDIR / clip
    st = load_stream(d / f"{config}_{kbps}.{EXT[config]}")
    t_frame = np.load(d / "t_frame.npy")
    fec = config == "h264fec"
    clean = json.loads((d / f"clean_{config}_{kbps}.json").read_text())
    ref_box = json.loads((d / "ref_boxes.json").read_text())
    cy = d / f"cleanY_{config}_{kbps}.npy"
    assert cy.exists(), f"missing {cy} (run s22 first for this rate)"
    ctx = {"clip": clip, "flight": rec_c["flight"], "config": config, "kbps": kbps, "st": st, "fec": fec,
           "pk": packetize(st, t_frame, fec), "clean_boxes": clean["boxes"], "ref_box": ref_box,
           "pos_set": {si for si, b in enumerate(ref_box) if b is not None}, "refY": np.load(d / "refY_samp.npy", mmap_mode="r"),
           "cleanY": np.load(cy, mmap_mode="r")}
    od = V3 / clip; od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for pg in pgs:
        out = od / f"mc_{config}_{kbps}_pG{pg:.4f}.jsonl"
        done = set()
        if out.exists():
            for l in out.read_text(encoding="utf-8").splitlines():
                try:
                    done.add(json.loads(l)["mc"])
                except (json.JSONDecodeError, KeyError):
                    continue
        holder = {}

        def chan(clip_, flight_, p_, tb_, mc_):
            assert (round(p_, 4), round(tb_, 4)) == (CCAL_P, CCAL_TB)
            holder["a"] = _Adapter(make_channel(clip_, flight_, mc_, pg), ctx["pk"])
            return holder["a"]
        s22.channel = chan          # in-process substitution of the channel factory used by s22.rollout
        with out.open("a", encoding="utf-8") as fo:
            for mc in range(n_mc):
                if mc in done:
                    continue
                r = s22.rollout(ctx, CCAL_P, CCAL_TB, mc)
                r.update({"p_good": pg, "seed_iid": seed_iid(clip, pg, mc), "channel": "Ccal+iid(s90)", **holder["a"].diag})
                fo.write(json.dumps(r) + "\n"); fo.flush()
        print(f"{clip} {config} {kbps} pG={pg}: done ({time.time() - t0:.0f} s)", flush=True)


def launch(a):
    logs = V3 / "logs"; logs.mkdir(parents=True, exist_ok=True)
    clips = [c["clip"] for c in load_clips()]
    jobs = [(c, cfg, k, pg) for pg in a.pg for k in a.kbps for c in clips for cfg in ("h264", "h265", "h264ir", "h264fec")]
    running = []; t0 = time.time()
    while jobs or running:
        running = [(j, pr) for j, pr in running if pr.poll() is None]
        while jobs and len(running) < a.workers:
            c, cfg, k, pg = jobs.pop(0)
            cmd = [sys.executable, str(S / "s91_videoW_residual_mc.py"), "--clip", c, "--config", cfg, "--kbps", str(k),
                   "--pg", str(pg), "--mc", str(a.mc)]
            pr = subprocess.Popen(cmd, stdout=open(logs / f"s91_{c}_{cfg}_{k}_{pg:.4f}.log", "a"), stderr=subprocess.STDOUT)
            running.append(((c, cfg, k, pg), pr))
            print(f"[{time.time() - t0:6.0f} s] start {c} {cfg} {k} pG={pg}", flush=True)
        time.sleep(5)
    print(f"all done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--clip"); ap.add_argument("--config"); ap.add_argument("--kbps", type=int, nargs="+", default=[500])
    ap.add_argument("--pg", type=float, nargs="+", default=list(P_G_LIST)); ap.add_argument("--mc", type=int, default=50)
    a = ap.parse_args()
    if a.launch:
        assert a.workers <= 6, "at most 6 processes (shared machine)"
        launch(a)
    else:
        run_job(a.clip, a.config, a.kbps[0], a.pg, a.mc)


if __name__ == "__main__":
    main()
