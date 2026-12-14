# -*- coding: utf-8 -*-
"""S38 - Modelled packet-to-viewport latency in the headline conditions Ccal and Ctrace_shift (agent T2, F-08).

Same terms as s35 (no new measurement; inference is NOT re-measured here because the machine is shared with
other agents - the orchestrator will measure it later and can feed it with --tinf-json):
  t_inf  : authors' 200 YOLOE-26s-seg timings (cached_video_results_v4.json; 640 px; PC of unrecorded hardware;
           not onboard). Optional extra variant from --tinf-json FILE (a JSON list of ms, or s35's
           inference_cpu.json format {"times_ms": {"imgsz640": [...], "imgsz1280": [...]}, "valid": true}).
  t_ser  : json.dumps of every logged obstacle datagram, median of 200 repetitions (re-timed here as in s35;
           it is 0.007 ms and immaterial to the totals).
  t_tx   : Lognormal(ln 12 ms, 0.30)   - declared assumption (authors).
  t_poll : Uniform(0, 100 ms)          - declared assumption (authors).
  t_ue   : 0.2774 ms, N=10 proxies, UE 5.8 (tables/t_ue58_frame_time_measured.csv); '+frame' adds U(0, FT) + FT.
Samples: one per delivered detection datagram of the dense feed (real detector), 50 CRN rollouts per condition;
R=2 adds recovered copies (+ k_int * 0.2057 s, k_int = 3). Conditions: C0, Ccal (calibrated GE, s31 seed),
Ctrace_shift (trace replay, seed 64200), and C1 / Cstress for comparison. Random draws: seed 38038, one
generator advanced in the listed order (C1 here therefore differs from s35 only by Monte Carlo noise).
Per-rollout median and p95 give a t-CI over rollouts; pooled quantiles are also reported.
Usage: PY s38_twin2_cal_latency.py [--tinf-json FILE]    (from evidence_20261028/scripts/)
Outputs: tables/t_twin2_latency_modelled_cal.csv/.tex, t_twin2_meta_latency_cal.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s30_twin2_core as C  # noqa: E402
import s31_twin2_main as S31  # noqa: E402
from common import REPRO, sha256  # noqa: E402

SEED = 38038
K_INT = 3


def ser_times():
    bench = REPRO / "degradation_benchmark"
    name = "unstripped_lean_wire_packets.jsonl"
    pk = [json.loads(l) for l in (bench / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    per = []
    for p in pk:
        t0 = time.perf_counter_ns()
        for _ in range(200):
            json.dumps(p).encode("utf-8")
        per.append((time.perf_counter_ns() - t0) / 200 / 1e6)
    return np.asarray(per), sha256(bench / name)


def counts(TL, masks):
    """Per rollout: delivered first copies n1 and recovered R=2 copies n2 of dense detections."""
    out = []
    for m in masks:
        n1 = n2 = 0
        for tl in TL:
            F = tl["feeds"]["dense"]; c1, c2, _ = m[tl["fid"]]
            n1 += int((F & ~c1[:, None]).sum())
            n2 += int(((c1[:-K_INT] & ~c2[K_INT:])[:, None] & F[:-K_INT]).sum())
        out.append((n1, n2))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tinf-json", default=None)
    args = ap.parse_args()
    t_start = time.time()
    log = print
    cal = S31.load_calibration(SimpleNamespace(calib=None), log)
    authors_inf = np.asarray(json.loads((REPRO / "degradation_benchmark" / "cached_video_results_v4.json").read_text(encoding="utf-8"))["infer_times_ms"], float)
    ue = {r["n_proxies"]: r for r in csv.DictReader((C.TABLES / "t_ue58_frame_time_measured.csv").open(encoding="utf-8"))}
    t_ue = float(ue["10"]["python_setter_update_ms_mean"]); FT = float(ue["10"]["csv_FrameTime_median_ms"])
    ser_ms, ser_sha = ser_times()
    variants = {"authors' terms (check)": dict(inf=authors_inf, ser=None, ue=0.0947, frame=False),
                "A: t_inf authors (640 px, unknown PC) + measured t_ser + UE N=10": dict(inf=authors_inf, ser=ser_ms, ue=t_ue, frame=False),
                "A+frame: as A plus next-frame wait and one frame": dict(inf=authors_inf, ser=ser_ms, ue=t_ue, frame=True)}
    tinf_meta = None
    if args.tinf_json:
        js = json.loads(Path(args.tinf_json).read_text(encoding="utf-8"))
        if isinstance(js, list):
            arrs = {"user": js}; tinf_meta = {"file": args.tinf_json, "sha256": sha256(Path(args.tinf_json))}
        else:
            arrs = js.get("times_ms", {}); tinf_meta = {k: v for k, v in js.items() if k != "times_ms"}
            tinf_meta.update(file=args.tinf_json, sha256=sha256(Path(args.tinf_json)))
            if not js.get("valid", True):
                arrs = {k + " [INVALID: contended machine]": v for k, v in arrs.items()}
        for k, v in arrs.items():
            variants[f"M: t_inf measured ({k}) + measured t_ser + UE N=10"] = dict(inf=np.asarray(v, float), ser=ser_ms, ue=t_ue, frame=False)
    TL = C.build_timelines()
    conds = [("C0", C.channel_T(TL, 0.0, 1.0, 1), 0.0, None),
             ("Ccal", C.channel_T(TL, cal["p"], cal["TB"], C.N_MC), cal["p"], cal["TB"]),
             ("Ctrace_shift", C.channel_trace(TL, C.N_MC, "shifted"), None, None),
             ("C1", C.channel_T(TL, 0.15, C.TB_L5, C.N_MC), 0.15, C.TB_L5),
             ("Cstress", C.channel_T(TL, cal["stress"]["p"], cal["stress"]["TB"], C.N_MC), cal["stress"]["p"], cal["stress"]["TB"])]
    rng = np.random.default_rng(SEED)
    out = []
    for lab, masks, p, TB in conds:
        cnt = counts(TL, masks)
        for vname, v in variants.items():
            def draw(n, extra=0.0):
                x = rng.choice(v["inf"], n) + rng.lognormal(np.log(12.0), 0.30, n) + rng.uniform(0.0, 100.0, n) + v["ue"] + extra
                if v["ser"] is not None:
                    x = x + rng.choice(v["ser"], n)
                if v["frame"]:
                    x = x + rng.uniform(0.0, FT, n) + FT
                return x
            per = {"R=1": [], "R=2": []}
            for n1, n2 in cnt:
                s1 = draw(n1)
                s2 = np.concatenate([s1, draw(n2, K_INT * C.DT * 1000.0)]) if n2 else s1
                per["R=1"].append(s1); per["R=2"].append(s2)
            for R in ("R=1", "R=2"):
                arrs = per[R]; pooled = np.concatenate(arrs)
                med = C.ci_mean([np.median(a) for a in arrs]); p95 = C.ci_mean([np.percentile(a, 95) for a in arrs])
                n_rec = sum(c[1] for c in cnt); n_all = sum(c[0] for c in cnt) + n_rec
                out.append({"condition": lab, "p_loss": "" if p is None else round(p, 4), "T_B_s": "" if TB is None else round(TB, 4),
                            "variant": vname, "R": R, "n_rollouts": len(arrs), "n_samples": len(pooled),
                            "share_recovered_copies_pct": round(100.0 * n_rec / max(1, n_all), 2) if R == "R=2" else 0.0,
                            "median_ms_pooled": round(float(np.median(pooled)), 1), "p95_ms_pooled": round(float(np.percentile(pooled, 95)), 1),
                            "median_ms_rollout_mean": round(med["mean"], 1), "median_ms_ci95": f"[{med['lo']:.1f}, {med['hi']:.1f}]" if med["n"] > 1 else "",
                            "p95_ms_rollout_mean": round(p95["mean"], 1), "p95_ms_ci95": f"[{p95['lo']:.1f}, {p95['hi']:.1f}]" if p95["n"] > 1 else "",
                            "min_ms": round(float(pooled.min()), 1), "max_ms": round(float(pooled.max()), 1)})
        log(lab, "done", round(time.time() - t_start, 1), "s")
    with (C.TABLES / "t_twin2_latency_modelled_cal.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    L = [r"% generated by evidence_20261028/scripts/s38_twin2_cal_latency.py", r"\begin{tabular}{@{}lllrrr@{}}", r"\toprule",
         r"Link & Terms & Copies & Median (ms) & p95 (ms) & Recovered copies (\%) \\", r"\midrule"]
    for lab in ("C0", "Ccal", "Ctrace_shift", "C1", "Cstress"):
        first = True
        for vname in [v for v in variants if not v.startswith("authors")]:
            for R in ("R=1", "R=2"):
                if lab == "C0" and R == "R=2":
                    continue
                r = [x for x in out if x["condition"] == lab and x["variant"] == vname and x["R"] == R][0]
                ci = (lambda a, b: f"{a:.1f} {b}") if lab != "C0" else (lambda a, b: f"{a:.1f}")
                L.append(f"{lab.replace('_', chr(92) + '_') if first else ''} & {vname.split(':')[0]} & {R} & "
                         f"{ci(r['median_ms_rollout_mean'], r['median_ms_ci95'])} & {ci(r['p95_ms_rollout_mean'], r['p95_ms_ci95'])} & "
                         f"{r['share_recovered_copies_pct']:.2f} \\\\")
                first = False
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    (C.TABLES / "t_twin2_latency_modelled_cal.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = {"script": "s38_twin2_cal_latency.py", "agent": "T2", "seed": SEED, "k_int": K_INT, "calibration": cal,
            "inference": "authors' 200 timings only (not re-measured: machine shared with other agents)" if tinf_meta is None else tinf_meta,
            "t_ser_source_sha256": ser_sha, "t_ser_median_ms": float(np.median(ser_ms)), "t_ue_ms": t_ue, "frame_ms": FT,
            "versions": C.env_versions(), "runtime_s": round(time.time() - t_start, 1)}
    (C.TABLES / "t_twin2_meta_latency_cal.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    for r in out:
        if not r["variant"].startswith("authors"):
            print({k: r[k] for k in ("condition", "variant", "R", "median_ms_rollout_mean", "median_ms_ci95", "p95_ms_rollout_mean",
                                     "p95_ms_ci95", "share_recovered_copies_pct")})


if __name__ == "__main__":
    main()
