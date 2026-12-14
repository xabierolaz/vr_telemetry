# -*- coding: utf-8 -*-
"""S94 - agent V3 (REVC-10): clean H.265 task on clip A1 with two x265 builds (and x264 for contrast).

Arms (all clip A1, same 720p reference, same 112 reference-positive instants and reference boxes, same detector
YOLOE-26s-seg conf 0.06 / IoU >= 0.25, same decoder = s21.AUDecoder):
  ours        V/A1/h265_<R>.h265: x265 4.2+37 (build 216), ffmpeg 8.1.2, s21.enc_cmd (the encodes of the paper's video side)
  authors     reproducibility/degradation_benchmark/encoded_videos/h265_<R>kbps_4slice.h265: x265 4.0+6 (build 213),
              the earlier encoding of the same clip with the same ffmpeg arguments
  ours_ft5    our x265 build, s21.enc_cmd + "frame-threads=5" (the only encoder option, besides the build-specific
              no-frame-rc flag, that differs between the two SEI option strings) -> V3/A1/h265ft5_<R>.h265
  ours_ft5b   second encode of ours_ft5 at 500 kbps (determinism check of a frame-threaded encode)
  x264: V/A1/h264_<R>.h264 (x264 core 165 r3223) vs authors' h264_<R>kbps_4slice.h264 (core 164 r3192)
Encoder version and options are read from the user-data SEI that x264/x265 write into the bitstream.
Clean recall: hit on the losslessly decoded picture of each sampled positive instant (the s21 definition).
CI of the paired difference: moving-block bootstrap over the positive instants (blocks of 10, 2000 resamples,
seed 20261028, as s24.block_boot).
Outputs: tables/t_videoW_x265.csv/.tex, tables/t_videoW_x265_versions.json; encodes in local_data/.../V3/A1/.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVID, HEAVY, sha256  # noqa: E402
from s20_select_clips import NF, VDIR  # noqa: E402
from s21_encode import AUTH_ENC, SAMP, AUDecoder, bgr_of, detect, enc_cmd, ffmpeg, hit, load_stream, psnr, y_of  # noqa: E402

T = EVID / "tables"
OUT = HEAVY / "V3" / "A1"
RATES = (100, 250, 500, 1000, 2000)


def sei_info(path):
    data = Path(path).read_bytes()[:400000]
    m = re.search(rb"(x26[45] [^\x00]{0,120}?(?:H\.26[45]|codec))", data)
    o = re.search(rb"options: ([ -~]+)", data)
    ver = m.group(1).decode("ascii", "replace") if m else None
    opts = o.group(1).decode("ascii", "replace") if o else ""
    return ver, opts


def opt_dict(s):
    d = {}
    for tok in s.split():
        k, _, v = tok.partition("=")
        d[k] = v if _ else True
    return d


def eval_stream(path, ref_box, refY, pos):
    st = load_stream(path); dec = AUDecoder(st)
    frames, ps = {}, []
    samp = set(SAMP)
    for k in range(NF):
        fr = dec.decode(k)
        assert fr is not None
        if k in samp:
            si = k // 3
            ps.append(psnr(y_of(fr), refY[si]))
            if si in pos:
                frames[si] = bgr_of(fr)
    order = sorted(frames)
    boxes = detect([frames[s] for s in order])
    hits = np.array([hit(b, ref_box[s]) for s, b in zip(order, boxes)], float)
    return {"bytes": st["raw_len"], "kbps": round(8 * st["raw_len"] / 20 / 1000, 1), "psnr_y": float(np.mean(ps)),
            "hits": hits, "recall": 100 * float(hits.mean()), "sha256": sha256(path)}


def block_boot_diff(a, b, block=10, n=2000, seed=20261028):
    d = np.asarray(a, float) - np.asarray(b, float)
    nb = int(np.ceil(len(d) / block)); rng = np.random.default_rng(seed)
    starts = np.arange(0, max(1, len(d) - block + 1))
    res = [d[np.concatenate([np.arange(s, min(s + block, len(d))) for s in rng.choice(starts, nb)])[:len(d)]].mean() for _ in range(n)]
    return 100 * float(np.percentile(res, 2.5)), 100 * float(np.percentile(res, 97.5))


def encode_ft5(kbps, out):
    ff, _ = ffmpeg()
    tmp = out.with_name("_tmp_" + out.name)
    cmd = enc_cmd(ff, VDIR / "A1" / "ref.mp4", "h265", kbps, tmp)
    i = cmd.index("-x265-params"); cmd[i + 1] = cmd[i + 1] + ":frame-threads=5"
    if not out.exists():          # write to a temporary name first, so an interrupted encode is never reused
        subprocess.run(cmd, capture_output=True, check=True)
        tmp.replace(out)
    return " ".join(Path(c).name if "\\" in c or "/" in c else c for c in cmd)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = VDIR / "A1"
    ref_box = json.loads((d / "ref_boxes.json").read_text())
    refY = np.load(d / "refY_samp.npy", mmap_mode="r")
    pos = {si for si, b in enumerate(ref_box) if b is not None}
    assert len(pos) == 112
    rows, versions = [], {}
    for k in RATES:
        arms = {"h265_ours": d / f"h265_{k}.h265", "h265_authors": AUTH_ENC / f"h265_{k}kbps_4slice.h265",
                "h265_ours_ft5": OUT / f"h265ft5_{k}.h265",
                "h264_ours": d / f"h264_{k}.h264", "h264_authors": AUTH_ENC / f"h264_{k}kbps_4slice.h264"}
        cmd_ft5 = encode_ft5(k, arms["h265_ours_ft5"])
        if k == 500:
            arms["h265_ours_ft5b"] = OUT / "h265ft5b_500.h265"
            encode_ft5(k, arms["h265_ours_ft5b"])
        res = {}
        for a, pth in arms.items():
            ver, opts = sei_info(pth)
            versions.setdefault(a, {})[k] = {"version": ver, "options": opts}
            res[a] = eval_stream(pth, ref_box, refY, pos)
            # the stored s21 clean recall must be reproduced for our own encodes
            if a in ("h265_ours", "h264_ours"):
                c = json.loads((d / f"clean_{a.split('_')[0]}_{k}.json").read_text())
                assert abs(100 * np.mean(c["hit_pos"]) - res[a]["recall"]) < 1e-9, (a, k, 100 * np.mean(c["hit_pos"]), res[a]["recall"])
        for a, r in res.items():
            codec, arm = a.split("_", 1)
            base = res[f"{codec}_authors"]
            lo, hi = block_boot_diff(r["hits"], base["hits"]) if arm != "authors" else (np.nan, np.nan)
            rows.append({"clip": "A1", "codec": codec, "arm": arm, "kbps_target": k, "encoder": versions[a][k]["version"],
                         "bytes": r["bytes"], "actual_kbps": r["kbps"], "psnr_y_vs_ref_db": round(r["psnr_y"], 2),
                         "clean_recall_pct": round(r["recall"], 1), "n_pos": int(len(r["hits"])),
                         "diff_vs_authors_pp": round(r["recall"] - base["recall"], 1) if arm != "authors" else np.nan,
                         "diff_lo": round(lo, 1), "diff_hi": round(hi, 1),
                         "identical_bitstream_vs_authors": r["sha256"] == base["sha256"], "sha256": r["sha256"]})
            print(rows[-1], flush=True)
    import pandas as pd
    D = pd.DataFrame(rows)
    D.to_csv(T / "t_videoW_x265.csv", index=False)
    # option diff between the two x265 builds (500 kbps)
    oa = opt_dict(versions["h265_authors"][500]["options"]); oo = opt_dict(versions["h265_ours"][500]["options"])
    of = opt_dict(versions["h265_ours_ft5"][500]["options"])
    diff = {kk: {"authors": oa.get(kk), "ours": oo.get(kk), "ours_ft5": of.get(kk)} for kk in sorted(set(oa) | set(oo) | set(of))
            if not (oa.get(kk) == oo.get(kk) == of.get(kk))}
    det = D[(D.arm.isin(["ours_ft5", "ours_ft5b"])) & (D.kbps_target == 500)]
    meta = {"versions_500": {a: versions[a][500]["version"] for a in versions}, "x265_option_diff_500": diff,
            "ft5_deterministic_500": bool(det.sha256.nunique() == 1), "cmd_ft5": cmd_ft5,
            "note": "options parsed from the x264/x265 user-data SEI of each bitstream"}
    (T / "t_videoW_x265_versions.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Clean (lossless) detection recall on clip A1 ($n_\mathrm{pos}=112$) for two builds of the same encoders, with the same "
         r"ffmpeg arguments, reference, boxes and detector. $\Delta$: difference to the earlier build, pp [95\,\% moving-block bootstrap CI]. "
         r"x265 4.2 + frame-threads=5 re-encodes with the thread setting recorded in the earlier bitstream.}",
         r"\label{tab:x265-build}", r"\begin{tabular}{lrccc}", r"\toprule",
         r"Encoder build & kbps & PSNR-Y (dB) & Recall (\%) & $\Delta$ (pp) \\", r"\midrule"]
    lab = {("h265", "authors"): "x265 4.0+6 (earlier)", ("h265", "ours"): "x265 4.2+37 (this study)",
           ("h265", "ours_ft5"): "x265 4.2+37, frame-threads=5", ("h264", "authors"): "x264 r3192 (earlier)", ("h264", "ours"): "x264 r3223 (this study)"}
    for codec in ("h265", "h264"):
        for k in RATES:
            for arm in (("authors", "ours", "ours_ft5") if codec == "h265" else ("authors", "ours")):
                r = D[(D.codec == codec) & (D.arm == arm) & (D.kbps_target == k)].iloc[0]
                dd = "--" if arm == "authors" else f"{r.diff_vs_authors_pp:+.1f} [{r.diff_lo:+.1f}, {r.diff_hi:+.1f}]"
                L.append(f"{lab[(codec, arm)]} & {r.actual_kbps:.0f} & {r.psnr_y_vs_ref_db:.2f} & {r.clean_recall_pct:.1f} & {dd} \\\\")
            if k != RATES[-1]:
                L.append(r"\addlinespace[1pt]")
        if codec == "h265":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (T / "t_videoW_x265.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=1)[:3000])


if __name__ == "__main__":
    main()
