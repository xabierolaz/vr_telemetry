# Synthetic end-to-end demo

> **The output of this demo is not a result of the paper.** The site, the flights and the detector are made up. The numbers show only that the chain runs from end to end on the package's own code. Do not compare them with the manuscript.

The flight logs, videos and surveyed supports of the study belong to FuVeX Civil S.L. and cannot be published, so no one outside the authors can rerun the study's simulations. This demo replaces those inputs with synthetic ones of the same format and the same cadence. It then runs the real analysis code of `evidence_20261028/scripts/` on them: the same functions, not re-implementations. It uses no FuVeX data.

## Run it

From a clone of the public repository (no `local_data/` needed):

```
python -m venv .venv && .venv/Scripts/activate        # or: source .venv/bin/activate
pip install -r examples/synthetic_demo/requirements.txt
python examples/synthetic_demo/run_demo.py             # add --no-video to skip the video arm
```

The video arm also needs an `ffmpeg` executable with `libx264` on `PATH`. Without one, or without PyAV, the demo skips the video arm and says why.

The whole run takes about 35 s on an AMD Ryzen 9 9950X CPU, with no GPU (Windows 11, Python 3.12.6). This was measured in a fresh virtual environment created from `requirements.txt`, in a copy of the repository with no private data. The video arm takes about 20 s of that. A slower laptop should still finish in well under 10 minutes. Options: `--seed N` (default 8), `--video-mc N` (video rollouts per lossy condition, default 8), `--no-verify`.

Outputs go to `examples/synthetic_demo/output/`. Intermediate files go to `examples/synthetic_demo/work/` (about 30 MB), which is deleted and rebuilt at every run. Neither folder is versioned. The demo writes nothing else.

| File | Content |
|---|---|
| `summary.json` | noise model, per-flight truth (true and calibrated mount and offset, altitude bias), perception and track counts, geolocation error, P_D, verification result, versions, runtime |
| `blind_tracks.csv` | the `s83` track table: role (assigned, duplicate, phantom), assigned support, position, distance to the support |
| `policies.csv` | channel condition × display policy: UNW, UNW_loss, NUIS, OOFA, DEL and live share (mean and t-based 95 % CI over the 50 rollouts of each lossy condition), and the between-pass bootstrap interval of UNW |
| `video.csv` | channel condition: realised packet loss, slice loss, frozen frames, corrupted frames, PSNR, staleness, detection recall (displayed and fresh) |

## What it runs

| Step | Synthetic (this folder) | Code of the package that runs |
|---|---|---|
| Site | `evidence_20261028/config/site_config.example.json`: two corridors in the open North Atlantic (8 distribution poles, 3 lattice towers). The demo sets `PB_SITE_CONFIG` to this file, so it never reads the private site, even on the authors' machine | `common.py` and `tools/site_config.py` (configuration loader) |
| Flights | three passes (82, 94 and 109 s) with one pose row per video frame at 58.49 Hz, like the real logs; speed 7–10 m/s, 45–70 m above ground; small oscillations in position, yaw, pitch and roll | `common.load_traj`, `s40.traj_arrays` |
| Detector | one record per 5 Hz tick (every 12th frame), in the format of `s1`. Supports in the true frustum are detected with P_D(d) = logistic(1.2 − 1.6 d/100). Of the boxes, 25 % cover only the head of the support and the others the whole support, with pixel noise. On average 0.15 false positives per tick fall anywhere on the ground. The ground calibration has errors: mount yaw and pitch (σ = 2.0° and 1.2°), video-to-pose offset (σ = 3 frames), and a per-flight bias of the logged GNSS altitude (absolute value 10–16 m) | — |
| Perception feed | — | `s73.build_timelines_G`: A4 base-contact geolocation (`s40.geolocate`), horizon and range gate, one primary observation per tick, reprojection identity, true frustum of Eq. (3) |
| Blind tracks | — | `s83.load_blind` → `s40.consolidate_tracks` (35 m online consolidation, online medoid) and `s83.hungarian_two_stage` (one-to-one Hungarian assignment within 35 m, used only for scoring) |
| Check | — | `s83.verify_against_s30`: the blind-track simulator against the `s30` simulator on the reprojection feed (the maximum difference must be 0) |
| Channels | — | physical-time Gilbert–Elliott, `common.TimeGE` through `s83.conditions` / `s30.channel_T`: C0 (lossless), Ccal (p = 0.058, T_B = 2.39 s, read from `evidence_20261028/tables/t_channel_calibration.json`) and C1 (p = 0.15, T_B = 1.03 s) |
| LTE | `data/ducc_lte_bank_extract.npz`: 13 stretches of DUCC LTE uplink traces (CC BY-NC-SA 4.0, see `data/NOTICE.md`) | `s99.CellTraceChannel` (window draw, sub-row loss slots), `s110.twin_masks` and `s110.video_channel_factory`: the twin and the video see the same realisation |
| Display policies | — | `s84.run_all` → `s83.sim_blind`: hold-last, AoI timeouts of 2, 5, 10 and 30 s, three-state rule (R = 1 and R = 2), Bernoulli existence, persistence filter, Epistemic-PD; 50 rollouts per lossy condition, with common random numbers |
| Metrics | — | `s83.score`, `s83.per_rollout`, `s83.cluster_boot`, `s30.ci_mean`, `s30.pd_params` / `pd_global` |
| Video | a 20 s, 30 fps, 720×1280 clip rendered from the true pose and mount of one flight: dark bars at the projected supports over a scrolling textured ground, written by ffmpeg | `s21.enc_cmd` (libx264, 500 kbps, 4 slices per frame, GOP 30, zerolatency), `s21.load_stream`, `s21.packetize` (RTP packets ≤ 1200 B paced over the frame interval), `s21.AUDecoder` (libavcodec through PyAV), `s22.rollout` (channel on the packet send times, slice loss, display model, frozen and stale pictures, PSNR, recall) |

## What it shows

- The public code runs from a clean clone, without `local_data/` and without the private site configuration.
- Every stage connects to the next, using the functions that produced the paper's tables. Detections go to geolocation, then to blind tracks, then to the Hungarian scoring. Packets go through the physical-time GE channel and the DUCC-derived LTE channel to every display policy and its metrics, and RTP packets of a real H.264 bitstream are decoded with losses.
- The noise model gives a geolocation error close to that of the real feed. With the default seed, the median error of the primary detections associated with a support is 19.9 m (interquartile range 14.2–27.3 m), against about 19 m in the paper. Phantom and duplicate tracks also appear, as in the study.
- The blind-track simulator reproduces the `s30` simulator exactly on the reprojection feed.
- Anyone can plug in another policy, detector model or loss trace at the same points: `s83.sim_blind`, the box records of `dense_candidates_5hz.json`, or the masks of `s30.channel_T` and `s110.twin_masks`.

## What it does not show

- **None of the paper's numbers.** The site, the flight geometry, the detector and its error model are invented. The policy ranking, effect sizes and video-versus-twin gaps of the demo say nothing about the study.
- The calibration of the C2 channel (`s60`–`s65`, from the FuVeX DataFlash logs) does not run. The demo reads its published result (p, T_B). The measured outage traces (condition Ctrace_shift) are private and are not used.
- The real detectors (YOLOE-26s-seg, the leave-one-flight-out YOLOv11n) and the Unreal Engine plugin do not run. The video arm uses a dark-bar detector written in `run_demo.py` in place of `s21.detect`. Its recall measures only whether the rendered support survives coding and loss.
- The video and the twin are not compared on matched clips, as `s130`–`s135` do: the demo has one clip and no matched scoring. The video's Ccal realisation is drawn by `s20.channel` (seeded per clip), not shared with the twin's Ccal masks. The LTE realisation is shared.
- The LTE condition draws from a 13-stretch extract of the DUCC trace bank, not from the paper's full bank of 108 stretches.

## Reproducibility of the demo itself

For a given seed, `policies.csv`, `blind_tracks.csv` and all the twin numbers in `summary.json` are bit-identical between runs and environments. The two environments checked were the authors' environment and a fresh virtual environment built from `requirements.txt`. The video encode (`s21.enc_cmd`, libx264 with `threads=4`) is not bit-identical between runs, so the video metrics can change in the second decimal place.

## Caution

With the example configuration, `common.py` points the private paths at `examples/synthetic_demo/work/`. The `main()` functions of the analysis scripts write their tables into `evidence_20261028/tables/`. Running them with the synthetic configuration would overwrite the published tables with synthetic numbers. Use the library functions, as `run_demo.py` does, or work on a copy of the repository.
