# Reproducibility package

**Paper:** *Matched trace-driven comparison of video and semantic-state streams under lossy and capacity-limited UAV links* (X. Olaz, D. Aláez, I. Goñi, J. Villadangos Alonso; submitted to *Simulation Modelling Practice and Theory*, release tag `v1.0-simpat`). Manuscript `pipeline_b_concept.tex`, supplementary material `supplementary.tex`.

Table and figure numbers in Section 4 reflect the revised submission package of 15 December 2026 (including the aligned-link hierarchical bootstrap intervals `s160`, the 10-stream capacity-limited FIFO bottleneck and 3D-prior amortization study with $360$p/$480$p low-resolution baselines `s161`–`s162` / `s161_r4_lowres.py`–`s162_r4_analysis.py`, and the R1–R4 table/figure updates). This file describes the analysis chain as it is in the code; every dependency listed was read from the scripts.

## 1. Layout

| Path | Content |
|---|---|
| `evidence_20261028/scripts/` | Simulation and analysis scripts (`s1`–`s162`, plus R4 low-res extension `s161_r4_lowres.py` and `s162_r4_analysis.py`). Run them from this folder. |
| `evidence_20261028/tables/` | Result tables written by the scripts (`t_*.csv/.json/.tex`), and `claims_sources_simpat.json` (written by `s121`): for every number quoted in the text, the table, row selector and field it comes from. |
| `tables/` | The `.tex` tables that the manuscript and the supplementary material `\input` (`paper_tab_*`, `supp_tab_*`). |
| `figures/paper/` | The figures of the manuscript and the supplementary material (PDF, and PNG at 300 dpi). |
| `tools/` | `geo_projector.py` (camera and ground geometry, imported through `common.py`), `site_config.py` (loader of the site configuration, imported through `common.py`) and `run_matched_degradation_benchmark.py` (the earlier implementation of Sec. 4.1, item "Regression"; `s2_twin_recalc.py` re-implements it, and several functions of the scripts are copies of it with line references). |
| `evidence_20261028/config/` | `site_config.example.json`, a synthetic site that `common.py` loads when the private site configuration is absent, and `README.md`, the schema of the site configuration (Section 3). |
| `examples/synthetic_demo/` | A synthetic end-to-end example that runs the package's own code from a clone in about 35 s on a CPU (Section 3). Its output is not a result of the paper. |
| `reproducibility/unreal_cpp_source_v3/` | Modified sources of the Unreal Engine 5.8 telemetry plugin and the patch against the plugin repository (`plugin_changes.patch`, `plugin_vs_submodule_HEAD_full.patch`). |
| `MANIFEST_SHA256.csv` (public repository) | SHA-256 of every published file. |

Paths inside the scripts are relative to the repository root (they are resolved from `__file__`). The exceptions are the Unreal Engine and MSVC paths of `s9_run_ue.ps1`, `s52_run_ue.ps1`, `s51_frustum_cpp_test.py`, and the default output folders of `s9_ue_fps_inside_editor.py` and `s52_ue_replay_driver.py`, which can be overridden with the environment variables `PB_EVID_OUT` and `PB_U_OUT`. Private inputs are read from `local_data/` at the repository root. No script holds a site-specific value. The coordinates, the corridor gate, the per-flight camera, terrain and synchronization configuration, and the paths of the logs, videos and private inputs are read from the site configuration (Section 3).

## 2. What is public and what is not

**Public (repository `xabierolaz/vr_telemetry`, release tag `v1.0-simpat`).** The scripts (`s1`–`s162` including R4 low-res scripts `s161_r4_lowres.py` and `s162_r4_analysis.py`), the synthetic demo (`examples/synthetic_demo/`), the result tables, the paper tables and figures, the plugin sources and patch, under the licences of `LICENSE` (code, MIT) and `LICENSE-DATA.txt` (tables and figures, CC BY 4.0, except the DUCC-derived files, CC BY-NC-SA 4.0).

**Not public; available from the corresponding author on reasonable request, subject to the permission of FuVeX Civil S.L.** The raw inputs belong to FuVeX Civil S.L. Neither they nor the intermediate data derived from them are in the public repository:

| Input | Path in the authors' repository |
|---|---|
| Site configuration: corridor gate, surveyed supports, per-flight camera mount, terrain height and synchronization, paths of the logs and videos | `local_data/site_config.json` (read by `tools/site_config.py`; schema in `evidence_20261028/config/README.md`) |
| ArduPilot DataFlash logs and onboard videos of the four flights | `local_data/` (paths in `local_data/site_config.json`, `flights`) |
| Trajectories (one pose per video frame) and their metadata | `reproducibility/flights/trajectory_*.csv`, `*.meta.json` |
| Surveyed support positions | `reproducibility/flights/corridor_ground_truth.csv` |
| Logged wire packets (20 Hz pose with WGS84 position, obstacle datagrams) | `reproducibility/degradation_benchmark/unstripped_*.jsonl` |
| Detector weights trained on frames of the flights (leave-one-flight-out YOLOv11n) | `reproducibility/flights/*.pt` |
| Detector outputs on every 5 Hz tick (`s1`) | `local_data/evidence_20261028/dense_candidates_5hz.json` |
| Per-flight link counters, per-interval series and outage traces (`s60`, `s61`, `s64`) | `local_data/evidence_20261028/C/` |
| Geolocation observations, tracks, calibration, synchronization (`s42`–`s46`) | `local_data/evidence_20261028/G/` |
| Twin feeds, blind tracks and simulation caches (`s73`, `s83`–`s85`, `s140`) | `local_data/evidence_20261028/T3/`, `T4/`, `T5/` |
| Video encodes, video and twin rollouts (`s20`–`s26`, `s88`, `s91`, `s95b`, `s113`, `s114`, `s132`–`s134`) | `local_data/evidence_20261028/V/`, `V3/`, `V4/`, `R/` |
| Unreal Engine logs and the reference ground-service timelines (`s5`, `s9`, `s50`–`s53`) | `local_data/evidence_20261028/U/`, `ue/`, `ground_service_timelines.csv` |

These files of the authors' repository are also withheld from the public one, because they contain flight or support coordinates, per-tick detections, per-flight outage traces or per-rollout records:

* code: none. The authors' corridor gate (whose end points lie within 11 m of four supports), the surveyed support positions, the survey areas and the per-flight configuration used to be hard-coded in `common.py`, `s7_corridor_map.py`, `s40_geo_core.py`, `s41_osm_fetch.py`, `s44_horizon_pitch.py`, `s51_frustum_cpp_test.py` and `tools/run_multiflight_evaluation.py`. On 29 October 2026 they were moved, unchanged, to the private `local_data/site_config.json`, so these scripts are now public (Section 3, "Site configuration");
* tables in `evidence_20261028/tables/`: `corridor_map_estimates.csv`, `t_twinB_tracks.csv`, `t_twin2_phantom_entities_G.csv` and `t_t5_phantom_label_sheet.csv` (track and estimate positions); `t_channel_link_identification.json` (home position); `t_geo_gt_elevation.csv` (support elevations); `t_geo_contact_*_index.csv`, `t_t5_tower_height_boxes.csv` and `fig_same_instant_log.json` (per-frame detector boxes); `t_channel_episodes.csv` (per-flight outage records); `t_twinB_retire_events.csv` and `t_t5_retire_events.csv` (per-rollout event records). Also not published: the per-stage SHA-256 manifests (`MANIFEST_*.csv`, `t_*_manifest_sha256.csv`), which hash files of the authors' working tree and are replaced by `MANIFEST_SHA256.csv`, and `verify_bib_pipeline_b.json` (check of the bibliography);
* every figure in `evidence_20261028/figures/` (diagnostic figures, not in the manuscript; some show positions or video frames);
* the rest of `reproducibility/` (inputs listed above, PNOA orthophoto crops, and outputs of the earlier implementation such as `multiflight_geolocation_errors.csv`, read by `s107`).

Two published tables are edited before publication: in `t_inference_gpu.json` and `t_twin2_meta_latency.json` the list of processes running on the GPU during the timing is replaced by the number of processes. No number used by the manuscript changes.

**Public third-party data.** The cellular (LTE) trace condition is built from the DUCC dataset (Purucker et al., Zenodo, doi:10.5281/zenodo.10148422, CC BY-NC-SA 4.0). `s96` reads the CSV conversion of DUCC in `local_data/external/ducc_csv/` and `s96`–`s99` regenerate, with fixed seeds, the per-flight realizations used by `s110`–`s115`. The tables derived from DUCC are listed in `LICENSE-DATA.txt`.

## 3. Check from a clone, without private data

Every table that the manuscript and the supplementary material `\input` is written by `s120_paper_tables.py` or `s71_paper_tables.py` from tables in `evidence_20261028/tables/` (Tables 1–5 are typed in the `.tex`; their sources are in Section 4). Three figures are drawn from those tables only.

```
cd evidence_20261028/scripts
python s120_paper_tables.py        # standard library only; writes the 27 files listed below into tables/
python s71_paper_tables.py         # standard library only; see the note on s71
python s162_r4_analysis.py --from-csv  # Tables 6 & S43 and Fig. 4 from aggregate t_cap_*.csv
python s101_fig_pareto.py          # Fig. 5
python s103_fig_video_twin.py      # Fig. S1
python s104_fig_sensitivity.py     # Fig. S4
python s109_check_paper_figs.py    # checks all 10 PDF figures in figures/paper/: PNG twin at 300 dpi, width, embedded fonts, no internal names
```

Note on `s71`. `s71` writes `evidence_20261028/tables/paper_tab_geoloc.tex`, which is copied unchanged to `tables/paper_tab_geoloc.tex` (Table S40). It also rewrites three superseded tables of an earlier version of the manuscript in `evidence_20261028/tables/` (`paper_tab_policies.tex`, `paper_tab_video_clips.tex`, `paper_tab_video_means.tex`). The manuscript does not use them; its `paper_tab_policies.tex` is the one written by `s120` into `tables/`. In the authors' repository the superseded copies were moved to `_archive/evidence_obsolete_20261029/`.

**Verified on 29 October 2026** (a copy of the public package in a temporary folder, with the outputs deleted before running the scripts; SHA-256 compared with the files of the package):

* `s120` (Python 3.12.6, standard library) rewrote byte for byte all 27 files it writes into `tables/` (8 `paper_tab_*.tex`, 18 `supp_tab_*.tex` and `paper_cost_analysis.json`) and the copy of `paper_cost_analysis.json` that it writes into `evidence_20261028/tables/`. The SHA-256 of each is in `MANIFEST_SHA256.csv`.
* `s71` rewrote `paper_tab_geoloc.tex` byte for byte (SHA-256 `c59b9788d60fb8fe3098491f874b92d2a8b1fc9106498eb3830ae386fa8a7703`).
* `s101`, `s103` and `s104` (matplotlib 3.11.2) rewrote the PNG files byte for byte. The PDF files differ only in the `/CreationDate` entry: they have the same length, and they are byte-identical once that entry is removed.
* `s109` reported `OK` for the 10 PDF figures in `figures/paper/` (exit code 0), with PyMuPDF and with the poppler fallback.
* With the private inputs, on the authors' machine: `s105`, `s106`, `s107` and `s108` rewrote `fig_geolocation`, `fig_timeline`, `fig_ue_verification`, `fig_channel_validation` and `fig_channel_validation_cell`. The PNG files are byte-identical and the PDF files differ only in `/CreationDate`.

### Site configuration

`common.py` and the other scripts read every site-specific value from a JSON file, through `tools/site_config.py`. The loader takes the first of these that exists: the file named by the environment variable `PB_SITE_CONFIG`; `local_data/site_config.json` (the real site, private); `evidence_20261028/config/site_config.example.json` (a synthetic site in the open North Atlantic; the loader prints a warning on stderr). The schema is in `evidence_20261028/config/README.md`. In a clone without the private file, the scripts therefore import, but they run on the synthetic site. Their `main()` functions write into `evidence_20261028/tables/` and must not be run in that state, because they would overwrite the published tables with synthetic numbers.

**No output changed when the values were moved (checked on 29 October 2026).** A copy of the repository was made in a temporary folder, with the inputs fixed: the scripts and tables of the last commit, and the private intermediates. In it, `s40` (self-test), `s45`, `s47`, `s130`, `s83 --force` (rebuilds the `s73` feed and the blind tracks), `s84` and `s140` were run once with the old code and once with the new code and `local_data/site_config.json`. They wrote 69 files. Sixty-two are byte-identical. The other seven (`t_twinB_meta_main.json`, `t_v4_clips.json`, `s83.log`, `s83_checks.json`, `s84.log`, `s140.log`, `s140_checks.json`) differ only in a run timestamp, a runtime or the SHA-256 that a script records for its own source file. Against the files already in the authors' repository, the same holds; `s45_meta.json` also differs, in its runtime only. Examples of the SHA-256 obtained:

| File | SHA-256 |
|---|---|
| `G/geo_obs.csv` (`s45`) | `51de2b634a4831f94e10122eaf77e1c92c7e64389692582ac73f6b380a5bc4a8` |
| `t_geo_ablation.csv` (`s47`) | `07337334ef6766308fe82d74fda684a8cd5b62eb03b22d3126125dfd0db76183` |
| `T4/tracks_dt0.pkl` (`s83`) | `718f5ad090aad41e5222d9e211b0af55950081f13dcaf81258291f4af28ac413` |
| `t_twinB_pareto.csv` (`s84`) | `9b2cf295a78ea68e1a471e6d3689336aeb33eff20680589d4b20559fba2f64d5` |
| `T4/s84_acc.pkl` (`s84`) | `6120d4124df3db5013700fb363b85294221de92fda312b36afc4978bd1c5a927` |
| `T5/s140_sim.pkl` (`s140`) | `169a9c0ced1b89b5264368f1c5e9ca767bfd67fb14d028026f2757f92736a472` |

Other checks gave identical results with the old and the new code:

* `common.FLIGHTS_CFG` (values, types and key order), `FLIGHT_ORDER` and the data paths;
* `onboard_corridor_prior_gate` on 60,000 random points, in `common.py`, `s7` and `run_multiflight_evaluation.py`;
* `s51.cases()` (45,317 test cases);
* `s7.project_all()`, `s41.BBOX` and the Overpass queries;
* `run_multiflight_evaluation.CORRIDOR_GT`.

`s120` rewrote its 28 files byte for byte.

### Synthetic end-to-end example

`examples/synthetic_demo/run_demo.py` runs the analysis chain on a made-up site, made-up flights and a made-up detector, with no FuVeX data. Instructions, the environment (`requirements.txt`: numpy, scipy, pandas; opencv-python-headless and PyAV, plus ffmpeg with libx264, for the video arm), and what the demo shows and does not show are in `examples/synthetic_demo/README.md`. **Its output is not a result of the paper.**

```
pip install -r examples/synthetic_demo/requirements.txt
python examples/synthetic_demo/run_demo.py      # about 35 s on a CPU; --no-video skips the video arm
```

The demo generates three flights, with one pose per video frame at 58.49 Hz, on the two corridors of the example site. It also generates detector boxes on every 5 Hz tick, in the format of `s1`, from a noise and failure model:

* range-dependent P_D;
* false positives;
* head-only boxes;
* errors of the ground calibration in mount, synchronization and logged altitude.

With the default seed, the median geolocation error of the associated primary detections is 19.9 m (interquartile range 14.2–27.3 m).

The demo then runs the package's own functions:

* `s73.build_timelines_G` (geolocation, gate, primary observation, true frustum);
* `s83.load_blind` (35 m blind consolidation with `s40.consolidate_tracks`, Hungarian scoring with `s83.hungarian_two_stage`);
* `s83.verify_against_s30` (maximum difference 0);
* the GE channels in physical time, C0, Ccal and C1 (`s83.conditions`);
* an LTE condition, `s99.CellTraceChannel` with `s110.twin_masks`, replaying a 13-stretch extract of the DUCC-derived trace bank (`examples/synthetic_demo/data/ducc_lte_bank_extract.npz`, CC BY-NC-SA 4.0, provenance in `data/NOTICE.md`);
* `s84.run_all` (all display policies, 50 rollouts per lossy condition), with `s83.score`.

In its video arm, the demo renders a 20 s clip, encodes it with `s21.enc_cmd` and decodes it with losses through `s22.rollout`. The channels are the same as the twin's, and the LTE realisation is shared. The detector of the video arm is a stand-in, not YOLOE.

The example was run in a copy of the repository without `local_data/`, in a fresh virtual environment built from `requirements.txt`. It took 34.8 s on the authors' machine, and its `policies.csv` was identical to the run in the authors' environment. The twin outputs are bit-identical between runs for a given seed. The libx264 encode is not, so the video metrics can change in the second decimal place.

## 4. Paper element → script → tables → upstream scripts → inputs

"Chain" names refer to the upstream chains of Section 5. Tables marked *withheld* are not in the public repository (Section 2).

### Manuscript (revised SIMPAT submission: Tables 1–7, Figs. 1–5)

| No. | Element | Written by | Reads | Upstream |
|---|---|---|---|---|
| Fig. 1 | Model structure | TikZ in `pipeline_b_concept.tex` | — | — |
| Table 1 | Positioning against the closest work | typed in `pipeline_b_concept.tex` | — | — |
| Table 2 | Flights | typed in `pipeline_b_concept.tex` | durations: `t_wire_bitrate_G.json`; frames & 5 Hz paths: `t_geo_path_lengths.csv`; supports seen: `t_geo_effective_sample.csv` | `s72`, `s47`, `s49` |
| Fig. 2 | Channel validation (C2 + DUCC) | `s108_fig_channel_validation.py` → `fig_channel_validation_cell.pdf` | `t_channel_calibration.json`, `t_channel_validation.csv`, `t_cell_calibration.json`, `local_data/.../C/` | chains C and D |
| Table 3 | Matched ground-truth task | `s120` → `tables/paper_tab_v4_task.tex` | `t_v4_task_main.csv`, `t_v4_diff_main.csv`, `t_v5a_inference.csv` | `s135`, `s153` |
| Fig. 3 | Clip-level recall differences | `s154_v5a_fig_policy_misc.py` (R3 broken y-axis) → `fig_v5a_clip_differences.pdf` | `t_v4_per_clip.csv`, `t_v5a_inference.csv` | `s135`, `s153` |
| Table 4 | Single criterion across matched comparisons | `s120` (2-dp staleness rows) → `tables/paper_tab_criterion.tex` | `t_v5a_summary.csv`, `t_v5a_radius.csv`, `t_v5a_upper_bound.csv` | `s150`–`s153` |
| Table 5 | Geometric and tuning metamodel (DoE) | `s120` (M4 Twin $-$ H.265 suppressed) → `tables/paper_tab_doe_effects.tex` | `t_v5b_doe_effects.csv`, `t_v5b_doe_fit.csv`, `t_v5b_doe_propagation.csv` | `s155`–`s156` |
| Table 6 | Capacity-limited FIFO bottleneck | `s162_r4_analysis.py` → `tables/paper_tab_capacity.tex` | `t_cap_summary.csv`, `t_cap_diffs.csv` (from `s161_capacity_bottleneck.py` 720p + `s161_r4_lowres.py` 360p/480p 12-clip FIFO + `libavcodec` + GPU runs; `s162` also exports `t_cap_b1000_summary.csv` for $B_{\max} = 1.0$~s) | `s161`–`s162`, `s161_r4_lowres`, `s162_r4_analysis` |
| Fig. 4 | Capacity-limited FIFO bottleneck and 3D prior amortization | `s162_r4_analysis.py` → `fig_capacity_prior.pdf` | `t_cap_summary.csv`, `t_cap_diffs.csv`, `t_v5a_rates_same_basis.csv` | `s161`–`s162`, `s161_r4_lowres`, `s162_r4_analysis`, `s153` |
| Table 7 | Display policies with blind tracks | `s120` → `tables/paper_tab_policies.tex` | `t_twinB_pareto.csv`, `t_cell_twin_main.csv`, `t_t5_phantom_objective.csv`, `t_v5b_channel_twin.csv` | `s84`, `s111`, `s142`, `s157` |
| Fig. 5 | Presentation trade-offs of display policies | `s101_fig_pareto.py` (R3 1×2 clean layout) → `fig_policies_pareto.pdf` | `t_twinB_metrics_long.csv`, `t_twinB_pareto.csv`, `t_twinB_filter_sweep.csv`, `t_twinB_ci_between.csv` | `s84`, `s86` |

Additional updates in release `v1.0-simpat`: `s160_aligned_hier_ci.py` computes the exact hierarchical bootstrap intervals (`B = 2000`, `s153.Engine`) for the position-preserving V5b channel conditions (`t_v5b_hier_ci.csv`, `tables/paper_tab_channels.tex` = Table S42, `tables/supp_tab_criterion_full.tex` = Table S11); `s161_capacity_bottleneck.py`, `s161_r4_lowres.py`, and `s162_r4_analysis.py` produce the full ten-stream capacity breakdown (six 720p/twin baselines plus four 360p/480p low-resolution H.265 baselines, `tables/supp_tab_capacity_full.tex` = Table S43) and the $B_{\max} = 1.0$~s bufferbloat sensitivity (`t_cap_b1000_summary.csv`).

Numbers quoted in the text are listed with their source in `evidence_20261028/tables/claims_sources_simpat.json` (written by `s121_claims_sources.py`, which names 81 result tables). A few of those sources are private: `t_twinB_tracks.csv`, `reproducibility/flights/corridor_ground_truth.csv`, and `local_data/.../G/r95_envelopes.json`, `T4/s83_checks.json` and `F/timeline_blind_selected.{csv,json}`; the values taken from them are in `claims_sources_simpat.json`. Section 6.5: Unreal Engine frame time from `t_ue58_frame_time_measured.csv` (`s12`, from the `s9` measurement inside the editor); modelled latency from `t_twin2_latency_modelled_cal_G.csv` (`s77`, which runs `s38` on the `s73` feed with `--tinf-json ../tables/t_inference_gpu_for_latency.json`); detector inference time from `t_inference_gpu.json` (`s80`). No script writes `t_inference_gpu_for_latency.json`: it holds the two `times_ms` arrays of `t_inference_gpu.json`, which were checked to be identical. Section 4.1: regression against the earlier implementation in `t_twin_meta.json` (`s2`); ground frustum against the onboard flag in `t_ground_service_vs_plugin.csv` (`s5`); plugin against the reference model in `t_ue3_frustum_cpp_vs_python.csv` (`s51`), `t_ue3_state_agreement.csv` and `t_ue3_confusion.csv` (`s53`, from the `s50`/`s52` replays), and `t_ue3_frustum_cpp_timing.txt` (output of `s81_frustum_cpp_timing.cpp` on the `s51` test grid).

### Supplementary material (Tables S1–S44, Figs. S1–S5)

| No. | Element | Written by | Reads | Upstream |
|---|---|---|---|---|
| Table S1 | Encoder, decoder and detector configuration | typed in `supplementary.tex` | — | — |
| Table S2 | Bit rate of the semantic stream from logged packets | typed in `supplementary.tex` | `t_wire_bitrate_G.json` | `s72` (chain W) |
| Table S3 | Matched task, C2 stress link, every identity and memory (500 kbps) | `s120` → `tables/supp_tab_v4_full_a.tex` | `t_v4_task_main.csv` | `s135` (chain V4) |
| Table S4 | Matched task, other links and lossless counterfactual chain | `s120` → `tables/supp_tab_v4_full_b.tex` | `t_v4_task_main.csv` | `s135` (chain V4) |
| Table S5 | Twin − video differences on the matched task | `s120` → `tables/supp_tab_v4_diff.tex` | `t_v4_diff_main.csv` | `s135` (chain V4) |
| Table S6 | Preliminary one-factor-at-a-time checks of the matched task | `s120` → `tables/supp_tab_v4_sens.tex` | `t_v4_sens.csv` | `s135` (chain V4) |
| Table S7 | From asymmetric scoring to matched scoring | `s120` → `tables/supp_tab_v4_bridge.tex` | `t_v4_bridge.csv` | `s135` (chain V4) |
| Table S8 | Matched task on the four secondary clips | `s120` → `tables/supp_tab_v4_secondary.tex` | `t_v4_task_secondary.csv`, `t_v4_diff_secondary.csv` | `s135` (chain V4) |
| Table S9 | Decomposition along the lossless counterfactual chain | `s120` → `tables/paper_tab_v4_decomp.tex` | `t_v4_decomp.csv` | `s135` (chain V4) |
| Table S10 | Recall on the matched task against the video rate | `s120` → `tables/supp_tab_v4_rate.tex` | `t_v4_rates.csv` | `s135` (chain V4) |
| Table S11 | Every comparison of the matched task under the single criterion | `s120` → `tables/supp_tab_criterion_full.tex` | `t_v5a_summary.csv` | `s153`, `s160` |
| Table S12 | Recall with blind tracks and 1 s memory for other radii | `s120` → `tables/supp_tab_radius.tex` | `t_v5a_radius.csv` | `s153` |
| Table S13 | Detector-independent bound | `s120` → `tables/supp_tab_upper_bound.tex` | `t_v5a_upper_bound.csv` | `s151`, `s153` |
| Table S14 | Bit rates on the same basis (JSON/binary twin vs. video + pose) | `s120` → `tables/supp_tab_rates.tex` | `t_v5a_rates_same_basis.csv` | `s153` |
| Table S15 | Matched task with the thirteenth eligible tile (`M_1_LiDAR+RGB`) | `s120` → `tables/supp_tab_tile13.tex` | `t_v5a_tile13.csv` | `s152`, `s153` |
| Table S16 | Shapley decomposition of the asymmetric-to-matched gap | `s120` → `tables/paper_tab_shapley.tex` | `t_v5a_shapley.csv` | `s153` |
| Table S17 | Sequential attributions of the gap (three orders) | `s120` → `tables/supp_tab_shapley_orders.tex` | `t_v5a_shapley_orders.csv` | `s153` |
| Table S18 | Staleness on twin-conditioned instants $Q_T$ | `s120` → `tables/supp_tab_v4_stale.tex` | `t_v4_stale.csv` | `s135` (chain V4) |
| Table S19 | Display policies under every link condition | `s120` → `tables/supp_tab_channel_policies.tex` | `t_v5b_channel_twin.csv`, `t_v5b_channel_orders.csv` | `s157` |
| Table S20 | Synthetic recovery of calibration by simulated method of moments | `s120` copies `t_v5b_smm_recovery.tex` → `tables/supp_tab_smm.tex` | `t_v5b_smm_recovery.tex` (`t_v5b_smm_recovery.csv`) | `s158` |
| Table S21 | Factors of the Latin-hypercube experiment | `s120` copies `t_v5b_doe_factors.tex` → `tables/supp_tab_doe_factors.tex` | `t_v5b_doe_factors.tex` | `s156` |
| Table S22 | Second-order metamodel of the Latin-hypercube experiment | `s120` copies `t_v5b_doe_effects.tex` → `tables/supp_tab_doe_full.tex` | `t_v5b_doe_effects.tex` | `s156` |
| Table S23 | Propagation of run-to-run disagreement of the detector | `s120` → `tables/supp_tab_repeat.tex` | `t_v5b_repeat_perturb.csv` | `s159` |
| Table S24 | Experimental design | typed in `supplementary.tex` | — | — |
| Table S25 | Video streams at 500 kbps on the four secondary clips | `s120` → `tables/supp_tab_video_streams.tex` | `t_cell_video_means.csv` (Ccal, Ccell) | `s115` (chains V3, R) |
| Table S26 | Own-reference task against target bit rate | `s120` → `tables/supp_tab_rate.tex` | `t_videoW_rate.csv` | `s93` (chain V3) |
| Table S27 | Residual loss in the good state | `s120` → `tables/supp_tab_residual.tex` | `t_videoW_residual.csv` | `s95` (chain V3) |
| Table S28 | Display policies, C2 stress link and shifted C2 trace | `s120` → `tables/supp_tab_policies_ccal.tex` | `t_twinB_pareto.csv` (Ccal, Ctrace_shift) | `s84` (chain T4) |
| Table S29 | Display policies, stress grid and worst measured flight | `s120` → `tables/supp_tab_policies_stress.tex` | `t_twinB_pareto.csv` (C1, Cstress) | `s84` (chain T4) |
| Table S30 | Display policies on the LTE trace (pooled and site C) | `s120` → `tables/supp_tab_policies_cell.tex` | `t_cell_twin_main.csv` (Ccell, Ccell_C) | `s111` (chain R) |
| Table S31 | Selected measures on C2 stress link with three 95% intervals | `s120` → `tables/supp_tab_ci_between.tex` | `t_twinB_ci_between.csv` | `s84` (chain T4) |
| Table S32 | Paired differences between policies on the C2 stress link | `s120` → `tables/supp_tab_orders.tex` | `t_t5_claims.csv` | `s141` (chain T5) |
| Table S33 | Weighted cost (break-even weights and cheapest policy) | `s120` → `tables/supp_tab_cost.tex` | `t_t5_breakeven.csv`, `t_t5_phantom_cost.csv` | `s141`, `s142` (chain T5) |
| Table S34 | Entities without a surveyed support (phantom and duplicate proxy-s) | `s120` → `tables/supp_tab_phantom.tex` | `t_t5_phantom_objective.csv` | `s142` (chain T5) |
| Table S35 | Displayed proxy time by class on the C2 stress link | `s120` → `tables/supp_tab_classes.tex` | `t_twinB_display_classes.csv` | `s84` (chain T4) |
| Table S36 | Unwarned staleness and nuisance warnings over $U_F$ and $U_F^{\mathrm{post}}$ | `s120` → `tables/supp_tab_denominators.tex` | `t_t5_denominators.csv` | `s144` (chain T5) |
| Table S37 | Sensitivity of the twin to height of Corridor B towers | `s120` → `tables/supp_tab_tower.tex` | `t_t5_tower_twin.csv` | `s146` (chain T5) |
| Table S38 | Synthetic retirements on the C2 stress link | `s120` → `tables/paper_tab_retire.tex` | `t_t5_retire.csv`, `t_twinB_retire.csv` | `s143` (chain T5), `s85` (chain T4) |
| Table S39 | Synthetic retirements, every policy and both links | `s120` → `tables/supp_tab_retire_full.tex` | `t_t5_retire.csv` | `s143` (chain T5) |
| Table S40 | Single-frame geolocation error on all 5 Hz ticks | `s71` (`geo_table`) → `evidence_20261028/tables/paper_tab_geoloc.tex`, copied to `tables/` | `t_geo_ablation.csv` (rows `dense5hz`) | `s47` (chain G) |
| Table S41 | Link-caused staleness on geometric instants $Q_{\mathrm{ref}}$ | `s120` (2-dp rows) → `tables/paper_tab_stale.tex` | `t_v5a_summary.csv` | `s153` |
| Table S42 | Link conditions and position of the outages | `s120` → `tables/paper_tab_channels.tex` (with `s160` hierarchical CIs) | `t_v5b_channel_alignment.csv`, `t_v5b_channel_stale.csv`, `t_v5b_channel_task.csv`, `t_v5b_hier_ci.csv` | `s157`, `s160` |
| Table S43 | Capacity-limited FIFO bottleneck sensitivity across all ten streams | `s162_r4_analysis.py` → `tables/supp_tab_capacity_full.tex` | `t_cap_summary.csv`, `t_cap_diffs.csv` (and `t_cap_b1000_summary.csv` for $B_{\max} = 1.0$~s text) | `s161`–`s162`, `s161_r4_lowres`, `s162_r4_analysis` |
| Table S44 | Partition of the 200 synthetic retirements | `s120` → `tables/paper_tab_retire_partition.tex` | `t_v5b_retire_contingency.csv` | `s159` |
| Fig. S1 | Video against twin on the matched task (12 clips) | `s103_fig_video_twin.py` → `fig_video_vs_twin.pdf` | `t_v4_task_main.csv`, `t_v4_rates.csv`, `t_v4_stale.csv`, `t_v5a_summary.csv`, `t_v5b_channel_stale.csv` | `s135`, `s153`, `s157` |
| Fig. S2 | Single-frame base-contact error and conformal coverage | `s105_fig_geoloc.py` → `fig_geolocation.pdf` | `local_data/.../G/geo_obs.csv` through `s46.load` (private); `t_geo_r95_oos.csv` | `s45`, `s46` (chain G) |
| Fig. S3 | Verification of Unreal Engine 5.8 plugin against reference model | `s107_fig_ue_verification.py` → `fig_ue_verification.pdf` | `local_data/.../ground_service_timelines.csv` (`s5`), `local_data/.../U/ue_*.csv` (`s52` replays), `reproducibility/multiflight_geolocation_errors.csv` (private) | chain U |
| Fig. S4 | Preliminary one-factor-at-a-time sensitivity of twin's presentation measures | `s104_fig_sensitivity.py` → `fig_sensitivity.pdf` | `t_twinB_sync.csv`, `t_twinB_filter_sweep.csv` | `s87`, `s86` (chain T4) |
| Fig. S5 | Logged flight `M_20_1RR`, support P2, replication 1 of C2 stress link | `s106_fig_timeline.py` → `fig_timeline.pdf` | `local_data/.../T4/tracks_dt0.pkl` through `s83.load_blind` (private); `t_channel_calibration.json` through `s83.calibration` | `s83` (chain T4) |

`figures/paper/fig_channel_validation.pdf` (panels a–d only) is also written by `s108` but is not used; the manuscript uses the `_cell` variant. `s102_fig_retire.py` is no longer used.

## 5. Upstream chains

Each line is "script: what it reads → what it writes". `local_data/...` stands for `local_data/evidence_20261028/` (private).

**Chain G (perception and geolocation).** `s1`: onboard videos, detector weights → `local_data/.../dense_candidates_5hz.json`. `s42`: videos, trajectories → `G/sync/`, `t_geo_sync.csv` (offset without ground truth). `s44`: videos → `G/horizon/`, `t_geo_horizon_pitch.csv`. `s43`: → `G/calib/mount_calib.json` (flight-held-out mount). `s45`: `dense_candidates_5hz.json`, `mount_calib.json`, trajectories, surveyed supports (scoring) → `G/geo_obs.csv`, `G/tracks.csv`. `s46`: `geo_obs.csv` → `t_geo_r95_oos.csv`, `G/r95_envelopes.json`. `s47`: `geo_obs.csv`, `tracks.csv`, `r95_envelopes.json`, trajectories → `t_geo_ablation.csv`, `t_geo_path_lengths.csv`, and other `t_geo_*` tables. `s48`: → `t_geo_f03_contrasts.csv`. `s49`: → `t_geo_discovery.csv`, `t_geo_effective_sample.csv`. Shared code: `s40_geo_core.py`.

**Chain C (command-link channel).** `s60`: DataFlash logs → `local_data/.../C/` counters. `s61`: → `C/series_*.csv`, `t_channel_characterization.*`, `t_channel_episodes.csv`. `s62`: → `t_channel_calibration.json` (p = 0.058, T_B = 2.39 s), `t_channel_paper_conditions.csv`. `s63`: → `t_channel_validation.*`. `s64`: → `C/link_trace_*.csv` (condition Ctrace_shift), `t_channel_trace_summary.csv`. `s65`: → `t_channel_distance_glm.csv`, `t_channel_loss_by_distance.csv`. `s66`: SHA-256 manifest of this chain. Shared code: `s69_channel_lib.py`.

**Chain D (DUCC cellular traces).** `s96`: DUCC CSV conversion → `local_data/.../C2/series_*`, `t_cell_flights.csv`, `t_cell_counters_evidence.json`. `s97`: → `t_cell_characterization.*`, `t_cell_loss_periods.csv`, `t_cell_loss_vs_radio.csv`. `s98`: → `t_cell_calibration.json`, `t_cell_validation.*`, `t_cell_c2_ad_mc.csv`. `s99`: → `C2/cell_trace_bank.npz` and the pre-drawn realizations (seed 99000 + 10000·source + 1000·flight + r), `t_cell_trace_realizations_summary.csv`. `s110` (library): replays those realizations on the twin and video clocks (conditions Ccell and Ccell_C).

**Chain W (wire rates).** `s72` (template `s70`): logged wire packets, `G/geo_obs.csv`, `T3/dense_G_detections.csv` → `t_wire_bitrate_G.csv/.json`.

**Chain T4 (twin with blind on-board tracks).** `s73`: `dense_candidates_5hz.json`, `mount_calib.json`, the `s42` offsets, trajectories, `t_channel_calibration.json`, `t_ue58_frame_time_measured.csv` → `local_data/.../T3/timelines_G.pkl`, `T3/dense_G_detections.csv`. `s83`: `T3` feed → `T4/tracks_dt0.pkl` (35 m online consolidation; surveyed supports used only to score), `t_twinB_tracks.csv`. `s84`: `T4/tracks_dt0.pkl`, `t_channel_calibration.json`, `C/link_trace_*.csv` (conditions C0, Ccal, Ctrace_shift, C1, Cstress; 50 CRN replications) → `t_twinB_metrics_long.csv`, `t_twinB_pareto.csv`, `t_twinB_ci_between.csv`, `t_twinB_display_classes.csv` and other `t_twinB_*` tables, `T4/s84_acc.pkl`. `s85`: → `t_twinB_retire.csv`, `t_twinB_retire_rule.json`. `s86`: `T4/s84_acc.pkl` → `t_twinB_filter_sweep.csv`. `s87`: `s73` feeds with shifted offsets → `t_twinB_sync.csv`. `s88`: `T4/tracks_dt0.pkl`, clips of `s20`, `t_video2_all_G.csv` (`s27`) → `local_data/.../V/twin_rollouts_B.jsonl`, `t_twinB_video_window.csv`. Shared code: `s30_twin2_core.py`, `s31_twin2_main.py` (calibration loader), `s83_twinB_core.py`.

**Chain R (cellular trace, twin and video).** `s111`: `s83`/`s84` code, `s110` → `t_cell_twin_main.csv`, `t_cell_twin_metrics_long.csv`, `t_cell_twin_diff.csv` (also recomputes C0, Ccal and Ctrace_shift and checks them against `t_twinB_metrics_long.csv`). `s112`: rule of `s85` → `t_cell_twin_retire.csv`. `s113`: video Monte Carlo of `s22` under Ccell and Ccell_C → `local_data/.../R/video/`, `R/gt/`. `s114`: twin in the video windows (`s88` code) → `R/twin_window_cell.jsonl`, `R/twin_gt_cell.csv`. `s115`: `s22`, `s95b`, `s113` and `s114` rows, `t_cell_twin_main.csv`, `t_cell_twin_retire.csv`, `t_twinB_retire.csv` → `t_cell_video_means.csv`, `t_cell_video_gt_task.csv`, `t_cell_twin_window.csv`, `t_cell_summary.csv`.

**Chain V3 (video on the four secondary clips).** `s20`: clip selection → `t_video2_clips.json`, `V/twin_timelines.pkl`. `s21`: re-encodes the clips of the onboard videos (ffmpeg, libx264/libx265) → `V/<clip>/`. `s22`: packetization, channel (shared with the twin by send time) and decoding with PyAV → `V/<clip>/mc_<config>_<kbps>.jsonl`. `s29`: runs the grid. `s24`/`s27`: → `t_video2_all.csv`, `t_video2_encodes.csv`, `t_video2_all_G.csv` (inputs of `s88`, `s92` and `s93`). `s90` (library) and `s91`: residual loss in the good state → `V3/<clip>/mc_*_pG*.jsonl`. `s92`: → `t_videoW_means.csv`. `s93`: `s22` rows, `t_video2_encodes.csv` → `t_videoW_rate.csv`. `s94`: → `t_videoW_x265.csv`, `t_videoW_x265_versions.json`. `s95`: `s91` and `s22` rows → `t_videoW_residual.csv`. `s95b`: → `V3/gt/<clip>/` (true frustum, reference rows). `s95c`: → `t_videoW_gt_task.csv`.

**Chain V4 (matched task, 12 geometry-selected clips plus the 4 secondary clips).** `s130`: trajectories, mount, offsets, surveyed supports (geometry only, no detector output) → `t_v4_clips.json`. `s132`: re-encodes the clips and runs every lossless detector pass (GPU) → `local_data/.../V4/clips/<clip>/`. `s133`: video Monte Carlo under the same channel realizations as the twin (through `s20.channel`: Ccal, GE with p = 0.0579 and T_B = 2.3919 s; C1, p = 0.15 and T_B = 1.0286 s; Ctrace_shift, the `s64` outage traces shifted at random; and through `s110`: Ccell) and detection of every picture altered by loss → `V4/clips/<clip>/mc_*.jsonl`, `det_mc_*.json`. `s134`: `V4/clips/`, `dense_candidates_5hz.json` (twin arm), `T4/tracks_dt0.pkl` → `V4/score/score_<clip>.pkl`. `s135`: → `t_v4_task_main.csv`, `t_v4_task_secondary.csv`, `t_v4_diff_main.csv`, `t_v4_diff_secondary.csv`, `t_v4_decomp.csv`, `t_v4_stale.csv`, `t_v4_rates.csv`, `t_v4_sens.csv`, `t_v4_bridge.csv`, `t_v4_per_clip.csv`, `t_v4_rate10hz.csv`. `s136`: checks → `t_v4_matched_checks.json`. `s137`: → `t_v4_history.csv`. Shared code: `s131_v4_lib.py`.

**Chain T5 (uncertainty of the policy comparisons).** `s140`: `T4/tracks_dt0.pkl`, `T4/s84_acc.pkl`, `s110` (checked against `t_twinB_display_classes.csv` and `t_cell_twin_main.csv`) → `local_data/.../T5/s140_sim.pkl`. `s141`: `T5/s140_sim.pkl` → `t_t5_claims.csv`, `t_t5_breakeven.csv`, `t_t5_pairs.csv`, `t_t5_per_pass.csv`, `t_t5_pareto_boot.csv`, `t_t5_cheapest_prob.csv`; it also reads `tables/paper_cost_analysis.json` (from `s120`) for a check only. `s143`: rule of `s85` → `t_t5_retire.csv`, `t_t5_retire_pairs.csv`, `T5/s143_fp_point.json`. `s142`: `T5/s143_fp_point.json`, `t_t5_breakeven.csv` → `t_t5_phantom_objective.csv`, `t_t5_phantom_cost.csv`, `t_t5_phantom_pareto.csv`. `s144`: `t_cell_twin_window.csv`, `V/twin_rollouts_B.jsonl` → `t_t5_denominators.csv`. `s145`: compares the existence and persistence filters in the `t_twinB_*`, `t_cell_twin_*` and `t_t5_*` tables and re-simulates them → `t_t5_bern_pers.csv`, `t_t5_bern_pers_summary.json`. `s146`: `s140`/`s141` code, `dense_candidates_5hz.json`, trajectories → `t_t5_tower_twin.csv`, `t_t5_tower_height.csv`, `t_t5_tower_geoloc.csv`. (`s147` builds a labelling sheet for the authors; it is not used by the manuscript.)

**Chain U (Unreal Engine).** `s9` (inside the editor) and `s12` → `t_ue58_frame_time_measured.csv`. `s5`: logged wire packets, `scripts/ground_calibration.json` → `ground_service_timelines.csv`, `t_ground_service_vs_plugin.csv`. `s50` (replay server), `s52` (inside the editor, through `s52_run_ue.ps1`), `s53` → `U/ue_*.csv`, `t_ue3_state_agreement.csv`, `t_ue3_confusion.csv`. `s51` (MSVC build of `s51_frustum_cpp_test.cpp` with the plugin header) → `t_ue3_frustum_cpp_vs_python.csv`; `s81_frustum_cpp_timing.cpp` → `t_ue3_frustum_cpp_timing.txt`.

The other scripts (`s3`, `s4`, `s6`–`s8`, `s10`, `s11`, `s13`, `s23`, `s25`, `s30`–`s39`, `s70`, `s74`–`s76`, `s78`, `s79`, `s89`, `s102`, `s147`) belong to earlier rounds of the analysis or write diagnostics. They are kept because the current chain imports some of them (`s30`, `s31`, `s36`–`s38`) and for traceability. Of their tables, the text cites only `t_twin2_meta_compare_G.json` (`s79`, comparison with the earlier feed), and the current scripts read `t_video2_all.csv`, `t_video2_encodes.csv` and `t_video2_all_G.csv` (`s24`, `s27`) and `t_twin2_pareto_cal_G.csv` (`s74`, read by `s71` and `s79`).

## 6. Order of execution (full chain, with the private inputs)

1. `s1` (GPU).
2. Unreal Engine frame time: `s9` inside the editor (`s9_run_ue.ps1`), then `s12`.
3. Chain G: `s42`, `s44`, `s43`, `s45`, `s46`, `s47`, `s48`, `s49`.
4. Chain C: `s60`–`s65` (and `s66`). Chain D: `s96`, `s97`, `s98`, `s99`.
5. Chain T4: `s73`, `s83`, `s84`, `s85`, `s86`, `s87`.
6. Chain V3, first part: `s20`, `s21`, `s22` (with `s29`), `s24`, `s26`, `s27`.
7. `s88`.
8. Chain V3, second part: `s90`, `s91`, `s92`, `s93`, `s94`, `s95`, `s95b`, `s95c`.
9. Chain R: `s111`, `s112`, `s113`, `s114`, `s115`.
10. Chain V4: `s130`, `s132`, `s133`, `s134`, `s135`, `s136`, `s137`.
11. Chain T5: `s140`, `s141`, `s143`, `s142`, `s144`, `s145`, `s146`.
12. Rates, inference and latency: `s72`, `s80`, `s77 --tinf-json ../tables/t_inference_gpu_for_latency.json`.
13. Verification (Sec. 4.1): `s2` (regression against the earlier implementation, `t_twin_meta.json`); chain U: `s5`, `s50` + `s52` + `s53`, `s51`, `s81`.
14. Paper: `s71` (copy `paper_tab_geoloc.tex` to `tables/`), `s120`, `s101`, `s103`–`s108`, `s109`, `s121`.

Seeds are fixed in the scripts and recorded in their outputs. Within a replication every stream and every policy sees the same channel realization (common random numbers). Scripts that use the GPU or ffmpeg are run from `local_data/evidence_20261028/weights/`: the YOLOE text encoder `mobileclip2_b.ts` must be there, with `YOLO_AUTOINSTALL=False`.

## 7. Environment

| Item | Version | How it was checked |
|---|---|---|
| Python | 3.12.6 | interpreter; also recorded in the output metadata (`t_twinB_meta_main.json`, `t_video2_versions.json`) |
| numpy, pandas, scipy, matplotlib | 2.5.2, 3.1.0, 1.18.1, 3.11.2 | interpreter of the authors' environment; recorded in `t_video2_versions.json`, `t_channel_calibration.json`; matplotlib also in the PDF metadata of every paper figure |
| opencv, torch, ultralytics | 5.0.0, 2.11.0+cu128 (CUDA 12.8), 8.4.86 | interpreter; `t_video2_versions.json`, `t_inference_gpu.json` |
| pymavlink, Pillow | 2.4.50, 12.3.0 | interpreter |
| PyAV (libavcodec 63.1.102) | 19.0.2 | loaded by `s21`/`s22` from `local_data/evidence_20261028/pylibs`; `t_video2_versions.json` |
| statsmodels | 0.15.0, in a second environment (Python 3.12.6, numpy 2.5.4, pandas 3.1.0, scipy 1.18.1) used by `s48` and `s65` | interpreter of that environment; recorded in `t_geo_f03_manifest.json` and `t_channel_distance_glm.meta.json` |
| PyMuPDF (optional, `s109`) | 1.27.2 | interpreter; without it `s109` uses poppler (`pdftotext`, `pdfinfo`, `pdffonts`) |
| ffmpeg | 8.1.2 (gyan.dev full build, with libx264 and libx265) | `ffmpeg -version`; `t_video2_versions.json` |
| libx264, libx265 | x264 core 165 r3223 0480cb0; x265 4.2+37-b81f650 (build 216) | read from the user-data SEI of the encoded bitstreams: `t_videoW_x265_versions.json` |
| Detectors | `yoloe-26s-seg.pt` (zero-shot, text classes in `s1_dense_detector.py`) with `mobileclip2_b.ts`; leave-one-flight-out YOLOv11n weights (private) | `s1_dense_detector.py`, `common.FLIGHTS_CFG` (`lofo` entries of `local_data/site_config.json`) |
| Unreal Engine | 5.8.0-55116800 | `local_data/evidence_20261028/ue/ue_fps_summary.json` |
| Machine | AMD Ryzen 9 9950X; NVIDIA GeForce RTX 5090, driver 621.01; Windows 11 Pro 10.0.26200 | Windows WMI; `t_inference_gpu.json`; platform string in the output metadata |

The tables and figures of Section 3 need only Python with the standard library (`s120`, `s71`) and numpy plus matplotlib (`s101`, `s103`, `s104`); `s109` needs Pillow, and PyMuPDF or poppler.
