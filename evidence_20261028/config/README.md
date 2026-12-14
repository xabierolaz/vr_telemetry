# Site configuration

The scripts keep no site-specific values in their code. Coordinates, the corridor geofence, the surveyed supports, the per-flight camera and terrain configuration, and the paths to the logs and videos are all read from one JSON file through `tools/site_config.py`. That module is imported by `evidence_20261028/scripts/common.py`, `s7_corridor_map.py`, `s41_osm_fetch.py` and `tools/run_multiflight_evaluation.py`.

The loader takes the first of these files that exists:

1. the file named by the environment variable `PB_SITE_CONFIG`;
2. `local_data/site_config.json`, the real site (private: it holds the coordinates of the FuVeX flights and supports, and it is not in the public repository);
3. `evidence_20261028/config/site_config.example.json`, a **synthetic** site in the open North Atlantic, used by `examples/synthetic_demo/`. When the loader falls back to this file, it prints one line on stderr. Nothing computed with it is a result of the paper.

Paths inside the file are relative to the repository root.

| Key | Used by | Content |
|---|---|---|
| `synthetic` | `common.SITE_IS_EXAMPLE` | `true` only in the example file |
| `site_name` | `run_multiflight_evaluation.py` (summary JSON) | free text |
| `paths.heavy`, `paths.flights`, `paths.local` | `common.HEAVY`, `common.FLIGHTS`, `common.LOCAL` | intermediate data (`local_data/evidence_20261028`), trajectories and surveyed supports (`reproducibility/flights`), raw logs and videos (`local_data`) |
| `flight_order` | `common.FLIGHT_ORDER`, `s7` | flight identifiers |
| `flights.<id>` | `common.FLIGHTS_CFG`, `s7`, `run_multiflight_evaluation.py` | `corridor` (`A` or `B`), `traj` (trajectory CSV), `terrain_msl` (m), `h_top_m` (support height, m), `mount` (yaw, pitch, roll of the camera, deg), `df_sync` (video-to-pose offset, frames), `video`, `lofo` (detector weights) |
| `corridor_gate.<A,B>` | `common.onboard_corridor_prior_gate`, `s7`, `run_multiflight_evaluation.py` | end points `lat0`, `lon0`, `lat1`, `lon1` of the right-of-way axis, and `half_width_m` |
| `supports` | `run_multiflight_evaluation.py` (writes `corridor_ground_truth.csv`) | `id`, `corridor`, `lat`, `lon`, `terrain_msl`, `h_top_m`, `type`, `notes` |
| `osm_bbox_swne` | `s41_osm_fetch.py` | Overpass bounding boxes (south, west, north, east) |
| `s40_self_test` | `s40_geo_core.self_test` | test pose and terrain height |
| `s51_frustum_grid` | `s51_frustum_cpp_test.cases` | centres of the random test grid, and the point of the boundary cases |
| `notes` | `s44_horizon_pitch.py` (`skyline_note` column), comments | free text |
| `lofo_training_videos` | `run_multiflight_evaluation.py` | videos used to train the leave-one-flight-out detector |

Moving these values out of the code changed no output. On the authors' machine, before and after the move, the scripts `s40`, `s45`, `s47`, `s130`, `s83 --force`, `s84` and `s140` were run in a copy of the repository and wrote 69 files. Sixty-two are byte-identical. The other seven differ only in a run timestamp, a runtime, or the SHA-256 that a script records for its own source file. The parametrized constants and functions of `common`, `s7`, `s41`, `s51` and `run_multiflight_evaluation.py` also gave identical results, including the output of `s51.cases()` and of `s7.project_all()` and the corridor gate evaluated on 60,000 points. See `REPRODUCIBILITY.md`, Section 3.
