# Video or semantic state for situational awareness in UAV power-line inspection? — code and results

Code, configuration, synthetic end-to-end demo, Unreal Engine 5.8 plugin patches and aggregate results of the simulation study:

> *"Video or semantic state for situational awareness in UAV power-line inspection? A matched, detector-mediated trace-driven simulation under lossy and capacity-limited links"*
> X. Olaz, D. Aláez, I. Goñi and J. Villadangos Alonso (Public University of Navarre), submitted to *Simulation Modelling Practice and Theory* (release tag `v1.0-simpat`).

## Repository layout

| Path | Content |
|---|---|
| `examples/synthetic_demo/` | Standalone CPU-only synthetic end-to-end demo (`run_demo.py`, ~35 s on CPU, no private flight data required) exercising the twin, video encoding/decoding, DUCC LTE channel extract, and matched scoring chain |
| `evidence_20261028/scripts/` | Simulation and analysis scripts (`s1`–`s162`): detection, geolocation, SMM channel calibration and validation, DUCC LTE replay, video encoding/decoding, matched scoring, Shapley decomposition, display-policy benchmark, Latin-hypercube DoE, aligned-link hierarchical CIs (`s160`), capacity-limited FIFO bottleneck (`s161`–`s162`), paper tables and figures |
| `evidence_20261028/config/` | Synthetic example site configuration (`site_config.example.json`) and schema (`README.md`) |
| `evidence_20261028/tables/` | Aggregate result tables written by the scripts |
| `tables/` | LaTeX tables (`\input` by the manuscript and supplementary material) |
| `figures/paper/` | Vector PDF (embedded fonts) and 300 dpi PNG figures of the manuscript (Figs. 2–5) and supplementary material (Figs. S1–S5) |
| `tools/` | Camera/ground geometry (`geo_projector.py`), site-configuration loader (`site_config.py`), and regression baselines |
| `reproducibility/unreal_cpp_source_v3/` | Modified Unreal Engine 5.8 telemetry plugin sources and patches (ground-side frustum test, cumulative-hazard belief Eq. (S1), state logger) |
| `REPRODUCIBILITY.md` | Dependency map from scripts to every table and figure, public vs. restricted inputs, and verification log |
| `MANIFEST_SHA256.csv` | SHA-256 digest of every file in this release |

## Quick check from a clone (without private flight data)

### 1. Run the 35 s synthetic end-to-end demo (CPU only)

```bash
pip install -r examples/synthetic_demo/requirements.txt
python examples/synthetic_demo/run_demo.py    # ~35 s on CPU; add --no-video to skip H.264/H.265
```

See `examples/synthetic_demo/README.md` for details. Its output exercises the package code on synthetic flights and is not a result of the paper.

### 2. Regenerate paper tables and figures from the aggregate tables

```bash
cd evidence_20261028/scripts
python s120_paper_tables.py
python s71_paper_tables.py
python s101_fig_pareto.py
python s103_fig_video_twin.py
python s104_fig_sensitivity.py
python s109_check_paper_figs.py
```

## Data availability

The raw flight logs and onboard video recordings belong to FuVeX Civil S.L. They are not in this repository, and neither are the intermediate data derived from them (trajectories, per-tick detections and tracks, link-outage traces, video and twin rollouts) or the private site configuration (`local_data/site_config.json`) containing surveyed support positions. They are available from the corresponding author (`xabier.olaz@unavarra.es`) on reasonable request, subject to the permission of FuVeX Civil S.L. See `REPRODUCIBILITY.md`, Section 2, for the complete list.

The cellular-trace condition is regenerated from the public DUCC dataset (P. Purucker, C. Reil and A. Hoess, Zenodo, doi:10.5281/zenodo.10148422, CC BY-NC-SA 4.0).

## Licences

- **Code** (`evidence_20261028/scripts/`, `tools/`, `examples/`, `reproducibility/unreal_cpp_source_v3/`): MIT License (`LICENSE`).
- **Tables and figures** (`evidence_20261028/tables/`, `tables/`, `figures/paper/`): CC BY 4.0, except files derived from DUCC, which are under CC BY-NC-SA 4.0 (`LICENSE-DATA.txt`).

## Citation

Citation details will be added upon publication.
