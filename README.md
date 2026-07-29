<a href="#"><img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&style=for-the-badge" /></a>
<a href="https://paulotto.github.io/projects/hybrid-jaw-exo-biorob/"><img src="https://img.shields.io/badge/Website-Hybrid_Jaw_Exo_Sim-color?style=for-the-badge&color=rgb(187%2C38%2C73)" /></a>

# Hybrid Jaw Exo Sim

Open-source **MuJoCo 3.4.0** framework for a hybrid rigid–soft jaw exoskeleton: biomechanical jaw model, compliant facial mask, four-tendon actuation, DLS-IK + PID control, and evaluation metrics.

This repository accompanies:

> P.-O. Müller and O. von Stryk, *Design and Modeling of a Novel Active Hybrid Exoskeleton for Jaw Motion Assistance*, IEEE BioRob 2026.

Authors: Paul-Otto Müller, Oskar von Stryk — Simulation, Systems Optimization and Robotics Group, TU Darmstadt.

Version: 0.1.0 | License: Apache-2.0

---

<p align="center">
  <video src="https://github.com/user-attachments/assets/5dcbaf42-6bec-4879-a4ab-13c70d48b7ad" controls autoplay loop muted playsinline width="100%">
    Your browser does not support the video tag. <a href=".resources/jaw_exo_17_4_MPa_0_46_all_act_white.mp4">Download the demo</a>.
  </video>
  <br />
  <em>Playback of the TPU (E = 17.4 MPa, v = 0.46) all-actuator BioRob configuration</em>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src=".resources/jaw_exo_model_overview.png" alt="Hybrid jaw exoskeleton MuJoCo model overview" width="100%" />
      <br />
      <em>Overview of the proposed hybrid rigid-soft jaw exoskeleton design integrated into the MuJoCo simulation framework, showing the rigid chin cup, the soft facial mask, the skin collision mesh, the tendon actuation system, and the integrated biomechanical jaw model. Only the facial part is deformable, while the head fixture is rigid. Intricate tendon routing along the head fixture is omitted during simulations for simplicity. Two tendons assist jaw opening, and two tendons assist jaw closing. Both opening and closing tendons are used for lateral jaw movements. Blue dotted lines indicate possible tendon paths, and white circles represent potential motors for tendon actuation.</em>
    </td>
    <td align="center" width="50%">
      <img src=".resources/jaw_plus_kin_model.png" alt="Jaw kinematic model" width="100%" />
      <br />
      <em>(left) Biomechanical jaw model in MuJoCo (bones: gray; muscles: red; ligaments: green); incisal point (red dot) used for tracking. (right) Schematic four-tendon coupling to the chin cup and head/neck fixture: closing tendons (blue) and opening tendons (red), left and right. Symmetric activation produces opening/closing; lateral motion arises from left-right differential actuation. Four actuator inputs act on a 5-DOF jaw model (underactuated); mask compliance (not shown) and series-elastic tendon actuators accommodate small misalignments.</em>
    </td>
  </tr>
</table>

---

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Install](#install)
- [Quick start](#quick-start)
- [Typical workflow](#typical-workflow)
- [IK reference trajectory creation](#ik-reference-trajectory-creation)
- [Record and evaluate (BioRob 2026)](#record-and-evaluate-biorob-2026)
- [Playback of recorded experiments](#playback-of-recorded-experiments)
- [Package layout](#package-layout)
- [Documentation](#documentation)
- [Tests and integrity](#tests-and-integrity)
- [Citation](#citation)
- [License](#license)
- [Partial Funding](#partial-funding)

---

## Features

- Hybrid rigid–soft MuJoCo models (TPU / silicone mask materials)
- Actuator-length PID tracking and damped least-squares (DLS) IK
- Recording, playback, and modular metrics (tracking, contact/pressure, soft-body stress/strain, actuation)
- Six BioRob 2026 evaluation configurations (2 materials × muscle / tendon / combined modes)
- CLI tools for reference generation, recording, playback, PID optimization, and trajectory debugging

## Requirements

- Python ≥ 3.10
- MuJoCo **3.4.0** (pinned)

Optional extras:

| Extra                         | Purpose                                                               |
| ----------------------------- | --------------------------------------------------------------------- |
| `playback`                    | Qt video-player UI for `playback_simulation`                          |
| `jts` / `jaw-tracking-system` | Only if regenerating Cartesian trajectories from raw optical tracking |
| `dev`                         | pytest and related test tooling                                       |

## Install

```bash
git clone https://github.com/paulotto/hybrid-jaw-exo-sim.git
cd hybrid-jaw-exo-sim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

For interactive playback with the Qt controller:

```bash
pip install -e ".[dev,playback]"
```

Override the repository root if needed:

```bash
export HYBRID_JAW_EXO_SIM_ROOT="$(pwd)"
```

Optional: put the playback NPZ decompression cache somewhere other than `~/.cache/exoforge`:

```bash
export EXOFORGE_CACHE_DIR="$(pwd)/.cache/exoforge"
```

Paths in scripts and YAML configs resolve relative to this root (or via `_repo_paths`).

## Quick start

Load a BioRob model:

```python
import mujoco
from exoforge_evaluation.scripts._repo_paths import mjcf_jaw, repo_root

model = mujoco.MjModel.from_xml_path(
    str(mjcf_jaw() / "biorob_2026" / "jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml")
)
data = mujoco.MjData(model)
print(repo_root(), model.nq, model.nv)
```

Minimal metric example (same style as the evaluation package docs):

```python
import mujoco
from exoforge_evaluation import FlexcompData, MeshVisualizer
from exoforge_evaluation.metrics import FlexcompDisplacementMetric
from exoforge_evaluation.scripts._repo_paths import mjcf_jaw

model = mujoco.MjModel.from_xml_path(
    str(mjcf_jaw() / "biorob_2026" / "jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml")
)
data = mujoco.MjData(model)
flex_data = FlexcompData.from_name(model, data, "jaw_exo_mask_flexcomp")
flex_data.reset_rest_positions()

metric = FlexcompDisplacementMetric(flex_data)
for _ in range(100):
    mujoco.mj_step(model, data)

result = metric.compute()
print(f"Max displacement: {result.values['max_displacement_mm']:.2f} mm")
MeshVisualizer(cmap="viridis").plot(metric.get_scalar_field())
```

---

## Typical workflow

End-to-end pipeline used for the BioRob experiments (mirrors the evaluation [CLI Scripts](src/exoforge_evaluation/docs/scripts.md) “Typical Workflow”):

```text
Qualisys optical capture (.mat)              ← original recorded data (not in this repo)
        │
        ▼
 jaw-tracking-system (JTS) processing        ← landmark poses, smoothing, sub-experiments
        │
        ▼
 Cartesian jaw motion H5                     ← e.g. data/jaw/jaw_motion_pm_sub.h5
        │
        ▼
 DLS-IK → actuator-length reference H5       ← validate_actuator_tracking
        │
        ▼
 PID tracking + record sim (NPZ) + metrics   ← biorob_2026.run / record_and_evaluate
        │
        ▼
 Interactive / video playback                ← playback_simulation
```

| Step | Tool                                                                   | Role                                                       |
| ---- | ---------------------------------------------------------------------- | ---------------------------------------------------------- |
| 0    | [jaw-tracking-system](https://github.com/paulotto/jaw_tracking_system) | Process Qualisys `.mat` → Cartesian H5 (outside this repo) |
| 1    | `visualize_trajectory`                                                 | Inspect Cartesian motion / coordinate frames               |
| 2    | `validate_actuator_tracking`                                           | Offline DLS-IK → length references; optional PID check     |
| 3    | `optimize_pid`                                                         | Optional gain search on a saved reference                  |
| 4    | `biorob_2026.run` / `record_and_evaluate`                              | Full soft-mask recording + metric evaluation               |
| 5    | `playback_simulation`                                                  | Replay NPZ with metrics / export video                     |

### Data under `data/jaw/`

| File                                                     | Role                                                                                                                                                    |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `jaw_motion_pm_sub.h5`                                   | **Processed** ([jaw-tracking-system](https://github.com/paulotto/jaw_tracking_system)) Cartesian landmark motion (IK input)—not raw Motion Capture Data |
| `jaw_exo_ref_sub_skip_y_hinge_18_deg_ik_best.h5`         | Tendon (+ muscle) actuator-length reference (from DLS-IK)                                                                                               |
| `jaw_ref_sub_skip_y_hinge_18_deg_ik_best.h5`             | Muscles-only reference                                                                                                                                  |
| `jaw_exo_ref_sub_skip_all_act_y_hinge_18_deg_ik_best.h5` | All-actuators reference                                                                                                                                 |
| `evaluation_results/*.json`                              | Paper baseline metric summaries                                                                                                                         |
| `sim_recording/*.npz`                                    | Simulation recordings (produced by step 4; not shipped)                                                                                                 |

---

## IK reference trajectory creation

References are **actuator length** time series used by the PID length tracker. They are generated offline from a **processed** Cartesian site trajectory (incisal point)—e.g. `jaw_motion_pm_sub.h5`—via damped least-squares IK, matching the paper (λ = 10⁻⁴, ‖e‖ < 10⁻⁴ m), then saved as H5 for reuse.

### What happens

1. Load processed Cartesian trajectory from H5 (`jaw_motion_pm_sub.h5` or equivalent; see [Data under](#data-under-datajaw) `data/jaw/` above).
2. Solve DLS-IK on the tracking site (default `_incisal_point`) for each frame.
3. Map IK joint/qpos solutions to **actuator lengths** for the selected actuators (tendons, muscles, or both).
4. Optionally track online with PID to validate; save the reference with `--save-reference`.

Use the **wo-flex** (rigid) model for fast IK; soft-mask models are for the later recording step.

### Generate / regenerate a reference

```bash
# From Cartesian motion → IK lengths; save reference H5
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model assets/mjcf/exoskeleton/jaw/jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml \
    --trajectory data/jaw/jaw_motion_pm_sub.h5 \
    --site _incisal_point \
    --actuators motor_close_left,motor_close_right,motor_open_left,motor_open_right \
    --ik-damping 1e-4 \
    --ik-tolerance 1e-4 \
    --ik-failure-strategy interpolate \
    --save-reference data/jaw/jaw_exo_ref_sub_skip_y_hinge_18_deg_ik_best.h5 \
    --visualize
```

Skip IK and only validate PID against an existing reference:

```bash
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model assets/mjcf/exoskeleton/jaw/jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml \
    --trajectory data/jaw/jaw_motion_pm_sub.h5 \
    --site _incisal_point \
    --load-reference data/jaw/jaw_exo_ref_sub_skip_y_hinge_18_deg_ik_best.h5 \
    --kp 200 --ki 50 --kd 20 \
    --visualize
```

Inspect the Cartesian path before IK:

```bash
python -m exoforge_evaluation.scripts.visualize_trajectory \
    --model assets/mjcf/exoskeleton/jaw/jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml \
    --trajectory data/jaw/jaw_motion_pm_sub.h5 \
    --site _incisal_point
```

Key IK CLI options (see [scripts.md](src/exoforge_evaluation/docs/scripts.md#validate_actuator_tracking)):

| Flag                    | Default       | Meaning                             |
| ----------------------- | ------------- | ----------------------------------- |
| `--ik-damping`          | `1e-4`        | DLS damping λ                       |
| `--ik-tolerance`        | `1e-4`        | Convergence tolerance [m]           |
| `--ik-max-iterations`   | `500`         | Max iterations per frame            |
| `--ik-failure-strategy` | `interpolate` | `skip` / `interpolate` / `use_best` |
| `--save-reference`      | —             | Write actuator-length H5            |
| `--load-reference`      | —             | Skip IK; load existing H5           |

Programmatic API (same package as in the evaluation docs / tutorials):

```python
from pathlib import Path
from exoforge_control.tracking import ReferenceGeneratorConfig
from exoforge_evaluation.scripts.validate_actuator_tracking import (
    TrackingValidationConfig,
    validate_actuator_tracking,
)

config = TrackingValidationConfig(
    model_path=Path("assets/mjcf/exoskeleton/jaw/jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml"),
    trajectory_path=Path("data/jaw/jaw_motion_pm_sub.h5"),
    site_name="_incisal_point",
    reference_config=ReferenceGeneratorConfig(
        max_iterations=500,
        tolerance=1e-4,
        damping=1e-4,
    ),
    save_reference_path=Path("data/jaw/my_reference.h5"),
)
results = validate_actuator_tracking(config)
print(f"IK success rate: {results.ik_success_rate * 100:.1f}%")
```

---

## Record and evaluate (BioRob 2026)

After a reference H5 exists, run the soft-mask simulation with PID length tracking, record state to NPZ, and compute metrics (tracking, contact/pressure, soft-body strain/stress, actuation, stability).

Six paper configurations (2 materials × 3 actuation modes). Full runs take **hours** on CPU -- see the paper for wall-clock notes.

```bash
python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45
python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45_only_muscle
python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45_all_act
python -m exoforge_evaluation.scripts.biorob_2026.run --config 17_4_MPa_0_46
python -m exoforge_evaluation.scripts.biorob_2026.run --config 17_4_MPa_0_46_only_muscle
python -m exoforge_evaluation.scripts.biorob_2026.run --config 17_4_MPa_0_46_all_act
```

Recording is **headless by default**. Add `--visualize` for a live MuJoCo viewer (much slower). Ctrl+C saves a partial recording under `data/jaw/sim_recording/*_partial.npz`.

| Config                        | Material                   | Actuation         | Reference H5 (under `data/jaw/`)  |
| ----------------------------- | -------------------------- | ----------------- | --------------------------------- |
| `3_9_MPa_0_45`                | silicone E=3.9 MPa, ν=0.45 | 4 tendons         | `jaw_exo_ref_…18_deg_ik_best.h5`  |
| `…_only_muscle`               | same                       | 24 muscles        | `jaw_ref_…18_deg_ik_best.h5`      |
| `…_all_act`                   | same                       | tendons + muscles | `jaw_exo_ref_…all_act…ik_best.h5` |
| `17_4_MPa_0_46`               | TPU E=17.4 MPa, ν=0.46     | 4 tendons         | `jaw_exo_ref_…18_deg_ik_best.h5`  |
| `…_only_muscle` / `…_all_act` | same                       | as above          | matching refs                     |

Outputs (created under `data/jaw/`):

- `sim_recording/simulation_recording_jaw_exo_<config>.npz`
- `evaluation_results/evaluation_results_jaw_exo_<config>.json`

Thin wrappers: `scripts/biorob_2026/`. Equivalent low-level API: configure `exoforge_evaluation.scripts.record_and_evaluate` module variables, then call `run_pipeline()` (see [scripts.md](src/exoforge_evaluation/docs/scripts.md#record_and_evaluate)).

---

## Playback of recorded experiments

Replay an NPZ recording with video-player-style controls and optional metric heatmaps—same CLI described in the evaluation package docs.

### Basic CLI

```bash
# Interactive playback
python -m exoforge_evaluation.scripts.playback_simulation \
    data/jaw/sim_recording/simulation_recording_jaw_exo_3_9_MPa_0_45.npz \
    assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml

# With soft-body / contact metrics
python -m exoforge_evaluation.scripts.playback_simulation \
    data/jaw/sim_recording/simulation_recording_jaw_exo_3_9_MPa_0_45.npz \
    assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml \
    --metrics displacement edge_stress pressure_distribution

# Export video
python -m exoforge_evaluation.scripts.playback_simulation \
    data/jaw/sim_recording/simulation_recording_jaw_exo_3_9_MPa_0_45.npz \
    assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml \
    --metrics displacement edge_stress \
    --export-video evaluation.mp4 \
    --fps 30 \
    --resolution 1920x1080
```

### YAML configs (recommended for BioRob)

Ready-made configs live under `[configs/](configs/)`:

```bash
python -m exoforge_evaluation.scripts.playback_simulation \
    --config configs/playback_3_9_MPa_0_45.yaml

python -m exoforge_evaluation.scripts.playback_simulation \
    --config configs/playback_17_4_MPa_0_46.yaml
```

Relative paths in YAML resolve against `HYBRID_JAW_EXO_SIM_ROOT`. CLI flags override the config file.

### Playback cache (decompressed NPZ)

On first load, `playback_simulation` decompresses the recording NPZ into a **disk cache** for fast memory-mapped reloads on later runs. Console messages will say either `Loaded from cache (fast)` or `Decompressed and cached for future runs`.

| Setting      | Location                                  |
| ------------ | ----------------------------------------- |
| **Default**  | `~/.cache/exoforge/`                      |
| **Override** | Set `EXOFORGE_CACHE_DIR` to any directory |

Entries are keyed by a hash of the source NPZ path and its modification time (so editing the recording invalidates the cache). Entries older than **2 days** (by filesystem mtime) are removed **when playback next starts** and constructs the cache manager -- not by a background job. Reusing an entry updates its mtime and resets that clock. To force a rebuild, delete the relevant subdirectory under the cache root, or wipe the whole cache:

```bash
# Default location
rm -rf ~/.cache/exoforge

# Or if you overrode the path
rm -rf "$EXOFORGE_CACHE_DIR"
```

### Keyboard controls

| Key       | Action                    |
| --------- | ------------------------- |
| `Space`   | Play / Pause              |
| `←` / `→` | Step backward / forward   |
| `[` / `]` | Decrease / increase speed |
| `R`       | Reset to beginning        |
| `S`       | Screenshot                |
| `Q`       | Quit                      |

Available `--metrics` names include: `displacement`, `edge_strain`, `edge_stress`, `element_strain`, `element_stress`, `deformation_energy`, `contact_force`, `pressure_distribution`.

Full options: [playback_simulation](src/exoforge_evaluation/docs/scripts.md#playback_simulation) in the evaluation docs.

---

## Package layout

| Path                             | Contents                                                   |
| -------------------------------- | ---------------------------------------------------------- |
| `src/exoforge_control/`          | PID, tracking, IK / inverse pipelines                      |
| `src/exoforge_evaluation/`       | Metrics, recording, playback, CLI scripts                  |
| `assets/mjcf/`, `assets/meshes/` | BioRob models and meshes                                   |
| `data/jaw/`                      | Cartesian motion, IK references, baseline JSON, recordings |
| `configs/`                       | Playback YAML configs                                      |
| `scripts/biorob_2026/`           | Thin wrappers for paper configs                            |
| `tools/`                         | License headers + release integrity checker                |

## Documentation

Package-level docs (install, API, tutorials, testing):

| Document                                                           | Description                       |
| ------------------------------------------------------------------ | --------------------------------- |
| [Evaluation overview](src/exoforge_evaluation/docs/README.md)      | Package features and quick start  |
| [Getting Started](src/exoforge_evaluation/docs/getting-started.md) | Installation and basic setup      |
| [CLI Scripts](src/exoforge_evaluation/docs/scripts.md)             | Full CLI reference                |
| [API Reference](src/exoforge_evaluation/docs/api-reference.md)     | Core, metrics, visualization APIs |
| [Tutorials](src/exoforge_evaluation/docs/tutorials.md)             | Practical workflows               |
| [Testing](src/exoforge_evaluation/docs/testing.md)                 | Test layout and how to run tests  |

## Tests and integrity

```bash
python tools/check_release_integrity.py
pytest -m "not slow"
```

## Citation

See [CITATION.cff](CITATION.cff) and [CITATION.bib](CITATION.bib).

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE) (includes ArtiSynth / dynjaw bone-mesh attribution).

## Partial Funding

DFG Research Training Group 2761 LokoAssist (Grant no. 450821862).

---

For more information, see the [project website](https://paulotto.github.io/projects/hybrid-jaw-exo-biorob/).
