# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# CLI Scripts Reference

This document provides comprehensive documentation for the command-line scripts in the `exoforge_evaluation` package.

---

## Overview

| Script | Purpose |
|--------|---------|
| [validate_actuator_tracking](#validate_actuator_tracking) | Validate actuator length tracking with PID control |
| [record_and_evaluate](#record_and_evaluate) | Record simulations and compute metrics |
| [playback_simulation](#playback_simulation) | Replay recordings with video-player controls |
| [validate_trajectory_reproduction](#validate_trajectory_reproduction) | Validate full trajectory reproduction pipeline |
| [optimize_pid](#optimize_pid) | Optimize PID parameters using global/local algorithms |
| [visualize_trajectory](#visualize_trajectory) | Visualize and debug trajectory data |
| [material_property_converter](#material_property_converter) | Convert material properties to/from MuJoCo constraints |

---

## validate_actuator_tracking

Validates actuator length tracking by generating references from Cartesian trajectories and tracking them with PID control.

### Workflow

1. Load trajectory from H5 file
2. Solve IK to generate actuator length references (offline)
3. Track references with PID control (online simulation)
4. Report tracking metrics (length error, position error)

### Usage

```bash
# Basic usage
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --visualize

# With custom PID gains
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --kp 100 --ki 10 --kd 20 \
    --output-limits "0.0,1.0"

# Load pre-generated reference (skip IK)
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --load-reference reference.h5

# Track specific actuators only
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --actuator-prefix "muscle_"
```

### Arguments

#### Required

| Argument | Description |
|----------|-------------|
| `--model, -m` | Path to MuJoCo XML model file |
| `--trajectory, -t` | Path to H5 trajectory file |
| `--site, -s` | MuJoCo site name to track (e.g., `incisal_point`) |

#### Trajectory/IK Settings

| Argument | Default | Description |
|----------|---------|-------------|
| `--trajectory-group` | None | Group name within H5 file |
| `--unit-conversion` | 1.0 | Scale factor for trajectory translations |
| `--start-time` | None | Start time in seconds |
| `--end-time` | None | End time in seconds |
| `--ik-max-iterations` | 500 | Maximum IK solver iterations |
| `--ik-tolerance` | 1e-4 | IK convergence tolerance (meters) |
| `--ik-damping` | 1e-4 | Damping factor for DLS IK algorithm |
| `--ik-failure-strategy` | interpolate | How to handle IK failures: `skip`, `interpolate`, `use_best` |
| `--coordinate-transform` | None | Axis remapping (e.g., `0,1,2`) |

#### PID Settings

| Argument | Default | Description |
|----------|---------|-------------|
| `--kp` | 50.0 | Proportional gain |
| `--ki` | 5.0 | Integral gain |
| `--kd` | 10.0 | Derivative gain |
| `--anti-windup` | None | Anti-windup limit (auto-calculated if None) |
| `--derivative-filter-tau` | 0.0 | Derivative filter time constant (0 = disabled) |
| `--error-deadband` | 0.0 | Error deadband (0 = disabled) |
| `--output-limits` | None | Output limits as `min,max` (e.g., `0.0,1.0`) |

#### Tracker Settings

| Argument | Default | Description |
|----------|---------|-------------|
| `--interpolation-kind` | linear | Interpolation: `linear`, `cubic`, `quadratic`, `previous`, `next` |
| `--loop-trajectory` | False | Loop trajectory when time exceeds duration |
| `--no-record-history` | False | Disable tracking history recording |
| `--history-downsample` | 1 | History downsample factor |

#### Simulation Settings

| Argument | Default | Description |
|----------|---------|-------------|
| `--max-duration` | None | Maximum simulation duration (seconds) |
| `--realtime` | 1.0 | Realtime factor (1.0 = realtime) |
| `--init-alignment` | ramp | Alignment strategy: `teleport`, `skip`, `ramp` |
| `--ramp-duration` | 0.3 | Ramp duration when using `--init-alignment=ramp` |

#### Output/Actuator Selection

| Argument | Default | Description |
|----------|---------|-------------|
| `--load-reference` | None | Load pre-generated reference H5 (skips IK) |
| `--save-reference` | None | Save generated reference to H5 |
| `--results-output-path` | None | Save results to JSON file |
| `--visualize, -v` | False | Show MuJoCo viewer |
| `--verbose` | False | Enable verbose logging |
| `--actuators` | None | Comma-separated actuator names |
| `--actuator-prefix` | None | Track actuators with this prefix |

### Output

```
============================================================
Actuator Length Tracking Validation Results
============================================================

Length Tracking:
  Mean error:  0.123 mm
  Max error:   0.456 mm
  RMS error:   0.234 mm

Cartesian Tracking (Site Position):
  Mean error:  0.56 mm
  Max error:   1.23 mm
  RMS error:   0.78 mm

Timing:
  Simulated:   5.00 s
  Wall-clock:  2.34 s
  Realtime:    2.1x

Reference Generation:
  IK success:  98.5%
  Frames:      500 generated, 500 tracked
============================================================
```

---

## record_and_evaluate

Combined pipeline for recording PID-controlled simulations and computing evaluation metrics.

### Configuration

For library use, prefer the explicit-config API in `exoforge_evaluation.pipeline`; its `PipelineConfig` fields are the lowercase names of the module variables below:

```python
from exoforge_evaluation.pipeline import PipelineConfig, run_pipeline

config = PipelineConfig(
    model_path=Path("path/to/model.xml"),
    reference_path=Path("path/to/reference.h5"),
    recording_output_path=Path("path/to/recording.npz"),
    evaluation_output_path=Path("path/to/results.json"),
    pid_kp=75.0, pid_ki=8.0, pid_kd=15.0,
    metrics_to_compute=["tracking_error", "actuator_force", "contact_force"],
)
recording, results = run_pipeline(config)
```

The script itself uses module-level variables for configuration (it snapshots them with `PipelineConfig.from_module` on each call). Import and modify before running:

```python
from exoforge_evaluation.scripts import record_and_evaluate as re

# Configure paths
re.MODEL_PATH = Path("path/to/model.xml")
re.REFERENCE_PATH = Path("path/to/reference.h5")
re.RECORDING_OUTPUT_PATH = Path("path/to/recording.npz")
re.EVALUATION_OUTPUT_PATH = Path("path/to/results.json")

# Configure PID
re.PID_KP = 75.0
re.PID_KI = 8.0
re.PID_KD = 15.0
re.PID_INVERT_ERROR = True

# Configure metrics
re.METRICS_TO_COMPUTE = ["tracking_error", "actuator_force", "contact_force"]

# Run pipeline
results = re.run_pipeline()
```

### Key Configuration Variables

#### Paths

| Variable | Description |
|----------|-------------|
| `MODEL_PATH` | Path to MuJoCo XML model |
| `REFERENCE_PATH` | Path to actuator length reference H5 |
| `TRAJECTORY_PATH` | Path to Cartesian trajectory H5 (if generating reference) |
| `RECORDING_OUTPUT_PATH` | Path for NPZ recording output |
| `EVALUATION_OUTPUT_PATH` | Path for JSON results output |

#### PID Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `PID_KP` | 75.0 | Proportional gain |
| `PID_KI` | 8.0 | Integral gain |
| `PID_KD` | 15.0 | Derivative gain |
| `PID_INVERT_ERROR` | True | Invert error for muscle-like actuators |
| `PID_ANTI_WINDUP_LIMIT` | None | Anti-windup limit |
| `PID_OUTPUT_LIMITS` | (0, 1) | Output clamping limits |

#### Metrics

| Variable | Description |
|----------|-------------|
| `METRICS_TO_COMPUTE` | List of metric names to compute |

Available metrics: `tracking_error`, `actuator_force`, `contact_force`, `displacement`, `strain`, `stress`, `energy`

---

## playback_simulation

Replay recorded simulations with video-player-style controls and optional metric visualization.

### Usage

```bash
# Basic playback with controller
python -m exoforge_evaluation.scripts.playback_simulation \
    recording.npz model.xml

# With metric visualization
python -m exoforge_evaluation.scripts.playback_simulation \
    recording.npz model.xml \
    --metrics displacement stress

# Export video
python -m exoforge_evaluation.scripts.playback_simulation \
    recording.npz model.xml \
    --export-video output.mp4 \
    --fps 30 \
    --resolution 1920x1080

# Export screenshot sequence
python -m exoforge_evaluation.scripts.playback_simulation \
    recording.npz model.xml \
    --export-screenshots "frames/frame_{frame:05d}.png" \
    --frame-range 0:100

# YAML configuration
python -m exoforge_evaluation.scripts.playback_simulation \
    --config playback_config.yaml
```

### Playback cache

Large NPZ recordings are decompressed once into a disk cache so subsequent playback can memory-map the arrays quickly (`AsyncStateLoader` / `CacheManager` in `core/cache_utils.py` and `core/state_reader.py`).

| Setting | Location |
|---------|----------|
| **Default** | `~/.cache/exoforge/` |
| **Override** | Environment variable `EXOFORGE_CACHE_DIR` |

Cache keys include the source file path and modification time. Entries older than **2 days** (by filesystem mtime) are deleted when a `CacheManager` is next constructed (e.g. starting playback)—there is no background cleanup daemon. Reusing a cache entry refreshes its mtime. Clear manually with `rm -rf ~/.cache/exoforge` (or `$EXOFORGE_CACHE_DIR`).

### Arguments

#### Required

| Argument | Description |
|----------|-------------|
| `recording` | Path to NPZ recording file |
| `model` | Path to MuJoCo XML model file |

#### Playback Settings

| Argument | Default | Description |
|----------|---------|-------------|
| `--base-fps` | 30.0 | Base playback rate |
| `--viz-fps` | 30.0 | Visualization update rate |
| `--loop` | False | Loop playback continuously |
| `--fast-replay` | True | Use fast replay mode (mj_kinematics only) |
| `--no-controller` | False | Hide video-player controller |
| `--camera` | None | Camera name for rendering |
| `--auto-clim` | False | Auto-compute color limits from data |

#### Metrics

| Argument | Description |
|----------|-------------|
| `--metrics` | Space-separated metric names: `displacement`, `edge_strain`, `edge_stress`, `element_strain`, `element_stress`, `deformation_energy`, `contact_force`, `pressure_distribution` |

#### Export Options

| Argument | Description |
|----------|-------------|
| `--export-video` | Export video to file (MP4, GIF) |
| `--export-screenshots` | Export screenshot sequence (pattern with `{frame}`) |
| `--fps` | Export frame rate |
| `--resolution` | Export resolution (e.g., `1920x1080`) |
| `--frame-range` | Frame range for export (e.g., `0:100`) |

### Keyboard Controls

| Key | Action |
|-----|--------|
| `Space` | Play/Pause |
| `←` / `→` | Step backward/forward |
| `[` / `]` | Decrease/Increase speed |
| `R` | Reset to beginning |
| `Q` | Quit |
| `S` | Screenshot |

### YAML Configuration

```yaml
# playback_config.yaml
recording: path/to/recording.npz
model: path/to/model.xml

playback:
  base_fps: 30.0
  viz_fps: 30.0
  loop: false
  fast_replay: true
  camera: front_view

metrics:
  - name: displacement
    colormap: viridis
    clim: [0, 5]
  - name: edge_stress
    colormap: coolwarm

export:
  video: output.mp4
  fps: 30
  resolution: [1920, 1080]
```

---

## validate_trajectory_reproduction

Validates the full trajectory reproduction pipeline including IK, force distribution, and controller execution.

### Usage

```bash
# Basic feedforward validation
python -m exoforge_evaluation.scripts.validate_trajectory_reproduction \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point

# With PID feedback
python -m exoforge_evaluation.scripts.validate_trajectory_reproduction \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --controller-mode feedforward_pid \
    --kp 100 --ki 10 --kd 20

# With visualization and recording
python -m exoforge_evaluation.scripts.validate_trajectory_reproduction \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --visualize \
    --record-path validation.mp4

# YAML configuration
python -m exoforge_evaluation.scripts.validate_trajectory_reproduction \
    --config validation_config.yaml
```

### Arguments

#### Required

| Argument | Description |
|----------|-------------|
| `--model` | Path to MuJoCo XML model file |
| `--trajectory` | Path to H5 trajectory file |
| `--site` | MuJoCo site name to track |

#### Trajectory Settings

| Argument | Default | Description |
|----------|---------|-------------|
| `--trajectory-group` | None | Group name within H5 file |
| `--unit-conversion` | 1.0 | Scale factor for translations |
| `--coordinate-transform` | None | Axis remapping (e.g., `2,0,1`) |
| `--start-time` | None | Start time in seconds |
| `--end-time` | None | End time in seconds |

#### IK Settings

| Argument | Default | Description |
|----------|---------|-------------|
| `--ik-algorithm` | DLS | Algorithm: `DLS`, `SDLS`, `SVD_SMOOTH`, `LBFGSB` |
| `--ik-max-iterations` | 100 | Maximum iterations per solve |
| `--ik-tolerance` | 1e-4 | Position tolerance (meters) |
| `--ik-damping` | 1e-4 | Damping factor for DLS |

#### Force Distribution

| Argument | Default | Description |
|----------|---------|-------------|
| `--distributor-type` | static_optimization | Type: `pseudo_inverse`, `qp`, `static_optimization` |
| `--regularization` | 1e-8 | Numerical regularization |

#### Controller Settings

| Argument | Default | Description |
|----------|---------|-------------|
| `--controller-mode` | feedforward | Mode: `feedforward`, `feedforward_pid`, `closed_loop_pid` |
| `--kp` | 100.0 | Proportional gain |
| `--ki` | 10.0 | Integral gain |
| `--kd` | 20.0 | Derivative gain |

#### Simulation/Output

| Argument | Default | Description |
|----------|---------|-------------|
| `--max-duration` | None | Maximum duration (seconds) |
| `--realtime-factor` | 1.0 | Realtime factor |
| `--visualize` | False | Show MuJoCo viewer |
| `--record-path` | None | Video output path |
| `--verbose` | False | Verbose logging |

---

## optimize_pid

Optimizes PID controller parameters using global or local optimization algorithms.

### Supported Algorithms

| Method | Type | Description |
|--------|------|-------------|
| `de1220` | Global | Self-adaptive differential evolution (requires pygmo) |
| `differential-evolution` | Global | Scipy differential evolution |
| `dual-annealing` | Global | Scipy dual annealing |
| `nelder-mead` | Local | Simplex method |
| `powell` | Local | Powell's method |
| `l-bfgs-b` | Local | Limited-memory BFGS with bounds |

### Usage

```bash
# Global optimization (default)
python -m exoforge_evaluation.scripts.optimize_pid \
    --model jaw_model.xml \
    --reference muscle_reference.h5 \
    --site incisal_point \
    --output optimized_pid.json

# Local optimization from initial guess
python -m exoforge_evaluation.scripts.optimize_pid \
    --model jaw_model.xml \
    --reference muscle_reference.h5 \
    --site incisal_point \
    --method nelder-mead \
    --kp 50 --ki 5 --kd 10

# Parallel global search
python -m exoforge_evaluation.scripts.optimize_pid \
    --model jaw_model.xml \
    --reference muscle_reference.h5 \
    --site incisal_point \
    --method de1220 \
    --population 50 \
    --max-evals 2000 \
    --workers 4 \
    --verbose
```

### Arguments

#### Required

| Argument | Description |
|----------|-------------|
| `--model` | Path to MuJoCo XML model file |
| `--reference` | Path to muscle length reference H5 file |
| `--site` | MuJoCo site name to track |

#### Optimization

| Argument | Default | Description |
|----------|---------|-------------|
| `--method` | de1220 | Optimization method |
| `--population` | 20 | Population size (evolutionary algorithms) |
| `--max-evals` | 1000 | Maximum function evaluations |
| `--tolerance` | 1e-6 | Convergence tolerance |
| `--seed` | None | Random seed |
| `--workers` | 1 | Parallel workers |

#### Initial Parameters

| Argument | Description |
|----------|-------------|
| `--kp` | Initial proportional gain |
| `--ki` | Initial integral gain |
| `--kd` | Initial derivative gain |

#### Objective

| Argument | Default | Description |
|----------|---------|-------------|
| `--metric` | mse-length | Objective metric: `mse-length`, `rmse-length`, `mae-length`, `max-length`, `mse-position`, `rmse-position`, `mae-position`, `max-position`, `composite` |
| `--control-weight` | 0.0 | Control effort penalty weight |
| `--smoothness-weight` | 0.0 | Control smoothness penalty weight |
| `--space` | muscle | Parameter space preset: `muscle`, `joint`, `minimal` |

#### Output

| Argument | Description |
|----------|-------------|
| `--output, -o` | Output JSON file path |
| `--verbose, -v` | Enable verbose output |

### Output

```json
{
  "pid_config": {
    "kp": 82.5,
    "ki": 9.3,
    "kd": 18.7,
    "anti_windup_limit": 0.15
  },
  "objective_value": 0.00023,
  "iterations": 847,
  "converged": true
}
```

---

## visualize_trajectory

Visualizes loaded trajectories in MuJoCo for debugging coordinate transforms and trajectory processing.

### Usage

```bash
# Basic visualization
python -m exoforge_evaluation.scripts.visualize_trajectory \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point

# With coordinate transform
python -m exoforge_evaluation.scripts.visualize_trajectory \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --coordinate-transform 2,0,1

# Animate through trajectory
python -m exoforge_evaluation.scripts.visualize_trajectory \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --animate \
    --speed 0.5

# Time slicing
python -m exoforge_evaluation.scripts.visualize_trajectory \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --start-time 1.0 \
    --end-time 5.0
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | Required | Path to MuJoCo XML model |
| `--trajectory` | Required | Path to H5 trajectory file |
| `--site` | Required | MuJoCo site name to track |
| `--trajectory-group` | None | Group name within H5 file |
| `--unit-conversion` | 1.0 | Scale factor for translations |
| `--coordinate-transform` | None | Axis remapping (e.g., `2,0,1`) |
| `--trajectory-offset` | None | Position offset `x,y,z` in meters |
| `--start-time` | None | Start time in seconds |
| `--end-time` | None | End time in seconds |
| `--animate` | False | Animate through trajectory |
| `--speed` | 1.0 | Animation speed multiplier |
| `--point-size` | 0.002 | Trajectory point radius |
| `--max-points` | 500 | Maximum points to display |

### Features

- Shows trajectory points as colored spheres
- Draws path lines connecting points
- Highlights start (green) and end (red) points
- Shows tracking site position for reference
- Color-codes points by IK convergence status (if computed)

---

## material_property_converter

Bidirectional conversion between continuum material properties and MuJoCo constraint parameters.

### Conversion Modes

| Mode | Input | Output |
|------|-------|--------|
| `to-constraint` | Young's modulus E, thickness | solref (stiffness, damping) |
| `to-continuum` | solref, thickness | Young's modulus E, Poisson ratio ν |

### Usage

```bash
# Convert Young's modulus to constraint parameters
python -m exoforge_evaluation.scripts.material_property_converter \
    to-constraint \
    --youngs-modulus 1e6 \
    --thickness 0.002 \
    --dim 2

# Convert constraint parameters to continuum
python -m exoforge_evaluation.scripts.material_property_converter \
    to-continuum \
    --solref -1000,-63.2 \
    --thickness 0.002 \
    --dim 2

# With mesh quality from model
python -m exoforge_evaluation.scripts.material_property_converter \
    to-constraint \
    --youngs-modulus 1e6 \
    --thickness 0.002 \
    --dim 2 \
    --model model.xml \
    --flex-name face_flex

# Manual mesh quality factors
python -m exoforge_evaluation.scripts.material_property_converter \
    to-constraint \
    --youngs-modulus 1e6 \
    --thickness 0.002 \
    --dim 2 \
    --chi-e 0.95 \
    --chi-nu 0.90
```

### Arguments

#### to-constraint Mode

| Argument | Description |
|----------|-------------|
| `--youngs-modulus` | Young's modulus in Pa |
| `--thickness` | Element thickness in meters |
| `--dim` | Dimension: `2` (shell) or `3` (solid) |
| `--damping-ratio` | Damping ratio (default: 1.0) |
| `--target-poisson` | Target Poisson ratio (if applicable) |

#### to-continuum Mode

| Argument | Description |
|----------|-------------|
| `--solref` | MuJoCo solref as `stiffness,damping` |
| `--thickness` | Element thickness in meters |
| `--dim` | Dimension: `2` (shell) or `3` (solid) |

#### Mesh Quality (Optional)

| Argument | Description |
|----------|-------------|
| `--model` | MuJoCo model path (to compute mesh quality) |
| `--flex-name` | Flexcomp name in model |
| `--chi-e` | Manual mesh quality factor for E |
| `--chi-nu` | Manual mesh quality factor for ν |

### Output Example

```
============================================================
CONTINUUM → CONSTRAINT CONVERSION
============================================================

📥 Input:
   Young's modulus E = 1 MPa
   Element dimension = 2D (triangular shell)

📤 Output:
   Edge stiffness k = 2 kN/m
   Damping coefficient b = 31.6 N·s/m
   Damping ratio ζ = 1.00
   Time constant τ = 63.25 ms

📊 Effective Poisson ratio:
   ν_eff ≈ 1/3 = 0.3333
   (Lattice-intrinsic, cannot be independently controlled)

🔧 MuJoCo solref (choose one format):
   Direct stiffness:  solref="-2000 -31.6"
   Timeconst/damping: solref="0.06325 1.0"
============================================================
```

---

## Common Patterns

### Typical Workflow

```bash
# 1. Visualize trajectory to verify coordinate transforms
python -m exoforge_evaluation.scripts.visualize_trajectory \
    --model model.xml --trajectory traj.h5 --site site_name

# 2. Validate actuator tracking
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model model.xml --trajectory traj.h5 --site site_name \
    --save-reference reference.h5 --visualize

# 3. Optimize PID parameters
python -m exoforge_evaluation.scripts.optimize_pid \
    --model model.xml --reference reference.h5 --site site_name \
    --output optimized.json

# 4. Record and evaluate with optimized PID
# (Configure record_and_evaluate.py with optimized values)

# 5. Playback and export video
python -m exoforge_evaluation.scripts.playback_simulation \
    recording.npz model.xml \
    --metrics displacement stress \
    --export-video evaluation.mp4
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `HYBRID_JAW_EXO_SIM_ROOT` | Repository root for resolving relative paths in scripts/YAML |
| `EXOFORGE_CACHE_DIR` | Playback NPZ decompression cache (default: `~/.cache/exoforge`) |
| `MUJOCO_GL` | OpenGL backend: `egl`, `osmesa`, `glfw` |
| `MUJOCO_LOG_PATH` | Path for MuJoCo log files |

---

## See Also

- [Getting Started](getting-started.md) - Installation and basic setup
- [API Reference](api-reference.md) - Programmatic API documentation
- [Tutorials](tutorials.md) - Practical workflow examples
