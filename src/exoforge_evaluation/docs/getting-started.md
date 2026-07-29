# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# Getting Started

This guide covers installation, dependencies, and basic setup for the `exoforge_evaluation` package within **hybrid-jaw-exo-sim**.

---

## Installation

### From this repository (recommended)

```bash
cd /path/to/hybrid-jaw-exo-sim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export HYBRID_JAW_EXO_SIM_ROOT="$(pwd)"
```

Optional extras: `.[playback]` (Qt UI), `.[jts]` (jaw-tracking-system), `.[all]`.

### Dependencies

The package requires:

| Package | Purpose |
|---------|---------|
| `mujoco==3.4.0` | Physics simulation (pinned) |
| `numpy` | Numerical operations |
| `scipy` | Interpolation, optimization |
| `h5py` | HDF5 trajectory files |
| `pyvista` | 3D mesh visualization |
| `imageio` | Video/GIF export |
| `pyyaml` | Configuration files |

Install manually if needed:

```bash
pip install mujoco numpy scipy h5py pyvista imageio pyyaml
```

---

## Basic Setup

### Imports

```python
# Core components
from exoforge_evaluation import (
    FlexcompData,
    MeshVisualizer,
    BaseMetric,
    MetricResult,
)

# Metrics
from exoforge_evaluation.metrics import (
    FlexcompDisplacementMetric,
    EdgeStrainMetric,
    ContactForceMetric,
    ActuatorForceMetric,
)

# Visualization
from exoforge_evaluation.visualization import (
    SyncedSimulation,
    MetricViewer,
)

# Core utilities
from exoforge_evaluation.core import (
    SimulationRecorder,
    RecordingConfig,
    EvaluationRunner,
    EvaluationConfig,
)
```

### Loading a Model

```python
import mujoco

# Load MuJoCo model
model = mujoco.MjModel.from_xml_path("path/to/model.xml")
data = mujoco.MjData(model)

# Reset to initial state
mujoco.mj_resetData(model, data)
```

### Creating FlexcompData

For deformable body (flexcomp) analysis:

```python
from exoforge_evaluation import FlexcompData

# Create accessor for a named flexcomp
flex_data = FlexcompData.from_name(model, data, "mask_flexcomp")

# IMPORTANT: Capture rest state BEFORE simulation
flex_data.reset_rest_positions()

# Access mesh data
print(f"Vertices: {flex_data.n_vertices}")
print(f"Faces: {flex_data.n_faces}")
print(f"Edges: {flex_data.n_edges}")
```

---

## Running Your First Evaluation

### 1. Compute a Metric

```python
from exoforge_evaluation.metrics import FlexcompDisplacementMetric

# Create metric
metric = FlexcompDisplacementMetric(flex_data)

# Run simulation
for _ in range(500):
    mujoco.mj_step(model, data)

# Compute results
result = metric.compute()
print(f"Max displacement: {result.values['max_displacement_mm']:.3f} mm")
print(f"Mean displacement: {result.values['mean_displacement_mm']:.3f} mm")
```

### 2. Visualize Results

```python
from exoforge_evaluation import MeshVisualizer

# Create visualizer
viz = MeshVisualizer(cmap="viridis", clim=(0, 5))

# Show interactive plot
viz.plot(metric.get_scalar_field())

# Or save to file
viz.plot(metric.get_scalar_field(), save_path="displacement.png")
```

### 3. Export Results

```python
# Export to JSON
json_str = result.to_json()
print(json_str)

# Access as dictionary
data_dict = result.to_dict()
```

---

## Using CLI Scripts

The package provides several command-line scripts for common workflows:

```bash
# Validate actuator tracking
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model model.xml \
    --trajectory trajectory.h5 \
    --site tracking_site \
    --visualize

# Playback recorded simulation
python -m exoforge_evaluation.scripts.playback_simulation \
    recording.npz model.xml
# Decompressed NPZ cache: ~/.cache/exoforge (override with EXOFORGE_CACHE_DIR);
# >2-day-old entries are pruned when playback next opens the cache (not a daemon)

# Optimize PID parameters
python -m exoforge_evaluation.scripts.optimize_pid \
    --model model.xml \
    --reference reference.h5 \
    --site tracking_site
```

See [CLI Scripts](scripts.md) for complete documentation (including [playback cache](scripts.md#playback-cache)).

---

## Next Steps

- [CLI Scripts](scripts.md) - Learn about available command-line tools
- [API Reference](api-reference.md) - Explore the full API
- [Tutorials](tutorials.md) - Follow practical examples
