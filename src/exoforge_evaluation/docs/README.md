# Copyright 2026 Paul-Otto Müller

## SPDX-License-Identifier: Apache-2.0

## exoforge_evaluation

**Metrics and Visualization Framework for Jaw Exoskeleton Evaluation in MuJoCo**

Version: 0.1.0 | License: Apache-2.0 | Author: Paul-Otto Müller

---

## Overview

`exoforge_evaluation` provides tools for evaluating jaw exoskeleton designs using MuJoCo physics simulation:

- **CLI Scripts**: Ready-to-use tools for trajectory tracking, simulation recording, playback, and PID optimization
- **Metric Framework**: Modular metrics for comfort, deformation, stability, kinematics, and actuation
- **Visualization**: Real-time metric heatmaps synchronized with MuJoCo viewer
- **Recording & Playback**: State recording to NPZ/HDF5 with video-player-style controls

---

## Quick Start

```python
import mujoco
from exoforge_evaluation import FlexcompData, MeshVisualizer
from exoforge_evaluation.metrics import FlexcompDisplacementMetric

# Load model and create flexcomp accessor
model = mujoco.MjModel.from_xml_path("jaw_model.xml")
data = mujoco.MjData(model)
flex_data = FlexcompData.from_name(model, data, "mask_flexcomp")
flex_data.reset_rest_positions()

# Create metric and simulate
metric = FlexcompDisplacementMetric(flex_data)
for _ in range(100):
    mujoco.mj_step(model, data)

# Visualize results
result = metric.compute()
print(f"Max displacement: {result.values['max_displacement_mm']:.2f} mm")
MeshVisualizer(cmap="viridis").plot(metric.get_scalar_field())
```

---

## Documentation

| Document | Description |
| ---------- | ------------- |
| [Getting Started](getting-started.md) | Installation, dependencies, and basic setup |
| [CLI Scripts](scripts.md) | Command-line tools for evaluation workflows |
| [API Reference](api-reference.md) | Core, metrics, and visualization APIs |
| [Tutorials](tutorials.md) | Practical examples and workflows |
| [Testing](testing.md) | Test structure and running tests |

---

## CLI Tools

Run trajectory tracking validation (DLS-IK → actuator-length reference):

```bash
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model assets/mjcf/exoskeleton/jaw/jaw_exo_model_rigid_skin_sep_compiled_wo_flex.xml \
    --trajectory data/jaw/jaw_motion_pm_sub.h5 \
    --site _incisal_point \
    --save-reference data/jaw/my_reference.h5 \
    --visualize
```

Record and evaluate a BioRob simulation:

```bash
python -m exoforge_evaluation.scripts.biorob_2026.run --config 3_9_MPa_0_45
```

Playback a recorded simulation:

```bash
python -m exoforge_evaluation.scripts.playback_simulation \
    data/jaw/sim_recording/simulation_recording_jaw_exo_3_9_MPa_0_45.npz \
    assets/mjcf/exoskeleton/jaw/biorob_2026/jaw_exo_model_rigid_skin_sep_compiled_3_9_MPa_0_45.xml \
    --metrics displacement edge_stress

# Or use a YAML config under configs/
python -m exoforge_evaluation.scripts.playback_simulation \
    --config configs/playback_3_9_MPa_0_45.yaml
```

**Playback cache:** decompressed NPZ arrays are stored under `~/.cache/exoforge/` by default (override with `EXOFORGE_CACHE_DIR`). Stale entries (&gt;2 days by mtime) are removed the next time playback starts the cache manager—not by a background job. See the [root README](../../../README.md#playback-cache-decompressed-npz) and [CLI Scripts](scripts.md#playback-cache).

See [CLI Scripts](scripts.md) for complete documentation, and the repository
[root README](../../../README.md) for the full BioRob IK → record → playback workflow.

---

## Package Structure

```
exoforge_evaluation/
├── core/               # Base classes, state management, recording
├── metrics/            # Comfort, deformation, stability, kinematic, actuation
├── visualization/      # MeshVisualizer, SyncedSimulation, MetricViewer
└── scripts/            # CLI entry points
```

---

## License

Apache-2.0 License - See LICENSE file for details.
