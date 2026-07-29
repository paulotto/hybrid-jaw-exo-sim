# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# API Reference

This document provides API reference for the `exoforge_evaluation` package modules.

---

## Quick Imports

```python
# Core
from exoforge_evaluation import (
    BaseMetric,
    MetricResult,
    FlexcompData,
    MeshVisualizer,
    TrajectoryLoader,
    TrajectoryData,
)

# Metrics
from exoforge_evaluation.metrics import (
    FlexcompDisplacementMetric,
    EdgeStrainMetric,
    EdgeStressMetric,
    ContactForceMetric,
    ActuatorForceMetric,
    TrackingErrorMetric,
)

# Visualization
from exoforge_evaluation.visualization import (
    SyncedSimulation,
    SyncedPlayback,
    MetricViewer,
    VideoRecorder,
)

# Core utilities
from exoforge_evaluation.core import (
    SimulationRecorder,
    RecordingConfig,
    EvaluationRunner,
    StateRecorder,
    StateReader,
)
```

---

## Core Module

### BaseMetric

Abstract base class for all evaluation metrics.

```python
from exoforge_evaluation.core import BaseMetric, MetricResult

class MyMetric(BaseMetric):
    name = "my_metric"
    description = "Measures custom property"
    units = "mm"

    def compute(self, model, data) -> MetricResult:
        value = compute_something(model, data)
        return MetricResult(
            name=self.name,
            values={"value": value},
            units=self.units,
        )
```

#### Class Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Unique metric identifier |
| `description` | `str` | Human-readable description |
| `units` | `str` | Units string (e.g., "N", "mm", "%") |

#### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `compute(model, data)` | `MetricResult` | Compute metric for current state |
| `compute_batch(model, data, qpos_array)` | `List[MetricResult]` | Batch computation over states |
| `aggregate(results)` | `MetricResult` | Combine results into summary |

---

### MetricResult

Container for metric computation results.

```python
from exoforge_evaluation.core import MetricResult

result = MetricResult(
    name="displacement",
    values={
        "max_displacement_mm": 2.34,
        "mean_displacement_mm": 0.89,
        "per_vertex": displacement_array,  # numpy array
    },
    units="mm",
    description="Vertex displacement from rest",
    metadata={"timestamp": 1.234},
)

# Export
json_str = result.to_json()
dict_data = result.to_dict()

# Save to file
result.save("results.json")
```

#### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Metric identifier |
| `values` | `dict[str, Any]` | Computed values (scalars, arrays) |
| `units` | `str` | Units string |
| `description` | `str` | Human-readable description |
| `metadata` | `dict[str, Any]` | Additional context |

---

### FlexcompData

Cached accessor for MuJoCo flex (deformable body) mesh data.

```python
import mujoco
from exoforge_evaluation import FlexcompData

model = mujoco.MjModel.from_xml_path("model.xml")
data = mujoco.MjData(model)

# Create from flex name
flex_data = FlexcompData.from_name(model, data, "mask_flexcomp")

# IMPORTANT: Capture rest state before simulation
flex_data.reset_rest_positions()

# Access mesh data
vertices = flex_data.get_vertices()      # (N, 3) current positions
rest = flex_data.get_rest_positions()    # (N, 3) rest positions
faces = flex_data.get_faces()            # (F, 3) face connectivity
edges = flex_data.get_edges()            # (E, 2) edge connectivity
pv_faces = flex_data.get_faces_pyvista() # PyVista format

# Properties
print(f"Vertices: {flex_data.n_vertices}")
print(f"Faces: {flex_data.n_faces}")
print(f"Edges: {flex_data.n_edges}")
print(f"Dimension: {flex_data.dim}D")
```

#### Factory Methods

| Method | Description |
|--------|-------------|
| `from_name(model, data, name)` | Create from exact flex name |
| `from_filter(model, data, filter)` | Create from FlexFilter |
| `from_prefix(model, data, prefix)` | Create from name prefix |

#### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `get_vertices()` | `ndarray (N, 3)` | Current deformed positions |
| `get_rest_positions()` | `ndarray (N, 3)` | Rest positions |
| `get_faces()` | `ndarray (F, 3)` | Face connectivity |
| `get_faces_pyvista()` | `ndarray` | PyVista format `[3, v0, v1, v2, ...]` |
| `get_edges()` | `ndarray (E, 2)` | Unique edge list |
| `reset_rest_positions()` | `None` | Capture current state as rest |
| `compute_mesh_quality()` | `MeshQuality` | Compute mesh quality metrics |
| `verify_assumptions(flags)` | `AssumptionReport` | Verify material mapping assumptions |

---

### TrajectoryLoader

Loads trajectory data from HDF5 files.

```python
from exoforge_evaluation import TrajectoryLoader, TrajectoryData

loader = TrajectoryLoader(unit_conversion=0.001)  # mm to m
trajectory: TrajectoryData = loader.load(
    "jaw_motion.h5",
    group_name="motion_data",  # Optional: specific group
)

print(f"Duration: {trajectory.duration:.2f} s")
print(f"Sample rate: {trajectory.sample_rate} Hz")
print(f"Frames: {len(trajectory.translations)}")

# Access data
positions = trajectory.translations    # (N, 3) positions
rotations = trajectory.rotations       # (N, 3, 3) or (N, 4) rotations
timestamps = trajectory.timestamps     # (N,) time values
```

#### TrajectoryData Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `translations` | `ndarray (N, 3)` | Position data |
| `rotations` | `ndarray` | Rotation data (matrices or quaternions) |
| `timestamps` | `ndarray (N,)` | Time values |
| `sample_rate` | `float` | Sampling rate in Hz |
| `duration` | `float` | Total duration in seconds |

---

### StateRecorder

Records simulation state to NPZ files.

```python
from exoforge_evaluation.core import StateRecorder, RecordingConfig

config = RecordingConfig(
    include_qpos=True,
    include_qvel=True,
    include_site_xpos=True,
    include_flexvert_xpos=True,
    include_contacts=True,
    downsample=1,
)

recorder = StateRecorder(model, data, config)

# During simulation loop
for _ in range(1000):
    mujoco.mj_step(model, data)
    recorder.record()

# Save recording
recorder.save("recording.npz")
```

---

### StateReader

Reads recorded states from NPZ files.

```python
from exoforge_evaluation.core import StateReader

reader = StateReader("recording.npz")

print(f"Frames: {reader.num_frames}")
print(f"Duration: {reader.duration:.2f} s")

# Access state at frame
qpos, qvel = reader.get_state(frame=100)

# Iterate over states
for frame, (qpos, qvel) in enumerate(reader):
    # Process state
    pass
```

---

## Metrics Module

### Deformation Metrics

Metrics for analyzing deformable body behavior.

#### FlexcompDisplacementMetric

```python
from exoforge_evaluation.metrics import FlexcompDisplacementMetric, LengthUnit

metric = FlexcompDisplacementMetric(
    flex_data,
    length_unit=LengthUnit.MM,  # or LengthUnit.M
)

result = metric.compute()
print(f"Max: {result.values['max_displacement_mm']:.2f} mm")
print(f"Mean: {result.values['mean_displacement_mm']:.2f} mm")

# Per-vertex field for visualization
field = metric.get_scalar_field()  # (N,) array
```

#### EdgeStrainMetric / EdgeStressMetric

```python
from exoforge_evaluation.metrics import EdgeStrainMetric, StrainUnit

strain_metric = EdgeStrainMetric(
    flex_data,
    strain_unit=StrainUnit.PERCENT,  # or StrainUnit.NONE
)

result = strain_metric.compute()
print(f"Max strain: {result.values['max_strain_pct']:.2f}%")

# Edge-to-vertex mapped field
field = strain_metric.get_scalar_field()
```

#### ElementStrainMetric / ElementStressMetric

```python
from exoforge_evaluation.metrics import ElementStressMetric, StressUnit

stress_metric = ElementStressMetric(
    flex_data,
    youngs_modulus=1e6,  # Pa
    stress_unit=StressUnit.KPA,
)

result = stress_metric.compute()
print(f"Max von Mises: {result.values['max_von_mises_kPa']:.2f} kPa")
```

#### DeformationEnergyMetric

```python
from exoforge_evaluation.metrics import DeformationEnergyMetric, EnergyUnit

energy_metric = DeformationEnergyMetric(
    flex_data,
    edge_stiffness=1000.0,  # N/m
    energy_unit=EnergyUnit.MJ,
)

result = energy_metric.compute()
print(f"Total energy: {result.values['total_energy_mJ']:.3f} mJ")
```

---

### Comfort Metrics

Metrics for contact analysis and comfort assessment.

#### ContactForceMetric

```python
from exoforge_evaluation.metrics import (
    ContactForceMetric,
    ContactFilter,
    ForceAccumulationStrategy,
)

# Filter contacts by geom name
contact_filter = ContactFilter.from_geom_names(
    ["face_geom", "cheek_geom"],
    include_self=False,
)

metric = ContactForceMetric(
    model, data,
    contact_filter=contact_filter,
    accumulation=ForceAccumulationStrategy.SUM,
)

result = metric.compute()
print(f"Total force: {result.values['total_normal_force']:.2f} N")
```

#### PressureDistributionMetric

```python
from exoforge_evaluation.metrics import PressureDistributionMetric

metric = PressureDistributionMetric(
    model, data, flex_data,
    contact_filter=contact_filter,
)

result = metric.compute()
field = metric.get_scalar_field()  # Per-vertex pressure
```

---

### Kinematic Metrics

Metrics for motion and tracking analysis.

#### TrackingErrorMetric

```python
from exoforge_evaluation.metrics import TrackingErrorMetric, SiteFilter

metric = TrackingErrorMetric(
    model, data,
    site_filter=SiteFilter.from_name("incisal_point"),
    target_positions=trajectory.translations,
)

result = metric.compute()
print(f"Mean error: {result.values['mean_error_mm']:.2f} mm")
print(f"Max error: {result.values['max_error_mm']:.2f} mm")
```

#### ROMMetric (Range of Motion)

```python
from exoforge_evaluation.metrics import ROMMetric, JointFilter

metric = ROMMetric(
    model, data,
    joint_filter=JointFilter.from_prefix("jaw_"),
)

result = metric.compute()
for joint, rom in result.values['rom_deg'].items():
    print(f"{joint}: {rom:.1f}°")
```

---

### Actuation Metrics

Metrics for actuator analysis.

#### ActuatorForceMetric

```python
from exoforge_evaluation.metrics import ActuatorForceMetric, ActuatorFilter

metric = ActuatorForceMetric(
    model, data,
    actuator_filter=ActuatorFilter.from_prefix("muscle_"),
)

result = metric.compute()
print(f"Total force: {result.values['total_force']:.2f} N")
print(f"Per-actuator: {result.values['per_actuator']}")
```

#### ActuatorPowerMetric / ActuatorEfficiencyMetric

```python
from exoforge_evaluation.metrics import ActuatorPowerMetric

metric = ActuatorPowerMetric(model, data)
result = metric.compute()
print(f"Total power: {result.values['total_power']:.2f} W")
```

---

### Stability Metrics

Metrics for simulation stability analysis.

```python
from exoforge_evaluation.metrics import (
    ConstraintViolationMetric,
    SimulationStabilityMetric,
)

constraint_metric = ConstraintViolationMetric(model, data)
stability_metric = SimulationStabilityMetric(model, data)

result = constraint_metric.compute()
print(f"Max violation: {result.values['max_violation']:.6f}")

result = stability_metric.compute()
print(f"Is stable: {result.values['is_stable']}")
```

---

## Visualization Module

### MeshVisualizer

3D mesh visualization with PyVista.

```python
from exoforge_evaluation import MeshVisualizer

viz = MeshVisualizer(
    cmap="viridis",       # Colormap
    clim=(0, 5),          # Color limits
    show_edges=True,      # Show wireframe
    scalar_bar=True,      # Show colorbar
)

# Interactive plot
viz.plot(metric.get_scalar_field())

# Save to file
viz.plot(metric.get_scalar_field(), save_path="result.png")

# Create animation
viz.animate(
    frames=[metric.get_scalar_field() for _ in recordings],
    save_path="animation.gif",
    fps=30,
)
```

---

### SyncedSimulation

Live simulation with synchronized metric visualization.

```python
from exoforge_evaluation.visualization import SyncedSimulation, SimulationConfig

sim = SyncedSimulation(model, data, flex_data)

# Add metrics to visualize
sim.add_metric(displacement_metric)
sim.add_metric(strain_metric)

# Configure and run
config = SimulationConfig(
    viz_fps=30.0,
    max_duration=10.0,
    realtime_factor=1.0,
    record_path="simulation.mp4",
)

sim.run(config)
```

---

### SyncedPlayback

Replay recordings with metric visualization.

```python
from exoforge_evaluation.visualization import SyncedPlayback
from exoforge_evaluation.core import StateReader

reader = StateReader("recording.npz")

playback = SyncedPlayback(
    model, data, flex_data,
    state_reader=reader,
    show_controller=True,  # Video-player UI
)

playback.add_metric(stress_metric)
playback.run()

# Export video
playback.export_video("output.mp4", speed=2.0)
```

---

### MetricViewer

Standalone metric visualization window.

```python
from exoforge_evaluation.visualization import MetricViewer, MetricWindow

viewer = MetricViewer()

# Add metric windows
viewer.add_window(MetricWindow(
    metric=displacement_metric,
    title="Displacement",
    colormap="viridis",
    clim=(0, 5),
))

viewer.add_window(MetricWindow(
    metric=strain_metric,
    title="Strain",
    colormap="coolwarm",
))

# Update and render
viewer.update(model, data)
viewer.render()
```

---

### VideoRecorder

Record simulations to video.

```python
from exoforge_evaluation.visualization import VideoRecorder, VideoLayout

recorder = VideoRecorder(
    output_path="video.mp4",
    fps=30,
    resolution=(1920, 1080),
    layout=VideoLayout.SIDE_BY_SIDE,  # or GRID, SINGLE
)

# During simulation
for frame in range(300):
    mujoco.mj_step(model, data)
    recorder.add_frame(viewer.render())

recorder.close()
```

---

## Filter Classes

### FlexFilter

Select flex bodies by name or pattern.

```python
from exoforge_evaluation.metrics import FlexFilter

# Exact name
f = FlexFilter.from_name("mask_flexcomp")

# Prefix match
f = FlexFilter.from_prefix("soft_")

# All flex bodies
f = FlexFilter.all()
```

### ContactFilter

Select contacts for comfort metrics.

```python
from exoforge_evaluation.metrics import ContactFilter

# By geom names
f = ContactFilter.from_geom_names(["face", "cheek"])

# By flexcomp name
f = ContactFilter.from_flexcomp_name("mask_flexcomp")

# All contacts
f = ContactFilter.all()
```

### ActuatorFilter

Select actuators by name or pattern.

```python
from exoforge_evaluation.metrics import ActuatorFilter

# By prefix
f = ActuatorFilter.from_prefix("muscle_")

# By exact names
f = ActuatorFilter.from_names(["muscle_1", "muscle_2"])

# All actuators
f = ActuatorFilter.all()
```

### JointFilter / SiteFilter

Select joints or sites for kinematic metrics.

```python
from exoforge_evaluation.metrics import JointFilter, SiteFilter

# Joints by prefix
jf = JointFilter.from_prefix("jaw_")

# Site by name
sf = SiteFilter.from_name("incisal_point")
```

---

## Unit Enums

```python
from exoforge_evaluation.metrics import (
    LengthUnit,    # M, MM
    StrainUnit,    # NONE, PERCENT
    StressUnit,    # PA, KPA, MPA
    EnergyUnit,    # J, MJ
)

# Usage
metric = FlexcompDisplacementMetric(flex_data, length_unit=LengthUnit.MM)
```

---

## See Also

- [Getting Started](getting-started.md) - Installation and setup
- [CLI Scripts](scripts.md) - Command-line tools
- [Tutorials](tutorials.md) - Practical examples
