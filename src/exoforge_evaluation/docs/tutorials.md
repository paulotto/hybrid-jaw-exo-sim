# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# Tutorials

Practical examples and workflows for using the `exoforge_evaluation` package.

---

## Basic Metric Computation

Compute and visualize displacement of a deformable body.

```python
import mujoco
from exoforge_evaluation import FlexcompData, MeshVisualizer
from exoforge_evaluation.metrics import FlexcompDisplacementMetric, LengthUnit

# Load model
model = mujoco.MjModel.from_xml_path("jaw_model.xml")
data = mujoco.MjData(model)

# Create flex data accessor
flex_data = FlexcompData.from_name(model, data, "mask_flexcomp")
flex_data.reset_rest_positions()  # Capture rest state

# Create metric
metric = FlexcompDisplacementMetric(flex_data, length_unit=LengthUnit.MM)

# Simulate
for _ in range(500):
    mujoco.mj_step(model, data)

# Compute and display results
result = metric.compute()
print(f"Max displacement: {result.values['max_displacement_mm']:.2f} mm")
print(f"Mean displacement: {result.values['mean_displacement_mm']:.2f} mm")

# Visualize
viz = MeshVisualizer(cmap="viridis", clim=(0, 5))
viz.plot(metric.get_scalar_field())
```

---

## Recording and Playback Workflow

Record a simulation and replay with different visualizations.

### Step 1: Record Simulation

```python
import mujoco
from exoforge_evaluation.core import StateRecorder, RecordingConfig

model = mujoco.MjModel.from_xml_path("jaw_model.xml")
data = mujoco.MjData(model)

# Configure recording
config = RecordingConfig(
    include_qpos=True,
    include_qvel=True,
    include_flexvert_xpos=True,  # For deformation metrics
    include_contacts=True,        # For contact metrics
    downsample=1,                 # Record every frame
)

recorder = StateRecorder(model, data, config)

# Run simulation with recording
for step in range(3000):
    mujoco.mj_step(model, data)
    recorder.record()

# Save
recorder.save("simulation_recording.npz")
print(f"Recorded {recorder.num_frames} frames")
```

### Step 2: Playback with Metrics

```python
from exoforge_evaluation import FlexcompData
from exoforge_evaluation.core import StateReader
from exoforge_evaluation.metrics import FlexcompDisplacementMetric, EdgeStrainMetric
from exoforge_evaluation.visualization import SyncedPlayback

# Load model and recording
model = mujoco.MjModel.from_xml_path("jaw_model.xml")
data = mujoco.MjData(model)
reader = StateReader("simulation_recording.npz")

# Create flex data and metrics
flex_data = FlexcompData.from_name(model, data, "mask_flexcomp")
flex_data.reset_rest_positions()

displacement_metric = FlexcompDisplacementMetric(flex_data)
strain_metric = EdgeStrainMetric(flex_data)

# Create playback
playback = SyncedPlayback(
    model, data, flex_data,
    state_reader=reader,
    show_controller=True,
)

# Add metric windows
playback.add_metric(displacement_metric, colormap="viridis", clim=(0, 5))
playback.add_metric(strain_metric, colormap="coolwarm", clim=(0, 10))

# Run interactive playback
playback.run()
```

### Step 3: Export Video

```python
# Export at 2x speed
playback.export_video(
    "evaluation_video.mp4",
    speed=2.0,
    fps=30,
    resolution=(1920, 1080),
)
```

---

## Trajectory Tracking Validation

Validate PID-based actuator tracking performance.

### Using CLI

```bash
# Generate reference and validate
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --kp 75 --ki 8 --kd 15 \
    --save-reference reference.h5 \
    --results-output-path results.json \
    --visualize
```

### Programmatic API

```python
from pathlib import Path
from exoforge_evaluation.scripts.validate_actuator_tracking import (
    ValidationConfig,
    ReferenceGeneratorConfig,
    TrackerConfig,
    PIDConfig,
    validate_actuator_tracking,
)

# Configure validation
config = ValidationConfig(
    model_path=Path("jaw_model.xml"),
    trajectory_path=Path("jaw_motion.h5"),
    tracking_site="incisal_point",
    reference_config=ReferenceGeneratorConfig(
        ik_max_iterations=500,
        ik_tolerance=1e-4,
        ik_failure_strategy="interpolate",
    ),
    tracker_config=TrackerConfig(
        pid_config=PIDConfig(kp=75.0, ki=8.0, kd=15.0),
        interpolation_kind="cubic",
    ),
    visualize=False,
    reference_output_path=Path("reference.h5"),
)

# Run validation
results = validate_actuator_tracking(config)

# Print results
results.print_summary()

# Access specific metrics
print(f"RMS position error: {results.rms_position_error * 1000:.2f} mm")
print(f"IK success rate: {results.ik_success_rate * 100:.1f}%")
```

---

## PID Optimization

Find optimal PID parameters for trajectory tracking.

### Using CLI

```bash
# Global optimization with differential evolution
python -m exoforge_evaluation.scripts.optimize_pid \
    --model jaw_model.xml \
    --reference reference.h5 \
    --site incisal_point \
    --method de1220 \
    --population 30 \
    --max-evals 2000 \
    --metric rmse-position \
    --output optimized_pid.json \
    --verbose
```

### Apply Optimized Parameters

```python
import json
from pathlib import Path

# Load optimized parameters
with open("optimized_pid.json") as f:
    result = json.load(f)

pid_config = result["pid_config"]
print(f"Optimized PID: kp={pid_config['kp']:.1f}, "
      f"ki={pid_config['ki']:.1f}, kd={pid_config['kd']:.1f}")

# Use in validation
python -m exoforge_evaluation.scripts.validate_actuator_tracking \
    --model jaw_model.xml \
    --trajectory jaw_motion.h5 \
    --site incisal_point \
    --kp {pid_config['kp']} \
    --ki {pid_config['ki']} \
    --kd {pid_config['kd']} \
    --visualize
```

---

## Custom Metric Implementation

Create a metric that tracks actuator activation levels.

```python
from exoforge_evaluation.core import BaseMetric, MetricResult
import numpy as np

class ActivationMetric(BaseMetric):
    """Track actuator activation levels."""
    
    name = "activation"
    description = "Actuator activation statistics"
    units = ""
    
    def __init__(self, model, actuator_prefix: str = "muscle_"):
        self.model = model
        self.prefix = actuator_prefix
        
        # Find matching actuators
        self.actuator_ids = []
        self.actuator_names = []
        for i in range(model.nu):
            name = model.actuator(i).name
            if name.startswith(self.prefix):
                self.actuator_ids.append(i)
                self.actuator_names.append(name)
    
    def compute(self, model, data) -> MetricResult:
        # Get actuator controls (activation)
        activations = data.ctrl[self.actuator_ids]
        
        # Compute statistics
        mean_act = float(np.mean(activations))
        max_act = float(np.max(activations))
        min_act = float(np.min(activations))
        
        # Per-actuator values
        per_actuator = {
            name: float(act) 
            for name, act in zip(self.actuator_names, activations)
        }
        
        return MetricResult(
            name=self.name,
            values={
                "mean_activation": mean_act,
                "max_activation": max_act,
                "min_activation": min_act,
                "per_actuator": per_actuator,
            },
            metadata={"n_actuators": len(self.actuator_ids)},
        )

# Usage
metric = ActivationMetric(model, actuator_prefix="muscle_")
result = metric.compute(model, data)
print(f"Mean activation: {result.values['mean_activation']:.2%}")
```

---

## Multi-Metric Dashboard

Create a comprehensive evaluation dashboard.

```python
import mujoco
from exoforge_evaluation import FlexcompData, MeshVisualizer
from exoforge_evaluation.metrics import (
    FlexcompDisplacementMetric,
    EdgeStressMetric,
    ContactForceMetric,
    ActuatorForceMetric,
    ContactFilter,
    ActuatorFilter,
)
from exoforge_evaluation.visualization import SyncedSimulation, SimulationConfig

# Setup
model = mujoco.MjModel.from_xml_path("jaw_model.xml")
data = mujoco.MjData(model)
flex_data = FlexcompData.from_name(model, data, "mask_flexcomp")
flex_data.reset_rest_positions()

# Create metrics
metrics = {
    "displacement": FlexcompDisplacementMetric(flex_data),
    "stress": EdgeStressMetric(flex_data, youngs_modulus=1e6),
    "contact": ContactForceMetric(
        model, data,
        contact_filter=ContactFilter.from_flexcomp_name("mask_flexcomp"),
    ),
    "actuator": ActuatorForceMetric(
        model, data,
        actuator_filter=ActuatorFilter.from_prefix("muscle_"),
    ),
}

# Setup synchronized simulation
sim = SyncedSimulation(model, data, flex_data)
for name, metric in metrics.items():
    if hasattr(metric, 'get_scalar_field'):
        sim.add_metric(metric, title=name.capitalize())

# Run with recording
config = SimulationConfig(
    viz_fps=30.0,
    max_duration=10.0,
    record_path="dashboard.mp4",
)

sim.run(config)

# Export final metrics summary
print("\n=== Final Metrics ===")
for name, metric in metrics.items():
    result = metric.compute()
    print(f"\n{name.upper()}:")
    for key, value in result.values.items():
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
```

---

## Batch Processing

Process multiple recordings or configurations.

```python
from pathlib import Path
from dataclasses import dataclass
import json

@dataclass
class EvaluationResult:
    model_name: str
    max_displacement: float
    max_stress: float
    total_contact_force: float

def evaluate_recording(model_path: Path, recording_path: Path) -> EvaluationResult:
    """Evaluate a single recording."""
    import mujoco
    from exoforge_evaluation import FlexcompData
    from exoforge_evaluation.core import StateReader
    from exoforge_evaluation.metrics import (
        FlexcompDisplacementMetric,
        EdgeStressMetric,
    )
    
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    reader = StateReader(str(recording_path))
    
    flex_data = FlexcompData.from_name(model, data, "mask_flexcomp")
    
    displacement_metric = FlexcompDisplacementMetric(flex_data)
    stress_metric = EdgeStressMetric(flex_data, youngs_modulus=1e6)
    
    max_disp = 0.0
    max_stress = 0.0
    
    for frame in range(reader.num_frames):
        qpos, qvel = reader.get_state(frame)
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        mujoco.mj_forward(model, data)
        
        if frame == 0:
            flex_data.reset_rest_positions()
        
        disp_result = displacement_metric.compute()
        stress_result = stress_metric.compute()
        
        max_disp = max(max_disp, disp_result.values['max_displacement_mm'])
        max_stress = max(max_stress, stress_result.values['max_stress_kPa'])
    
    return EvaluationResult(
        model_name=model_path.stem,
        max_displacement=max_disp,
        max_stress=max_stress,
        total_contact_force=0.0,  # Add contact metric if needed
    )

# Batch process
recordings_dir = Path("recordings/")
results = []

for recording_file in recordings_dir.glob("*.npz"):
    model_file = Path("models") / f"{recording_file.stem}_model.xml"
    if model_file.exists():
        result = evaluate_recording(model_file, recording_file)
        results.append(result)
        print(f"{result.model_name}: "
              f"disp={result.max_displacement:.2f}mm, "
              f"stress={result.max_stress:.2f}kPa")

# Export summary
summary = [
    {
        "model": r.model_name,
        "max_displacement_mm": r.max_displacement,
        "max_stress_kPa": r.max_stress,
    }
    for r in results
]

with open("batch_results.json", "w") as f:
    json.dump(summary, f, indent=2)
```

---

## Material Property Conversion

Convert between continuum and constraint material properties.

```python
from exoforge_evaluation.scripts.material_property_converter import (
    to_constraint,
    to_continuum,
    load_mesh_quality,
)

# Get mesh quality from model (improves accuracy)
mesh_quality = load_mesh_quality(
    model_path=Path("jaw_model.xml"),
    flex_name="mask_flexcomp",
)

# Continuum → Constraint
# Given: Young's modulus 1 MPa, thickness 2mm, 2D shell
constraint_params = to_constraint(
    youngs_modulus=1e6,      # Pa
    thickness=0.002,          # m
    dim=2,                    # 2D triangular shell
    damping_ratio=1.0,
    mesh_quality=mesh_quality,
)

print(f"Edge stiffness: {constraint_params.edge_stiffness:.0f} N/m")
print(f"Damping: {constraint_params.damping_coefficient:.1f} N·s/m")
print(f"solref: [{-constraint_params.edge_stiffness:.0f}, "
      f"{-constraint_params.damping_coefficient:.1f}]")

# Constraint → Continuum
# Given: solref values, recover E and ν
parsed, youngs, poisson = to_continuum(
    solref=(-2000, -31.6),   # MuJoCo solref
    thickness=0.002,          # m
    dim=2,
    mesh_quality=mesh_quality,
)

print(f"Young's modulus: {youngs/1e6:.2f} MPa")
print(f"Poisson ratio: {poisson:.2f}")
```

---

## See Also

- [Getting Started](getting-started.md) - Installation and setup
- [CLI Scripts](scripts.md) - Command-line reference
- [API Reference](api-reference.md) - Full API documentation
