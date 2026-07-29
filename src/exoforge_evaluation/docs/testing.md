# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# Testing

Documentation for the test suites in the `exoforge_evaluation` package.

---

## Test Structure

The package has two test locations:

### Package Tests (`src/exoforge_evaluation/test/`)

Unit and integration tests specific to the evaluation package.

```
test/
├── conftest.py                    # Shared fixtures
├── test_base_metric.py            # BaseMetric, MetricResult tests
├── test_cache_utils.py            # Caching utilities
├── test_metrics.py                # Metric computation tests
├── test_metric_viewer.py          # Metric visualization
├── test_pose_evaluator.py         # Pose evaluation
├── test_simulation_recorder.py    # Recording functionality
├── test_state_recording.py        # State recording/playback
├── test_synced_playback.py        # Synced visualization
├── test_trajectory_loader.py      # Trajectory loading
├── test_trajectory_reproduction.py # Full pipeline tests
├── test_visualization.py          # Visualization utilities
├── test_playback_config.py        # Configuration parsing
├── test_playback_controller.py    # Playback controls
├── test_playback_performance.py   # Performance benchmarks
├── test_pure_visual_playback.py   # Visual-only playback
├── test_async_state_loader.py     # Async state loading
├── test_sparse_frame_loading.py   # Sparse frame access
├── test_crash_recovery.py         # Error handling
├── test_flex_materials_and_timing.py # Material property tests
└── test_lattice_mechanics.py      # Lattice mechanics validation
```

### Workspace Tests (`tests/`)

System-level and clinical tests for the full exoforge workspace.

```
tests/
├── clinical/
│   ├── clinical_workflow_test.py   # Clinical workflow validation
│   ├── test_patient_safety.py      # Patient safety checks
│   └── validate_therapy_protocols.py # Protocol validation
├── fixtures/
│   ├── mock_hardware.py            # Hardware mocks
│   ├── simulation_scenarios.py     # Test scenarios
│   └── test_patients.yaml          # Patient test data
├── integration/
│   ├── test_full_system.py         # Full system integration
│   └── test_safety_systems.py      # Safety system tests
└── performance/
    ├── benchmark_simulation.py     # Simulation benchmarks
    ├── memory_usage_test.py        # Memory profiling
    └── stress_test_safety.py       # Stress testing
```

---

## Running Tests

### All Package Tests

```bash
# From workspace root
cd src/exoforge_evaluation

# Run all tests
pytest test/ -v

# Run with coverage
pytest test/ --cov=exoforge_evaluation --cov-report=html

# Run specific test file
pytest test/test_metrics.py -v

# Run specific test
pytest test/test_metrics.py::test_displacement_metric -v
```

### By Category

```bash
# Only metric tests
pytest test/test_metrics.py test/test_base_metric.py -v

# Only visualization tests
pytest test/test_visualization.py test/test_metric_viewer.py -v

# Only playback tests
pytest test/test_synced_playback.py test/test_playback_*.py -v

# Only recording tests
pytest test/test_simulation_recorder.py test/test_state_recording.py -v
```

### Performance Tests

```bash
# With benchmarks
pytest test/test_playback_performance.py -v --benchmark-enable

# Skip slow tests
pytest test/ -v -m "not slow"
```

---

## Fixtures

The `conftest.py` provides shared fixtures for all tests.

### Minimal Test Models

For fast unit tests without loading real models.

```python
def test_basic_metric(simple_model, simple_data):
    """Test with minimal single-body model."""
    mujoco.mj_step(simple_model, simple_data)
    # ... test logic

def test_contact_metric(contact_model, contact_data):
    """Test with model that has contacts."""
    mujoco.mj_step(contact_model, contact_data)
    # ... test logic
```

### Real Jaw Model

For integration tests with the actual jaw exoskeleton.

```python
def test_with_real_model(jaw_model, jaw_data, flexcomp_name):
    """Test with real jaw model with flexcomp."""
    from exoforge_evaluation import FlexcompData
    
    flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
    # ... test logic
```

### Available Fixtures

| Fixture | Description |
|---------|-------------|
| `simple_model` / `simple_data` | Minimal single-body model |
| `contact_model` / `contact_data` | Model with contact geometries |
| `jaw_model` / `jaw_data` | Real jaw exoskeleton model |
| `flexcomp_name` | Name of flexcomp in jaw model |
| `temp_recording_path` | Temporary file for recordings |
| `sample_trajectory` | Sample trajectory data |

---

## Writing Tests

### Test Structure

```python
import pytest
import numpy as np
import mujoco

from exoforge_evaluation import FlexcompData
from exoforge_evaluation.metrics import FlexcompDisplacementMetric


class TestDisplacementMetric:
    """Tests for FlexcompDisplacementMetric."""
    
    def test_zero_displacement_at_rest(self, jaw_model, jaw_data, flexcomp_name):
        """Verify zero displacement when at rest position."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        
        metric = FlexcompDisplacementMetric(flex_data)
        result = metric.compute()
        
        # Should be zero at rest
        assert result.values['max_displacement_mm'] < 1e-6
        assert result.values['mean_displacement_mm'] < 1e-6
    
    def test_positive_displacement_after_deformation(
        self, jaw_model, jaw_data, flexcomp_name
    ):
        """Verify positive displacement after simulation."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        
        # Simulate to cause deformation
        for _ in range(100):
            mujoco.mj_step(jaw_model, jaw_data)
        
        metric = FlexcompDisplacementMetric(flex_data)
        result = metric.compute()
        
        # Should have non-zero displacement
        assert result.values['max_displacement_mm'] > 0
    
    def test_scalar_field_shape(self, jaw_model, jaw_data, flexcomp_name):
        """Verify scalar field has correct shape."""
        flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
        flex_data.reset_rest_positions()
        
        metric = FlexcompDisplacementMetric(flex_data)
        field = metric.get_scalar_field()
        
        assert field.shape == (flex_data.n_vertices,)
        assert field.dtype == np.float64
```

### Testing Async Operations

```python
import pytest
import asyncio

@pytest.mark.asyncio
async def test_async_state_loading():
    """Test async state loader."""
    from exoforge_evaluation.core import AsyncStateLoader
    
    loader = AsyncStateLoader("recording.npz")
    
    # Load frames asynchronously
    frames = await loader.load_range(0, 10)
    assert len(frames) == 10
```

### Testing Visualization (Headless)

```python
import pytest
import os

# Skip if no display available
@pytest.mark.skipif(
    not os.environ.get("DISPLAY"),
    reason="No display available"
)
def test_mesh_visualizer_render(jaw_model, jaw_data, flexcomp_name):
    """Test mesh visualization rendering."""
    from exoforge_evaluation import FlexcompData, MeshVisualizer
    from exoforge_evaluation.metrics import FlexcompDisplacementMetric
    
    flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
    metric = FlexcompDisplacementMetric(flex_data)
    
    viz = MeshVisualizer(off_screen=True)
    image = viz.render(metric.get_scalar_field())
    
    assert image.shape[0] > 0
    assert image.shape[1] > 0
```

### Parametrized Tests

```python
import pytest
from exoforge_evaluation.metrics import LengthUnit, StrainUnit

@pytest.mark.parametrize("length_unit,expected_suffix", [
    (LengthUnit.M, "_m"),
    (LengthUnit.MM, "_mm"),
])
def test_length_units(jaw_model, jaw_data, flexcomp_name, length_unit, expected_suffix):
    """Test different length unit configurations."""
    flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
    metric = FlexcompDisplacementMetric(flex_data, length_unit=length_unit)
    
    result = metric.compute()
    
    # Check that result keys match expected unit suffix
    assert any(expected_suffix in key for key in result.values.keys())
```

---

## Test Categories

### Unit Tests

Test individual components in isolation.

```python
def test_metric_result_serialization():
    """Test MetricResult JSON serialization."""
    from exoforge_evaluation.core import MetricResult
    
    result = MetricResult(
        name="test",
        values={"value": 1.234, "array": [1, 2, 3]},
    )
    
    json_str = result.to_json()
    assert "test" in json_str
    assert "1.234" in json_str
```

### Integration Tests

Test component interactions.

```python
def test_record_and_playback(jaw_model, jaw_data, temp_recording_path):
    """Test full record-playback cycle."""
    from exoforge_evaluation.core import StateRecorder, StateReader, RecordingConfig
    
    # Record
    config = RecordingConfig(include_qpos=True, include_qvel=True)
    recorder = StateRecorder(jaw_model, jaw_data, config)
    
    for _ in range(100):
        mujoco.mj_step(jaw_model, jaw_data)
        recorder.record()
    
    recorder.save(temp_recording_path)
    
    # Playback
    reader = StateReader(temp_recording_path)
    assert reader.num_frames == 100
    
    qpos, qvel = reader.get_state(50)
    assert len(qpos) == jaw_model.nq
```

### Performance Tests

Test performance characteristics.

```python
import time

def test_metric_computation_performance(jaw_model, jaw_data, flexcomp_name):
    """Ensure metric computation is fast enough for real-time."""
    flex_data = FlexcompData.from_name(jaw_model, jaw_data, flexcomp_name)
    metric = FlexcompDisplacementMetric(flex_data)
    
    # Warm-up
    metric.compute()
    
    # Benchmark
    start = time.perf_counter()
    for _ in range(100):
        metric.compute()
    elapsed = time.perf_counter() - start
    
    # Should be < 1ms per computation on average
    assert elapsed / 100 < 0.001
```

---

## Markers

Custom pytest markers for test categorization.

```python
# In conftest.py or pyproject.toml
pytest.mark.slow       # Long-running tests
pytest.mark.gpu        # Tests requiring GPU
pytest.mark.display    # Tests requiring display
pytest.mark.real_model # Tests using real jaw model
```

Usage:

```bash
# Skip slow tests
pytest -m "not slow"

# Only real model tests
pytest -m "real_model"
```

---

## CI/CD Integration

Example GitHub Actions workflow:

```yaml
# .github/workflows/test.yml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: "3.10"
      
      - name: Install dependencies
        run: |
          pip install -e src/exoforge_evaluation[test]
          pip install pytest pytest-cov
      
      - name: Run tests
        run: |
          cd src/exoforge_evaluation
          pytest test/ -v --cov=exoforge_evaluation
        env:
          MUJOCO_GL: osmesa  # Headless rendering
```

---

## See Also

- [Getting Started](getting-started.md) - Installation and setup
- [API Reference](api-reference.md) - API documentation
- [Tutorials](tutorials.md) - Usage examples
