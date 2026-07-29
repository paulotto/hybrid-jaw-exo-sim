#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
"""
Pose Evaluator - Orchestrating Jaw Exoskeleton Evaluation
==========================================================

Main entry point for evaluating jaw exoskeleton designs across recorded
jaw motion trajectories. Coordinates trajectory loading, IK solving,
simulation stepping, metric computation, and result aggregation.

Architecture:
    EvaluationConfig: Configuration dataclass
        - model_path: MuJoCo XML file
        - trajectory_paths: HDF5 trajectory files
        - metrics_enabled: Which metric categories to compute
        - baseline_model_path: Optional comparison model
    
    EvaluationResults: Results container
        - trajectory_results: Per-trajectory metric results
        - aggregate_results: Statistics across trajectories
        - baseline_comparison: Delta vs baseline (if provided)
    
    PoseEvaluator: Main orchestrator
        - Loads model and trajectories
        - Solves IK for each frame
        - Steps simulation to resolve contacts
        - Computes all enabled metrics
        - Aggregates and saves results

Evaluation Pipeline:
    1. Load MuJoCo model (with flexcomp mask)
    2. Load HDF5 trajectories via TrajectoryLoader
    3. For each trajectory:
       a. Reset simulation
       b. Capture rest positions for deformation baseline
       c. For each frame:
          - Solve IK: target_position -> TMJ joint angles
          - Apply joint angles to model
          - Step simulation (settle contacts)
          - Update all metrics
       d. Compute final metric values
    4. Aggregate results across trajectories
    5. (Optional) Compare against baseline model
    6. Save results to JSON/YAML

Metric Categories:
    comfort: ContactForceMetric, PressureDistributionMetric, ComfortScoreMetric
    deformation: FlexcompDisplacementMetric, EdgeStrainMetric, DeformationEnergyMetric
    stability: ConstraintViolationMetric, SimulationStabilityMetric, ContactStabilityMetric
    kinematic: ROMMetric, TrackingErrorMetric (stubs)
    actuation: ActuatorForceMetric, ActuatorPowerMetric (stubs)

Output Format:
    results.json / results.yaml:
    {
        "config": {...},
        "trajectory_results": {
            "traj1": {"contact_force": {...}, "displacement": {...}},
            "traj2": {...}
        },
        "aggregate_results": {
            "contact_force": {"max_normal_force_mean": ..., "_std": ...}
        },
        "baseline_comparison": {...}  // if baseline provided
    }

CLI Usage:
    # With config file
    exoforge-evaluate --config evaluation_config.yaml
    
    # Direct arguments
    exoforge-evaluate \\
        --model jaw_model.xml \\
        --trajectories traj1.h5 traj2.h5 \\
        --baseline jaw_model_rigid.xml \\
        --output results/

Python Usage:
    from exoforge_evaluation import PoseEvaluator, EvaluationConfig
    
    config = EvaluationConfig(
        model_path=Path("jaw_model.xml"),
        trajectory_paths=[Path("traj1.h5")],
        metrics_enabled=["comfort", "deformation"],
    )
    evaluator = PoseEvaluator(config)
    results = evaluator.run()
    results.to_json("results.json")

Author: Paul-Otto Müller
License: Apache-2.0
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

import mujoco
import numpy as np
import yaml

from exoforge_control.inverse.inverse_kinematics import (
    IKConfig,
    IKTarget,
    MuJoCoIKSolver,
)
from exoforge_evaluation.core.base_metric import MetricResult
from exoforge_evaluation.core.flexcomp_data import FlexcompData
from exoforge_evaluation.core.state_extractor import (
    DEFAULT_COMPONENTS as DEFAULT_STATE_COMPONENTS,
    DEFAULT_PRECISION,
    Precision,
    extract_state,
)
from exoforge_evaluation.core.state_recorder import StateRecorder
from exoforge_evaluation.core.trajectory_loader import (
    TrajectoryData,
    TrajectoryLoader,
)
from exoforge_evaluation.metrics.comfort_metrics import (
    ComfortScoreMetric,
    ContactForceMetric,
    PressureDistributionMetric,
)
from exoforge_evaluation.metrics.deformation_metrics import (
    DeformationEnergyMetric,
    EdgeStrainMetric,
    FlexcompDisplacementMetric,
)
from exoforge_evaluation.metrics.stability_metrics import (
    ConstraintViolationMetric,
    ContactStabilityMetric,
    SimulationStabilityMetric,
)
from exoforge_evaluation.visualization.flexcomp_viz import FlexcompVisualizer

logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation run.

    Attributes:
        model_path: Path to MuJoCo model XML.
        trajectory_paths: Paths to HDF5 trajectory files.
        flexcomp_name: Name of flexcomp for deformation analysis.
        reference_site: Site name for IK tracking.
        joint_names: TMJ joint names for IK solver.
        output_dir: Directory for results.
        baseline_model_path: Optional baseline model for comparison.
        metrics_enabled: List of metric categories to compute.
        visualization_enabled: Whether to generate visualizations.
        save_intermediate: Save per-frame results.
        record_states: Whether to record simulation states during evaluation.
        state_record_path: Path for state recording NPZ file. If None, uses
            output_dir / "states_{trajectory_name}.npz".
        state_components: State components to record. If None, uses defaults.
        state_buffer_size: Buffer size for streaming state writes.
        state_precision: Default float precision for state storage.
        state_high_precision_components: Components that should use float64
            regardless of default precision (e.g., for control-critical data).
        state_uniform_time: If True, don't store time array (compute from timestep).
    """

    model_path: Path
    trajectory_paths: list[Path] = field(default_factory=list)
    flexcomp_name: str = "jaw_exo_mask_flexcomp"
    reference_site: str = "incisal_point"
    joint_names: Optional[list[str]] = None  # Joint names for IK solver
    output_dir: Path = Path("./evaluation_results")
    baseline_model_path: Optional[Path] = None
    metrics_enabled: list[str] = field(
        default_factory=lambda: ["comfort", "deformation", "stability"]
    )
    visualization_enabled: bool = True
    save_intermediate: bool = False
    record_states: bool = False
    state_record_path: Optional[Path] = None
    state_components: Optional[list[str]] = None
    state_buffer_size: int = 100
    state_precision: Precision = DEFAULT_PRECISION
    state_high_precision_components: Optional[set[str]] = None
    state_uniform_time: bool = True

    @classmethod
    def from_yaml(cls, filepath: Union[str, Path]) -> "EvaluationConfig":
        """Load configuration from YAML file."""
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = yaml.safe_load(f)

        # Convert paths
        data["model_path"] = Path(data["model_path"])
        if "trajectory_paths" in data:
            data["trajectory_paths"] = [Path(p) for p in data["trajectory_paths"]]
        if "output_dir" in data:
            data["output_dir"] = Path(data["output_dir"])
        if data.get("baseline_model_path"):
            data["baseline_model_path"] = Path(data["baseline_model_path"])
        if data.get("state_record_path"):
            data["state_record_path"] = Path(data["state_record_path"])

        # Convert high_precision_components from list to set
        if data.get("state_high_precision_components"):
            data["state_high_precision_components"] = set(
                data["state_high_precision_components"]
            )

        return cls(**data)

    def to_yaml(self, filepath: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        filepath = Path(filepath)
        data = {
            "model_path": str(self.model_path),
            "trajectory_paths": [str(p) for p in self.trajectory_paths],
            "flexcomp_name": self.flexcomp_name,
            "reference_site": self.reference_site,
            "joint_names": self.joint_names,
            "output_dir": str(self.output_dir),
            "baseline_model_path": str(self.baseline_model_path)
            if self.baseline_model_path
            else None,
            "metrics_enabled": self.metrics_enabled,
            "visualization_enabled": self.visualization_enabled,
            "save_intermediate": self.save_intermediate,
            "record_states": self.record_states,
            "state_record_path": str(self.state_record_path)
            if self.state_record_path
            else None,
            "state_components": self.state_components,
            "state_buffer_size": self.state_buffer_size,
            "state_precision": self.state_precision,
            "state_high_precision_components": list(
                self.state_high_precision_components
            )
            if self.state_high_precision_components
            else None,
            "state_uniform_time": self.state_uniform_time,
        }
        with open(filepath, "w") as f:
            yaml.dump(data, f, default_flow_style=False)


@dataclass
class EvaluationResults:
    """Container for evaluation results.

    Attributes:
        config: Evaluation configuration used.
        trajectory_results: Per-trajectory metric results.
        aggregate_results: Aggregated results across trajectories.
        baseline_comparison: Comparison with baseline (if computed).
        metadata: Additional metadata.
    """

    config: EvaluationConfig
    trajectory_results: dict[str, dict[str, MetricResult]] = field(default_factory=dict)
    aggregate_results: dict[str, MetricResult] = field(default_factory=dict)
    baseline_comparison: Optional[dict] = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "config": {
                "model_path": str(self.config.model_path),
                "flexcomp_name": self.config.flexcomp_name,
                "metrics_enabled": self.config.metrics_enabled,
            },
            "trajectory_results": {
                traj_name: {
                    metric_name: result.to_dict()
                    for metric_name, result in metrics.items()
                }
                for traj_name, metrics in self.trajectory_results.items()
            },
            "aggregate_results": {
                name: result.to_dict()
                for name, result in self.aggregate_results.items()
            },
            "baseline_comparison": self.baseline_comparison,
            "metadata": self.metadata,
        }

    def to_json(self, filepath: Union[str, Path]) -> None:
        """Save results to JSON file."""
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def to_yaml(self, filepath: Union[str, Path]) -> None:
        """Save results to YAML file."""
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)


class PoseEvaluator:
    """Main orchestrator for jaw exoskeleton evaluation.

    Coordinates trajectory loading, IK solving, simulation stepping,
    metric computation, and result aggregation.

    Example:
        config = EvaluationConfig(
            model_path=Path("jaw_model.xml"),
            trajectory_paths=[Path("traj1.h5"), Path("traj2.h5")],
        )
        evaluator = PoseEvaluator(config)
        results = evaluator.run()
        results.to_json("results.json")
    """

    def __init__(self, config: EvaluationConfig):
        """Initialize evaluator.

        Args:
            config: Evaluation configuration.
        """
        self.config = config

        # Load model
        logger.info(f"Loading model: {config.model_path}")
        self.model = mujoco.MjModel.from_xml_path(str(config.model_path))
        self.data = mujoco.MjData(self.model)

        # Initialize IK solver
        ik_config = IKConfig()
        self.ik_solver = MuJoCoIKSolver(
            self.model,
            self.data,
            joint_names=config.joint_names,
            config=ik_config,
        )
        # Store reference site for creating IK targets
        self._reference_site = config.reference_site

        # Initialize metrics based on config
        self._init_metrics()

        # Baseline model (optional)
        self.baseline_model = None
        self.baseline_data = None
        if config.baseline_model_path:
            logger.info(f"Loading baseline model: {config.baseline_model_path}")
            self.baseline_model = mujoco.MjModel.from_xml_path(
                str(config.baseline_model_path)
            )
            self.baseline_data = mujoco.MjData(self.baseline_model)

        # Visualization (optional)
        self.visualizer = None
        if config.visualization_enabled:
            try:
                self.visualizer = FlexcompVisualizer(
                    self.model, self.data, config.flexcomp_name
                )
            except (ValueError, ImportError) as e:
                logger.warning(f"Visualization disabled: {e}")

    def _init_metrics(self) -> None:
        """Initialize metric instances based on config."""
        self.metrics = {}

        if "comfort" in self.config.metrics_enabled:
            self.metrics["contact_force"] = ContactForceMetric(self.model, self.data)
            self.metrics["pressure_distribution"] = PressureDistributionMetric(
                self.model, self.data
            )
            self.metrics["comfort_score"] = ComfortScoreMetric(self.model, self.data)

        if "deformation" in self.config.metrics_enabled:
            try:
                # Create FlexcompData from config flexcomp_name
                flexcomp_name = self.config.flexcomp_name
                if flexcomp_name:
                    flex_data = FlexcompData.from_name(
                        self.model, self.data, flexcomp_name
                    )
                else:
                    # Use first flexcomp if no name specified
                    flex_data = FlexcompData.first(self.model, self.data)

                self.metrics["displacement"] = FlexcompDisplacementMetric(flex_data)
                self.metrics["strain"] = EdgeStrainMetric(flex_data)
                self.metrics["deformation_energy"] = DeformationEnergyMetric(flex_data)
            except ValueError as e:
                logger.warning(f"Deformation metrics disabled: {e}")

        if "stability" in self.config.metrics_enabled:
            self.metrics["constraint_violation"] = ConstraintViolationMetric(
                self.model, self.data
            )
            self.metrics["simulation_stability"] = SimulationStabilityMetric(
                self.model, self.data
            )
            self.metrics["contact_stability"] = ContactStabilityMetric(
                self.model, self.data
            )

    def _reset_metrics(self) -> None:
        """Reset all stateful metrics."""
        for metric in self.metrics.values():
            if hasattr(metric, "reset"):
                metric.reset()

    def _update_metrics(self) -> None:
        """Update all stateful metrics with current state."""
        for metric in self.metrics.values():
            if hasattr(metric, "update"):
                metric.update()

    def _compute_metrics(self) -> dict[str, MetricResult]:
        """Compute all metrics and return results."""
        results = {}
        for name, metric in self.metrics.items():
            try:
                results[name] = metric.compute()
            except Exception as e:
                logger.error(f"Error computing metric '{name}': {e}")
                results[name] = MetricResult(
                    name=name,
                    value={"error": str(e)},
                    units="",
                    description=f"Error: {e}",
                )
        return results

    def evaluate_trajectory(
        self,
        trajectory: TrajectoryData,
        progress_callback: Optional["Callable[[int, int], None]"] = None,
    ) -> dict[str, MetricResult]:
        """Evaluate a single trajectory.

        Args:
            trajectory: Trajectory data.
            progress_callback: Optional callback(frame, total).

        Returns:
            Dictionary of metric results.
        """
        logger.info(f"Evaluating trajectory: {trajectory.name}")

        # Reset state
        mujoco.mj_resetData(self.model, self.data)
        self._reset_metrics()

        # Capture rest positions for deformation metrics
        # Only kinematics needed for position capture (stages 2-5)
        mujoco.mj_fwdKinematics(self.model, self.data)
        if "displacement" in self.metrics:
            self.metrics["displacement"].reset_rest_positions()
        if "strain" in self.metrics:
            self.metrics["strain"].reset_rest_lengths()
        if self.visualizer:
            self.visualizer.reset_rest_positions()

        # Initialize state recorder if enabled
        recorder: Optional[StateRecorder] = None
        if self.config.record_states:
            # Determine output path
            if self.config.state_record_path:
                record_path = self.config.state_record_path
            else:
                record_path = self.config.output_dir / f"states_{trajectory.name}.npz"

            # Prepare metadata
            metadata = {
                "model_path": str(self.config.model_path),
                "trajectory_name": trajectory.name,
                "num_frames": trajectory.num_frames,
                "sample_rate": trajectory.sample_rate,
                "flexcomp_name": self.config.flexcomp_name,
            }

            # Compute timestep from sample rate
            timestep = (
                1.0 / trajectory.sample_rate if trajectory.sample_rate > 0 else None
            )

            recorder = StateRecorder(
                path=record_path,
                metadata=metadata,
                buffer_size=self.config.state_buffer_size,
                precision=self.config.state_precision,
                uniform_time=self.config.state_uniform_time,
                timestep=timestep,
            )
            logger.info(f"Recording states to: {record_path}")

        # Solve IK and step through trajectory
        n_frames = trajectory.num_frames
        state_components = self.config.state_components or DEFAULT_STATE_COMPONENTS

        # Create IK target for reference site
        ik_target = IKTarget.from_site_name(
            self.model, self._reference_site, trajectory.translations[0]
        )

        try:
            for i in range(n_frames):
                # Solve IK for this frame
                target_pos = trajectory.translations[i]
                current_target = ik_target.with_position(target_pos)
                result = self.ik_solver.solve(current_target)

                # Apply to model
                self.data.qpos[self.ik_solver.qpos_indices] = result.joint_positions

                # Step simulation to settle contacts
                mujoco.mj_forward(self.model, self.data)
                for _ in range(10):  # Short settle
                    mujoco.mj_step(self.model, self.data)

                # Record state if enabled
                if recorder is not None:
                    state = extract_state(
                        self.model,
                        self.data,
                        state_components,
                        precision=self.config.state_precision,
                        high_precision_components=self.config.state_high_precision_components,
                    )
                    recorder.append(state)

                # Update metrics
                self._update_metrics()

                if progress_callback:
                    progress_callback(i, n_frames)
        finally:
            # Ensure recorder is finalized even if exception occurs
            if recorder is not None:
                try:
                    recorder.finalize()
                except Exception as e:
                    logger.error(f"Error finalizing state recorder: {e}")

        # Compute final metrics
        return self._compute_metrics()

    def evaluate_baseline(
        self,
        trajectory: TrajectoryData,
    ) -> dict[str, MetricResult]:
        """Evaluate trajectory with baseline model.

        Args:
            trajectory: Trajectory data.

        Returns:
            Dictionary of metric results for baseline.
        """
        if self.baseline_model is None:
            raise ValueError("No baseline model configured")

        logger.info(f"Evaluating baseline for: {trajectory.name}")

        # Create temporary evaluator for baseline
        baseline_config = EvaluationConfig(
            model_path=self.config.baseline_model_path,
            flexcomp_name=self.config.flexcomp_name,
            metrics_enabled=self.config.metrics_enabled,
            visualization_enabled=False,
        )

        baseline_evaluator = PoseEvaluator(baseline_config)
        return baseline_evaluator.evaluate_trajectory(trajectory)

    def run(self) -> EvaluationResults:
        """Run full evaluation pipeline.

        Returns:
            EvaluationResults with all computed metrics.
        """
        logger.info("Starting evaluation pipeline")

        results = EvaluationResults(config=self.config)

        # Load trajectories
        loader = TrajectoryLoader()
        trajectories = []

        for path in self.config.trajectory_paths:
            try:
                traj = loader.load(path)
                traj.name = path.stem
                trajectories.append(traj)
            except Exception as e:
                logger.error(f"Failed to load trajectory {path}: {e}")

        if not trajectories:
            logger.warning("No trajectories loaded")
            return results

        # Evaluate each trajectory
        for traj in trajectories:
            try:
                traj_results = self.evaluate_trajectory(traj)
                results.trajectory_results[traj.name] = traj_results

                # Baseline comparison
                if self.baseline_model is not None:
                    baseline_results = self.evaluate_baseline(traj)
                    if results.baseline_comparison is None:
                        results.baseline_comparison = {}
                    results.baseline_comparison[traj.name] = {
                        metric_name: {
                            "primary": results.trajectory_results[traj.name][
                                metric_name
                            ].to_dict(),
                            "baseline": baseline_results[metric_name].to_dict(),
                        }
                        for metric_name in traj_results.keys()
                    }

            except Exception as e:
                logger.error(f"Error evaluating trajectory {traj.name}: {e}")

        # Aggregate results across trajectories
        results.aggregate_results = self._aggregate_results(results.trajectory_results)

        # Save results
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        results.to_json(self.config.output_dir / "results.json")
        results.to_yaml(self.config.output_dir / "results.yaml")

        # Generate visualizations
        if self.visualizer and self.config.visualization_enabled:
            self._generate_visualizations(results)

        logger.info("Evaluation complete")
        return results

    def _aggregate_results(
        self,
        trajectory_results: dict[str, dict[str, MetricResult]],
    ) -> dict[str, MetricResult]:
        """Aggregate results across trajectories.

        Args:
            trajectory_results: Per-trajectory results.

        Returns:
            Aggregated metric results.
        """
        if not trajectory_results:
            return {}

        aggregated = {}

        # Get all metric names
        metric_names = set()
        for traj_metrics in trajectory_results.values():
            metric_names.update(traj_metrics.keys())

        for metric_name in metric_names:
            # Collect values across trajectories
            values_list = []
            for _traj_name, traj_metrics in trajectory_results.items():
                if metric_name in traj_metrics:
                    result = traj_metrics[metric_name]
                    if isinstance(result.value, dict) and "error" not in result.value:
                        values_list.append(result.value)

            if not values_list:
                continue

            # Aggregate scalar values
            agg_value = {}
            for key in values_list[0].keys():
                vals = [v.get(key) for v in values_list if key in v]

                # Only aggregate numeric values
                numeric_vals = [v for v in vals if isinstance(v, (int, float))]
                if numeric_vals:
                    agg_value[f"{key}_mean"] = float(np.mean(numeric_vals))
                    agg_value[f"{key}_std"] = float(np.std(numeric_vals))
                    agg_value[f"{key}_min"] = float(np.min(numeric_vals))
                    agg_value[f"{key}_max"] = float(np.max(numeric_vals))

            if agg_value:
                aggregated[metric_name] = MetricResult(
                    name=f"{metric_name}_aggregate",
                    value=agg_value,
                    units=values_list[0].get("units", "")
                    if hasattr(values_list[0], "get")
                    else "",
                    description=f"Aggregated {metric_name} across {len(values_list)} trajectories",
                )

        return aggregated

    def _generate_visualizations(self, results: EvaluationResults) -> None:
        """Generate visualization outputs.

        Args:
            results: Evaluation results.
        """
        if self.visualizer is None:
            return

        output_dir = self.config.output_dir / "visualizations"
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Save displacement heatmap
            self.visualizer.save_screenshot(
                output_dir / "displacement_heatmap.png",
                scalar_field="displacement",
            )
            logger.info(f"Saved visualization to {output_dir}")
        except Exception as e:
            logger.error(f"Error generating visualizations: {e}")


def main():
    """CLI entry point for evaluation."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate jaw exoskeleton performance")
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=Path,
        help="Path to MuJoCo model XML",
    )
    parser.add_argument(
        "--trajectories",
        "-t",
        type=Path,
        nargs="+",
        help="Paths to HDF5 trajectory files",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("./evaluation_results"),
        help="Output directory",
    )
    parser.add_argument(
        "--baseline",
        "-b",
        type=Path,
        help="Baseline model for comparison",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Disable visualization generation",
    )

    args = parser.parse_args()

    # Load or create config
    if args.config:
        config = EvaluationConfig.from_yaml(args.config)
    elif args.model:
        config = EvaluationConfig(
            model_path=args.model,
            trajectory_paths=args.trajectories or [],
            output_dir=args.output,
            baseline_model_path=args.baseline,
            visualization_enabled=not args.no_viz,
        )
    else:
        parser.error("Either --config or --model must be specified")

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Run evaluation
    evaluator = PoseEvaluator(config)
    results = evaluator.run()

    print(f"\nResults saved to: {config.output_dir}")
    print(f"Trajectories evaluated: {len(results.trajectory_results)}")


if __name__ == "__main__":
    main()
