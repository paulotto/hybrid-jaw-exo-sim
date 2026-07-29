# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Exoforge Evaluation Test Suite
==============================

Comprehensive tests for the exoforge_evaluation package.

Test Modules:
    test_base_metric: Tests for MetricResult and BaseMetric
    test_trajectory_loader: Tests for HDF5 loading and IK solver
    test_metrics: Tests for all evaluation metrics
    test_visualization: Tests for PyVista visualization
    test_pose_evaluator: Tests for main evaluator orchestration

Running Tests:
    pytest src/exoforge_evaluation/test/ -v
    pytest src/exoforge_evaluation/test/ -v --tb=short  # shorter traceback
    pytest src/exoforge_evaluation/test/ -v -x  # stop on first failure

Coverage:
    pytest src/exoforge_evaluation/test/ --cov=exoforge_evaluation
"""
