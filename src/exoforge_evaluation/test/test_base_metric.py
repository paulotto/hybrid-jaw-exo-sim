#!/usr/bin/env python3
# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Tests for Base Metric Classes
=============================

Tests MetricResult dataclass and BaseMetric abstract interface.
"""

from typing import Any

import numpy as np
import pytest

from exoforge_evaluation.core.base_metric import BaseMetric, MetricResult


class TestMetricResult:
    """Test suite for MetricResult dataclass."""

    def test_creation_with_values(self):
        """Test creating MetricResult with values parameter."""
        result = MetricResult(
            name="test_metric",
            values={"mean": 1.5, "std": 0.2},
        )
        assert result.name == "test_metric"
        assert result.values == {"mean": 1.5, "std": 0.2}

    def test_creation_with_value_alias(self):
        """Test creating MetricResult with value parameter (alias)."""
        result = MetricResult(
            name="test_metric",
            value={"mean": 1.5, "std": 0.2},
        )
        assert result.name == "test_metric"
        # value should be copied to values in __post_init__
        assert result.values == {"mean": 1.5, "std": 0.2}

    def test_units_and_description(self):
        """Test optional units and description fields."""
        result = MetricResult(
            name="force_metric",
            values={"max_force": 10.0},
            units="N",
            description="Maximum contact force",
        )
        assert result.units == "N"
        assert result.description == "Maximum contact force"

    def test_metadata(self):
        """Test metadata field."""
        meta = {"timestamp": "2024-01-01", "source": "test"}
        result = MetricResult(
            name="test",
            values={"x": 1},
            metadata=meta,
        )
        assert result.metadata == meta

    def test_to_dict(self):
        """Test serialization to dictionary."""
        result = MetricResult(
            name="test_metric",
            values={"a": 1, "b": 2},
            units="mm",
            description="Test",
        )
        d = result.to_dict()

        assert d["name"] == "test_metric"
        assert d["values"] == {"a": 1, "b": 2}
        assert d["units"] == "mm"
        assert d["description"] == "Test"

    def test_to_dict_with_numpy_arrays(self):
        """Test serialization handles numpy arrays."""
        result = MetricResult(
            name="array_metric",
            values={
                "array": np.array([1, 2, 3]),
                "scalar": np.float64(1.5),
            },
        )
        d = result.to_dict()

        # Arrays should be converted to lists
        assert d["values"]["array"] == [1, 2, 3]
        assert d["values"]["scalar"] == 1.5

    def test_to_dict_nested_arrays(self):
        """Test serialization handles nested numpy arrays."""
        result = MetricResult(
            name="nested",
            values={
                "outer": {
                    "inner": np.array([[1, 2], [3, 4]]),
                }
            },
        )
        d = result.to_dict()

        assert d["values"]["outer"]["inner"] == [[1, 2], [3, 4]]


class DummyMetric(BaseMetric):
    """Concrete implementation for testing abstract class."""

    def name(self) -> str:
        return "dummy_metric"

    def compute(self, model: Any, data: Any) -> MetricResult:
        return MetricResult(
            name=self.name(),
            values={"computed": True},
        )


class TestBaseMetric:
    """Test suite for BaseMetric abstract interface."""

    def test_abstract_instantiation_fails(self):
        """Test that BaseMetric cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseMetric()  # type: ignore

    def test_concrete_implementation(self):
        """Test that concrete implementations work."""
        metric = DummyMetric()
        assert metric.name() == "dummy_metric"

    def test_compute_returns_metric_result(self):
        """Test that compute returns MetricResult."""
        metric = DummyMetric()
        result = metric.compute(None, None)

        assert isinstance(result, MetricResult)
        assert result.name == "dummy_metric"
        assert result.values == {"computed": True}


class TestMetricResultEdgeCases:
    """Edge case tests for MetricResult."""

    def test_empty_values(self):
        """Test with empty values dict."""
        result = MetricResult(name="empty", values={})
        assert result.to_dict()["values"] == {}

    def test_none_metadata(self):
        """Test default empty metadata."""
        result = MetricResult(name="test", values={"x": 1})
        # Default metadata is empty dict, not None
        assert result.metadata == {}
        # to_dict should handle empty metadata
        d = result.to_dict()
        assert "metadata" in d

    def test_complex_nested_values(self):
        """Test deeply nested values structure."""
        result = MetricResult(
            name="complex",
            values={
                "level1": {
                    "level2": {
                        "level3": [1, 2, 3],
                    },
                },
                "list_of_dicts": [
                    {"a": 1},
                    {"b": 2},
                ],
            },
        )
        d = result.to_dict()

        assert d["values"]["level1"]["level2"]["level3"] == [1, 2, 3]
        assert d["values"]["list_of_dicts"] == [{"a": 1}, {"b": 2}]
