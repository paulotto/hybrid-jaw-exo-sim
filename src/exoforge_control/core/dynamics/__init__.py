# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Forward Dynamics Models.

Abstract base class and implementations for forward dynamics
used in model-based control algorithms.
"""

try:
    from exoforge_control.core.dynamics.dynamics_model_abc import ForwardDynamicsModel
except ImportError:  # pragma: no cover
    ForwardDynamicsModel = None  # type: ignore[misc, assignment]

try:
    from exoforge_control.core.dynamics.neural_dynamics_torch2jax import (
        TORCH2JAX_AVAILABLE,
        NeuralDynamicsTorch2Jax,
    )
except ImportError:
    NeuralDynamicsTorch2Jax = None  # type: ignore[misc, assignment]
    TORCH2JAX_AVAILABLE = False

__all__ = [
    "ForwardDynamicsModel",
    "NeuralDynamicsTorch2Jax",
    "TORCH2JAX_AVAILABLE",
]
