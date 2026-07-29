# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Bilateral Symmetry Constraint Wrapper.

Decorator pattern for enforcing symmetric activations
between paired left/right actuators.

Useful for jaw exoskeletons and bilateral limb systems where
symmetric muscle activation is desired for balanced loading.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from exoforge_control.inverse.force_distribution.force_distributor_abc import (
    ActuatorConstraints,
    ForceDistributionResult,
    ForceDistributor,
    TorqueWeights,
)

logger = logging.getLogger(__name__)


class SymmetryMode:
    """Symmetry enforcement modes."""

    AVERAGE = "average"  # Average left/right forces
    MAX = "max"  # Use maximum of pair
    MIN = "min"  # Use minimum of pair
    LEFT = "left"  # Use left value for both
    RIGHT = "right"  # Use right value for both


class BilateralSymmetryWrapper(ForceDistributor):
    """
    Wrapper that enforces bilateral symmetry on actuator forces.

    For jaw/limb models with paired left/right actuators, this wrapper
    post-processes the solution to enforce symmetric activations.

    Modes:
        - "average": Average forces between pairs (default, preserves total)
        - "max": Use maximum force for both (conservative)
        - "min": Use minimum force for both (gentle)
        - "left"/"right": Copy one side to the other

    Note: Post-processing may slightly violate the torque constraint.
    For exact symmetry with torque matching, consider reformulating
    the optimization with symmetry constraints directly.

    Example:
        >>> base_distributor = QuadraticProgramDistributor()
        >>> pairs = [(0, 3), (1, 4), (2, 5)]  # Indices of paired actuators
        >>> wrapper = BilateralSymmetryWrapper(base_distributor, pairs)
        >>> result = wrapper.distribute(tau, M, constraints)
    """

    def __init__(
        self,
        wrapped_distributor: ForceDistributor,
        actuator_pairs: Sequence[tuple[int, int]],
        mode: str = SymmetryMode.AVERAGE,
    ):
        """
        Initialize symmetry wrapper.

        Args:
            wrapped_distributor: Base distributor to wrap.
            actuator_pairs: List of (left_idx, right_idx) index pairs.
            mode: Symmetry enforcement mode.
        """
        self._wrapped = wrapped_distributor
        self._pairs = list(actuator_pairs)
        self._mode = mode

        valid_modes = {
            SymmetryMode.AVERAGE,
            SymmetryMode.MAX,
            SymmetryMode.MIN,
            SymmetryMode.LEFT,
            SymmetryMode.RIGHT,
        }
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode '{mode}'. Must be one of {valid_modes}")

    @property
    def method_name(self) -> str:
        return f"{self._wrapped.method_name}_symmetric_{self._mode}"

    @property
    def supports_constraints(self) -> bool:
        return self._wrapped.supports_constraints

    @property
    def wrapped_distributor(self) -> ForceDistributor:
        """Get the wrapped distributor."""
        return self._wrapped

    @property
    def actuator_pairs(self) -> list[tuple[int, int]]:
        """Get bilateral actuator pairs."""
        return self._pairs

    def distribute(
        self,
        required_torques: NDArray[np.floating],
        moment_matrix: NDArray[np.floating],
        constraints: ActuatorConstraints | None = None,
        torque_weights: TorqueWeights | None = None,
    ) -> ForceDistributionResult:
        """
        Distribute with bilateral symmetry enforcement.

        Args:
            required_torques: Required joint torques.
            moment_matrix: Actuator moment arm matrix.
            constraints: Optional actuator constraints.
            torque_weights: Optional DOF prioritization.

        Returns:
            ForceDistributionResult with symmetrized forces.
        """
        # First distribute with base distributor
        base_result = self._wrapped.distribute(
            required_torques, moment_matrix, constraints, torque_weights
        )

        # Apply symmetry
        symmetric_forces = self._apply_symmetry(base_result.actuator_forces)

        # Recompute residuals with symmetric forces
        if base_result.is_trajectory:
            if moment_matrix.ndim == 2:
                residuals = required_torques - symmetric_forces @ moment_matrix.T
            else:
                residuals = required_torques - np.einsum(
                    "tij,tj->ti", moment_matrix, symmetric_forces
                )
        else:
            residuals = required_torques - moment_matrix @ symmetric_forces

        # Recompute costs
        if constraints is not None and constraints.weights is not None:
            weights = constraints.weights
        else:
            weights = np.ones(symmetric_forces.shape[-1])

        if base_result.is_trajectory:
            costs = np.sum((weights * symmetric_forces) ** 2, axis=1)
        else:
            costs = float(np.sum((weights * symmetric_forces) ** 2))

        return ForceDistributionResult(
            actuator_forces=symmetric_forces,
            residual_torque=residuals,
            cost=costs,
            feasible=base_result.feasible,
            method=self.method_name,
            actuation_case=base_result.actuation_case,
            iterations=base_result.iterations,
        )

    def _apply_symmetry(self, forces: NDArray[np.floating]) -> NDArray[np.floating]:
        """
        Apply symmetry constraint to forces.

        Args:
            forces: (num_actuators,) or (num_timesteps, num_actuators).

        Returns:
            Symmetrized forces with same shape.
        """
        forces = forces.copy()
        is_trajectory = forces.ndim == 2

        for left_idx, right_idx in self._pairs:
            if is_trajectory:
                left_vals = forces[:, left_idx]
                right_vals = forces[:, right_idx]
            else:
                left_vals = forces[left_idx]
                right_vals = forces[right_idx]

            if self._mode == SymmetryMode.AVERAGE:
                symmetric = (left_vals + right_vals) / 2
            elif self._mode == SymmetryMode.MAX:
                symmetric = np.maximum(left_vals, right_vals)
            elif self._mode == SymmetryMode.MIN:
                symmetric = np.minimum(left_vals, right_vals)
            elif self._mode == SymmetryMode.LEFT:
                symmetric = left_vals
            else:  # RIGHT
                symmetric = right_vals

            if is_trajectory:
                forces[:, left_idx] = symmetric
                forces[:, right_idx] = symmetric
            else:
                forces[left_idx] = symmetric
                forces[right_idx] = symmetric

        return forces


def create_symmetric_distributor(
    base_distributor: ForceDistributor,
    actuator_names: list[str],
    left_suffix: str = "_left",
    right_suffix: str = "_right",
    mode: str = SymmetryMode.AVERAGE,
) -> BilateralSymmetryWrapper:
    """
    Create symmetric distributor by auto-detecting bilateral pairs from names.

    Matches actuators with identical base names but different left/right suffixes.

    Args:
        base_distributor: Base distributor to wrap.
        actuator_names: List of actuator names (must have left/right suffixes).
        left_suffix: Suffix for left-side actuators.
        right_suffix: Suffix for right-side actuators.
        mode: Symmetry enforcement mode.

    Returns:
        BilateralSymmetryWrapper with detected pairs.

    Example:
        >>> names = ["temporalis_left", "masseter_left", "temporalis_right", "masseter_right"]
        >>> wrapper = create_symmetric_distributor(PseudoInverseDistributor(), names)
        >>> # Automatically detects pairs: [(0, 2), (1, 3)]
    """
    # Build mapping from base name to indices
    left_muscles: dict[str, int] = {}
    right_muscles: dict[str, int] = {}

    for idx, name in enumerate(actuator_names):
        if name.endswith(left_suffix):
            base = name[: -len(left_suffix)]
            left_muscles[base] = idx
        elif name.endswith(right_suffix):
            base = name[: -len(right_suffix)]
            right_muscles[base] = idx

    # Find matching pairs
    pairs: list[tuple[int, int]] = []
    for base_name in left_muscles:
        if base_name in right_muscles:
            pairs.append((left_muscles[base_name], right_muscles[base_name]))

    if not pairs:
        logger.warning(
            f"No bilateral pairs found with suffixes '{left_suffix}'/'{right_suffix}'. "
            f"Actuator names: {actuator_names}"
        )

    return BilateralSymmetryWrapper(base_distributor, pairs, mode)


def create_jaw_muscle_pairs(
    actuator_names: list[str],
) -> list[tuple[int, int]]:
    """
    Create bilateral pairs for jaw muscle models.

    Handles common naming conventions for jaw muscles:
        - temporalis_posterior_left / temporalis_posterior_right
        - masseter_superficial_L / masseter_superficial_R
        - lat_pterygoid_sup_l / lat_pterygoid_sup_r

    Args:
        actuator_names: List of muscle names.

    Returns:
        List of (left_idx, right_idx) tuples.

    Example:
        >>> names = [
        ...     "temporalis_posterior_left",
        ...     "temporalis_posterior_right",
        ...     "masseter_superficial_left",
        ...     "masseter_superficial_right",
        ... ]
        >>> pairs = create_jaw_muscle_pairs(names)
        >>> # Returns: [(0, 1), (2, 3)]
    """
    # Common suffix patterns for left/right
    left_patterns = [
        r"_left$",
        r"_l$",
        r"_L$",
        r"Left$",
        r"\.l$",
        r"\.L$",
    ]
    right_patterns = [
        r"_right$",
        r"_r$",
        r"_R$",
        r"Right$",
        r"\.r$",
        r"\.R$",
    ]

    def get_base_name(name: str, patterns: list[str]) -> str | None:
        """Extract base name by removing pattern."""
        for pattern in patterns:
            match = re.search(pattern, name)
            if match:
                return name[: match.start()]
        return None

    # Map base names to indices
    left_muscles: dict[str, int] = {}
    right_muscles: dict[str, int] = {}

    for idx, name in enumerate(actuator_names):
        left_base = get_base_name(name, left_patterns)
        if left_base:
            left_muscles[left_base] = idx
            continue

        right_base = get_base_name(name, right_patterns)
        if right_base:
            right_muscles[right_base] = idx

    # Match pairs
    pairs: list[tuple[int, int]] = []
    for base_name in left_muscles:
        if base_name in right_muscles:
            pairs.append((left_muscles[base_name], right_muscles[base_name]))

    logger.debug(f"Found {len(pairs)} bilateral jaw muscle pairs")
    return pairs
