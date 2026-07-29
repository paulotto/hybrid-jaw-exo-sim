# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
State and Control Normalization Utilities.

Provides normalization/denormalization for states and controls
to improve numerical conditioning of control problems.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class NormalizationParameters:
    """
    Parameters for normalization.

    Attributes:
        mean: Mean values for centering.
        std: Standard deviations for scaling.
    """

    mean: np.ndarray
    std: np.ndarray

    def __post_init__(self):
        # Prevent division by zero
        self.std = np.where(self.std < 1e-8, 1.0, self.std)


class StateNormalizer:
    """
    State normalization for control algorithms.

    Normalizes states to zero mean and unit variance to improve
    numerical conditioning of optimization problems.

    Example:
        >>> normalizer = StateNormalizer.from_data(state_data)
        >>> normalized = normalizer.normalize(state)
        >>> original = normalizer.denormalize(normalized)
    """

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
    ):
        """
        Initialize normalizer.

        Args:
            mean: Mean values (num_states,).
            std: Standard deviations (num_states,).
        """
        self._params = NormalizationParameters(
            mean=np.asarray(mean),
            std=np.asarray(std),
        )

    @classmethod
    def from_data(
        cls,
        data: np.ndarray,
        axis: int = 0,
    ) -> "StateNormalizer":
        """
        Create normalizer from data statistics.

        Args:
            data: State data (num_samples, num_states) or similar.
            axis: Axis along which to compute statistics.

        Returns:
            Configured normalizer.
        """
        mean = np.mean(data, axis=axis)
        std = np.std(data, axis=axis)
        return cls(mean, std)

    @classmethod
    def from_bounds(
        cls,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> "StateNormalizer":
        """
        Create normalizer from bounds.

        Normalizes to [-1, 1] range.

        Args:
            lower: Lower bounds (num_states,).
            upper: Upper bounds (num_states,).

        Returns:
            Configured normalizer.
        """
        mean = (upper + lower) / 2
        std = (upper - lower) / 2
        return cls(mean, std)

    @classmethod
    def identity(cls, num_states: int) -> "StateNormalizer":
        """
        Create identity normalizer (no normalization).

        Args:
            num_states: State dimension.

        Returns:
            Identity normalizer.
        """
        return cls(
            mean=np.zeros(num_states),
            std=np.ones(num_states),
        )

    def normalize(self, state: np.ndarray) -> np.ndarray:
        """
        Normalize state(s).

        Args:
            state: State(s) to normalize (..., num_states).

        Returns:
            Normalized state(s).
        """
        return (state - self._params.mean) / self._params.std

    def denormalize(self, normalized: np.ndarray) -> np.ndarray:
        """
        Denormalize state(s).

        Args:
            normalized: Normalized state(s) (..., num_states).

        Returns:
            Original state(s).
        """
        return normalized * self._params.std + self._params.mean

    def normalize_delta(self, delta: np.ndarray) -> np.ndarray:
        """
        Normalize state deltas (differences).

        Only scales by std, does not shift.

        Args:
            delta: State delta(s).

        Returns:
            Normalized delta(s).
        """
        return delta / self._params.std

    def denormalize_delta(self, normalized_delta: np.ndarray) -> np.ndarray:
        """
        Denormalize state deltas.

        Args:
            normalized_delta: Normalized delta(s).

        Returns:
            Original delta(s).
        """
        return normalized_delta * self._params.std

    @property
    def mean(self) -> np.ndarray:
        """Returns mean values."""
        return self._params.mean

    @property
    def std(self) -> np.ndarray:
        """Returns standard deviations."""
        return self._params.std

    def get_params(self) -> NormalizationParameters:
        """Returns normalization parameters."""
        return self._params


class ControlNormalizer:
    """
    Control normalization for control algorithms.

    Similar to StateNormalizer but for control inputs.
    Also provides methods to handle control bounds and clipping.

    Example:
        >>> normalizer = ControlNormalizer.from_bounds(
        ...     lower=np.array([-10, -10]),
        ...     upper=np.array([10, 10]),
        ... )
        >>> normalized = normalizer.normalize(control)
    """

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        lower: Optional[np.ndarray] = None,
        upper: Optional[np.ndarray] = None,
    ):
        """
        Initialize normalizer.

        Args:
            mean: Mean values (num_controls,).
            std: Standard deviations (num_controls,).
            lower: Lower bounds (optional).
            upper: Upper bounds (optional).
        """
        self._params = NormalizationParameters(
            mean=np.asarray(mean),
            std=np.asarray(std),
        )
        self._lower = lower
        self._upper = upper

    @classmethod
    def from_bounds(
        cls,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> "ControlNormalizer":
        """
        Create normalizer from control bounds.

        Normalizes to [-1, 1] range.

        Args:
            lower: Lower bounds (num_controls,).
            upper: Upper bounds (num_controls,).

        Returns:
            Configured normalizer.
        """
        lower = np.asarray(lower)
        upper = np.asarray(upper)
        mean = (upper + lower) / 2
        std = (upper - lower) / 2
        return cls(mean, std, lower, upper)

    @classmethod
    def identity(cls, num_controls: int) -> "ControlNormalizer":
        """
        Create identity normalizer.

        Args:
            num_controls: Control dimension.

        Returns:
            Identity normalizer.
        """
        return cls(
            mean=np.zeros(num_controls),
            std=np.ones(num_controls),
        )

    def normalize(self, control: np.ndarray) -> np.ndarray:
        """Normalize control(s)."""
        return (control - self._params.mean) / self._params.std

    def denormalize(self, normalized: np.ndarray) -> np.ndarray:
        """Denormalize control(s)."""
        return normalized * self._params.std + self._params.mean

    def clip(self, control: np.ndarray) -> np.ndarray:
        """
        Clip control to bounds.

        Args:
            control: Control(s) to clip.

        Returns:
            Clipped control(s).
        """
        if self._lower is None and self._upper is None:
            return control
        return np.clip(control, self._lower, self._upper)

    def normalize_and_clip(self, control: np.ndarray) -> np.ndarray:
        """
        Normalize and clip to [-1, 1].

        Args:
            control: Control(s).

        Returns:
            Normalized and clipped control(s).
        """
        normalized = self.normalize(control)
        return np.clip(normalized, -1, 1)

    @property
    def mean(self) -> np.ndarray:
        """Returns mean values."""
        return self._params.mean

    @property
    def std(self) -> np.ndarray:
        """Returns standard deviations."""
        return self._params.std

    @property
    def bounds(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Returns (lower, upper) bounds if set."""
        if self._lower is None or self._upper is None:
            return None
        return self._lower, self._upper

    def get_params(self) -> NormalizationParameters:
        """Returns normalization parameters."""
        return self._params
