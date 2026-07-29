# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Gain and Bias Computation Strategies.

Modular components for computing gain_term and bias_term
based on MuJoCo's gaintype and biastype.

These are composed by CompositeActuatorMapper to handle any
combination of gain/bias types efficiently.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Union

import numpy as np

from exoforge_control.inverse.actuator_mapping.actuator_mapper_abc import (
    ActuatorBiasType,
    ActuatorGainType,
    ActuatorState,
)


class GainComputer(ABC):
    """Abstract base for gain computation strategies."""

    __slots__ = ()

    @abstractmethod
    def compute(self, state: ActuatorState) -> float | np.ndarray:
        """
        Compute gain_term given actuator state.

        Supports both scalar and vectorized computation based on state contents.
        If state.length/velocity are arrays, returns array of same shape.

        Args:
            state: Actuator state with scalar or array values.

        Returns:
            Gain value(s) matching input shape.
        """
        pass


class BiasComputer(ABC):
    """Abstract base for bias computation strategies."""

    __slots__ = ()

    @abstractmethod
    def compute(self, state: ActuatorState) -> float | np.ndarray:
        """
        Compute bias_term given actuator state.

        Supports both scalar and vectorized computation based on state contents.
        If state.length/velocity are arrays, returns array of same shape.

        Args:
            state: Actuator state with scalar or array values.

        Returns:
            Bias value(s) matching input shape.
        """
        pass


# ============================================================================
# Gain Computers
# ============================================================================


class FixedGainComputer(GainComputer):
    """
    Fixed gain: gain = gainprm[0].

    Used for simple motors where force = gain * ctrl.
    """

    __slots__ = ("_gain",)

    def __init__(self, gain: float):
        self._gain = gain

    def compute(self, state: ActuatorState) -> float | np.ndarray:
        """Return fixed gain. For array inputs, broadcasts to matching shape."""
        if isinstance(state.length, np.ndarray):
            return np.full_like(state.length, self._gain)
        return self._gain

    @property
    def gain(self) -> float:
        return self._gain


class AffineGainComputer(GainComputer):
    """
    Affine gain: gain = g0 + g1*length + g2*velocity.

    Used for actuators with state-dependent gain (e.g., dampers).
    """

    __slots__ = ("_g0", "_g1", "_g2")

    def __init__(self, g0: float, g1: float, g2: float):
        self._g0 = g0
        self._g1 = g1
        self._g2 = g2

    def compute(self, state: ActuatorState) -> float | np.ndarray:
        """Compute affine gain. Works for both scalar and array inputs."""
        return self._g0 + self._g1 * state.length + self._g2 * state.velocity

    @property
    def params(self) -> tuple[float, float, float]:
        return (self._g0, self._g1, self._g2)


class MuscleGainComputer(GainComputer):
    """
    Muscle gain using force-length-velocity relationship.

    Matches MuJoCo's mju_muscleGain function exactly:
        https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_util_misc.c
        (see mju_muscleGain starting at line 651)

    The gain is computed as: gain = -force * FL(L) * FV(V)

    Parameters (prm):
        range[2]: Operating length range [range0, range1] in units of L0.
        force: Peak active force at rest. If negative, computed as scale/acc0.
        scale: If force < 0, peak force = scale / acc0.
        lmin: Lower position range of normalized FL curve, in units of L0.
        lmax: Upper position range of normalized FL curve, in units of L0.
        vmax: Shortening velocity at which force drops to zero, in L0/s.
        fpmax: Passive force at lmax, relative to F0 (used by bias, not gain).
        fvmax: Force at saturating lengthening velocity, relative to F0.

    Length normalization:
        L0 = (lengthrange[1] - lengthrange[0]) / (range[1] - range[0])
        L = range[0] + (len - lengthrange[0]) / L0
        V = vel / (L0 * vmax)
    """

    __slots__ = (
        "_range",
        "_force",
        "_scale",
        "_lmin",
        "_lmax",
        "_vmax",
        "_fvmax",
        "_lengthrange",
        "_acc0",
    )

    def __init__(
        self,
        range: tuple[float, float] = (0.75, 1.05),
        force: float = -1.0,
        scale: float = 200.0,
        lmin: float = 0.5,
        lmax: float = 1.6,
        vmax: float = 1.5,
        fvmax: float = 1.2,
        lengthrange: tuple[float, float] = (0.0, 1.0),
        acc0: float = 1.0,
    ):
        """
        Initialize muscle gain computer.

        Args:
            range: Operating length range [range0, range1] in units of L0.
            force: Peak active force at rest. If negative, computed as scale/acc0.
            scale: If force < 0, peak force = scale / acc0.
            lmin: Lower position range of normalized FL curve, in units of L0.
            lmax: Upper position range of normalized FL curve, in units of L0.
            vmax: Shortening velocity at which force drops to zero, in L0/s.
            fvmax: Force at saturating lengthening velocity, relative to F0.
            lengthrange: Actuator length range [min, max] from mjModel.
            acc0: Norm of joint-space acceleration from unit actuator force.
        """
        self._range = range
        self._scale = scale
        self._lmin = lmin
        self._lmax = lmax
        self._vmax = vmax
        self._fvmax = fvmax
        self._lengthrange = lengthrange
        self._acc0 = acc0

        # Handle MuJoCo's force scaling convention
        if force < 0:
            self._force = scale / max(acc0, 1e-10)
        else:
            self._force = force

    def _bump(
        self, L: float | np.ndarray, a: float, mid: float, b: float
    ) -> float | np.ndarray:
        """
        Skewed bump function (quadratic spline) matching MuJoCo.

        Works for both scalar and array inputs using np.where.
        The bump peaks at 'mid' with value 1.0, and is 0 at 'a' and 'b'.
        """
        L = np.asarray(L)
        scalar_input = L.ndim == 0
        L = np.atleast_1d(L)

        left = 0.5 * (a + mid)
        right = 0.5 * (mid + b)

        result = np.zeros_like(L, dtype=float)

        # Region 1: a < L <= left
        mask1 = (L > a) & (L <= left)
        x1 = (L[mask1] - a) / (left - a)
        result[mask1] = 0.5 * x1 * x1

        # Region 2: left < L <= mid
        mask2 = (L > left) & (L <= mid)
        x2 = (mid - L[mask2]) / (mid - left)
        result[mask2] = 1.0 - 0.5 * x2 * x2

        # Region 3: mid < L <= right
        mask3 = (L > mid) & (L <= right)
        x3 = (L[mask3] - mid) / (right - mid)
        result[mask3] = 1.0 - 0.5 * x3 * x3

        # Region 4: right < L < b
        mask4 = (L > right) & (L < b)
        x4 = (b - L[mask4]) / (b - right)
        result[mask4] = 0.5 * x4 * x4

        return float(result[0]) if scalar_input else result

    def _fl(self, L: float | np.ndarray) -> float | np.ndarray:
        """
        Active force-length curve matching MuJoCo's mju_muscleGainLength.

        Single bump peaking at L=1 (optimal length).
        """
        return self._bump(L, self._lmin, 1.0, self._lmax)

    def _fv(self, V: float | np.ndarray) -> float | np.ndarray:
        """
        Force-velocity curve matching MuJoCo.

        Works for both scalar and array inputs.
        V is normalized velocity: V = velocity / (L0 * vmax)
        - V < 0: concentric (shortening), force decreases
        - V > 0: eccentric (lengthening), force increases up to fvmax
        """
        V = np.asarray(V)
        scalar_input = V.ndim == 0
        V = np.atleast_1d(V)

        c = self._fvmax - 1.0
        result = np.zeros_like(V, dtype=float)

        # -1 < V <= 0: concentric quadratic
        mask1 = (V > -1.0) & (V <= 0.0)
        result[mask1] = (1.0 + V[mask1]) ** 2

        # 0 < V <= c: eccentric quadratic
        mask2 = (V > 0.0) & (V <= c)
        result[mask2] = self._fvmax - (c - V[mask2]) ** 2 / max(c, 1e-10)

        # V > c: saturated at fvmax
        mask3 = V > c
        result[mask3] = self._fvmax

        return float(result[0]) if scalar_input else result

    def compute(self, state: ActuatorState) -> float | np.ndarray:
        """
        Compute muscle gain. Works for both scalar and array inputs.

        Args:
            state: Actuator state with scalar or array length/velocity.

        Returns:
            Gain value(s) matching input shape.
        """
        # Compute optimum length L0
        range_diff = self._range[1] - self._range[0]
        lengthrange_diff = self._lengthrange[1] - self._lengthrange[0]
        L0 = lengthrange_diff / max(range_diff, 1e-10)

        # Normalized length and velocity (matching MuJoCo exactly)
        L = self._range[0] + (state.length - self._lengthrange[0]) / max(L0, 1e-10)
        V = state.velocity / max(L0 * self._vmax, 1e-10)

        FL = self._fl(L)
        FV = self._fv(V)

        # Negative sign matches MuJoCo: return -force*FL*FV
        return -self._force * FL * FV

    @property
    def max_isometric_force(self) -> float:
        return self._force


# ============================================================================
# Bias Computers
# ============================================================================


class NoBiasComputer(BiasComputer):
    """No bias: bias = 0."""

    __slots__ = ()

    def compute(self, state: ActuatorState) -> float | np.ndarray:
        """Return zero bias. For array inputs, returns array of zeros."""
        if isinstance(state.length, np.ndarray):
            return np.zeros_like(state.length)
        return 0.0


class AffineBiasComputer(BiasComputer):
    """
    Affine bias: bias = b0 + b1*length + b2*velocity.

    Used for position/velocity servos (b1=stiffness, b2=damping).
    """

    __slots__ = ("_b0", "_b1", "_b2")

    def __init__(self, b0: float, b1: float, b2: float):
        self._b0 = b0
        self._b1 = b1
        self._b2 = b2

    def compute(self, state: ActuatorState) -> float | np.ndarray:
        """Compute affine bias. Works for both scalar and array inputs."""
        return self._b0 + self._b1 * state.length + self._b2 * state.velocity

    @property
    def params(self) -> tuple[float, float, float]:
        return (self._b0, self._b1, self._b2)


class MuscleBiasComputer(BiasComputer):
    """
    Muscle bias (passive force).

    Matches MuJoCo's mju_muscleBias function exactly:
        https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_util_misc.c
        (see mju_muscleBias starting at line 697)

    The bias is computed as: bias = -force * FP(L)

    Parameters (prm):
        range[2]: Operating length range [range0, range1] in units of L0.
        force: Peak active force at rest. If negative, computed as scale/acc0.
        scale: If force < 0, peak force = scale / acc0.
        lmin: Lower position range of normalized FL curve (unused by bias).
        lmax: Upper position range of normalized FL curve, in units of L0.
        vmax: Shortening velocity (unused by bias).
        fpmax: Passive force at lmax, relative to F0.
        fvmax: Force at saturating lengthening velocity (unused by bias).

    Length normalization:
        L0 = (lengthrange[1] - lengthrange[0]) / (range[1] - range[0])
        L = range[0] + (len - lengthrange[0]) / L0
    """

    __slots__ = (
        "_range",
        "_force",
        "_scale",
        "_lmax",
        "_fpmax",
        "_lengthrange",
        "_acc0",
    )

    def __init__(
        self,
        range: tuple[float, float] = (0.75, 1.05),
        force: float = -1.0,
        scale: float = 200.0,
        lmax: float = 1.6,
        fpmax: float = 1.3,
        lengthrange: tuple[float, float] = (0.0, 1.0),
        acc0: float = 1.0,
    ):
        """
        Initialize muscle bias computer.

        Args:
            range: Operating length range [range0, range1] in units of L0.
            force: Peak active force at rest. If negative, computed as scale/acc0.
            scale: If force < 0, peak force = scale / acc0.
            lmax: Upper position range of normalized FL curve, in units of L0.
            fpmax: Passive force at lmax, relative to F0.
            lengthrange: Actuator length range [min, max] from mjModel.
            acc0: Norm of joint-space acceleration from unit actuator force.
        """
        self._range = range
        self._scale = scale
        self._lmax = lmax
        self._fpmax = fpmax
        self._lengthrange = lengthrange
        self._acc0 = acc0

        # Handle MuJoCo's force scaling convention
        if force < 0:
            self._force = scale / max(acc0, 1e-10)
        else:
            self._force = force

    def _fp(self, L: float | np.ndarray) -> float | np.ndarray:
        """
        Passive force-length curve matching MuJoCo's mju_muscleBias (C runtime).

        Works for both scalar and array inputs.
        FP is 0 for L <= 1.0, then increases:
        - Quadratic ("half-quadratic") for 1.0 < L <= b where b = 0.5*(1+lmax)
        - Linear for L > b
        """
        L = np.asarray(L)
        scalar_input = L.ndim == 0
        L = np.atleast_1d(L)

        result = np.zeros_like(L, dtype=float)

        b = 0.5 * (1.0 + self._lmax)
        b_minus_1 = b - 1.0

        if b_minus_1 <= 0:
            return 0.0 if scalar_input else result

        # Quadratic region: 1.0 < L <= b
        mask1 = (L > 1.0) & (L <= b)
        x1 = (L[mask1] - 1.0) / b_minus_1
        result[mask1] = 0.5 * self._fpmax * x1 * x1

        # Linear region: L > b
        mask2 = L > b
        x2 = (L[mask2] - b) / b_minus_1
        result[mask2] = self._fpmax * (0.5 + x2)

        return float(result[0]) if scalar_input else result

    def compute(self, state: ActuatorState) -> float | np.ndarray:
        """
        Compute muscle bias. Works for both scalar and array inputs.

        Args:
            state: Actuator state with scalar or array length.

        Returns:
            Bias value(s) matching input shape.
        """
        # Compute optimum length L0
        range_diff = self._range[1] - self._range[0]
        lengthrange_diff = self._lengthrange[1] - self._lengthrange[0]
        L0 = lengthrange_diff / max(range_diff, 1e-10)

        # Normalized length (matching MuJoCo exactly)
        L = self._range[0] + (state.length - self._lengthrange[0]) / max(L0, 1e-10)

        FP = self._fp(L)

        # Negative sign matches MuJoCo: return -force*FP
        return -self._force * FP


# ============================================================================
# Factory Functions
# ============================================================================


def create_gain_computer(
    gain_type: Union[int, ActuatorGainType],
    gain_params: np.ndarray,
    lengthrange: tuple[float, float] = (0.0, 1.0),
    acc0: float = 1.0,
) -> GainComputer:
    """
    Create gain computer from MuJoCo gaintype and gainprm.

    Args:
        gain_type: MuJoCo gaintype (0=fixed, 1=affine, 2=muscle, 3=user) or enum.
        gain_params: MuJoCo gainprm array (10,).
            For muscle: [range0, range1, force, scale, lmin, lmax, vmax, fpmax, fvmax]
        lengthrange: Actuator length range [min, max] from mjModel.actuator_lengthrange.
        acc0: Norm of joint-space acceleration from unit actuator force
            (from mjModel.actuator_acc0). Used for muscle force auto-scaling.

    Returns:
        Configured GainComputer instance.

    Raises:
        ValueError: If gain_type is not supported.
    """
    # Convert enum to int if needed
    gt = gain_type.value if isinstance(gain_type, ActuatorGainType) else gain_type

    if gt == 0:  # FIXED
        return FixedGainComputer(float(gain_params[0]))

    elif gt == 1:  # AFFINE
        return AffineGainComputer(
            float(gain_params[0]),
            float(gain_params[1]),
            float(gain_params[2]),
        )

    elif gt == 2:  # MUSCLE
        # MuJoCo muscle gainprm layout:
        # [range0, range1, force, scale, lmin, lmax, vmax, fpmax, fvmax]
        # Defaults: range=[0.75, 1.05], force=-1, scale=200,
        # lmin=0.5, lmax=1.6, vmax=1.5, fpmax=1.3, fvmax=1.2
        return MuscleGainComputer(
            range=(
                float(gain_params[0]) if len(gain_params) > 0 else 0.75,
                float(gain_params[1]) if len(gain_params) > 1 else 1.05,
            ),
            force=float(gain_params[2]) if len(gain_params) > 2 else -1.0,
            scale=float(gain_params[3]) if len(gain_params) > 3 else 200.0,
            lmin=float(gain_params[4]) if len(gain_params) > 4 else 0.5,
            lmax=float(gain_params[5]) if len(gain_params) > 5 else 1.6,
            vmax=float(gain_params[6]) if len(gain_params) > 6 else 1.5,
            fvmax=float(gain_params[8]) if len(gain_params) > 8 else 1.2,
            lengthrange=lengthrange,
            acc0=acc0,
        )

    elif gt == 3:  # USER
        raise ValueError(
            "USER gaintype requires custom callback, not supported in mapper"
        )

    else:
        raise ValueError(f"Unsupported gain type: {gain_type}")


def create_bias_computer(
    bias_type: Union[int, ActuatorBiasType],
    bias_params: np.ndarray,
    lengthrange: tuple[float, float] = (0.0, 1.0),
    acc0: float = 1.0,
) -> BiasComputer:
    """
    Create bias computer from MuJoCo biastype and biasprm.

    Args:
        bias_type: MuJoCo biastype (0=none, 1=affine, 2=muscle, 3=user) or enum.
        bias_params: MuJoCo biasprm array (10,).
            For muscle: [range0, range1, force, scale, lmin, lmax, vmax, fpmax, fvmax]
        lengthrange: Actuator length range [min, max] from mjModel.actuator_lengthrange.
        acc0: Norm of joint-space acceleration from unit actuator force
            (from mjModel.actuator_acc0). Used for muscle force auto-scaling.

    Returns:
        Configured BiasComputer instance.

    Raises:
        ValueError: If bias_type is not supported.
    """
    # Convert enum to int if needed
    bt = bias_type.value if isinstance(bias_type, ActuatorBiasType) else bias_type

    if bt == 0:  # NONE
        return NoBiasComputer()

    elif bt == 1:  # AFFINE
        return AffineBiasComputer(
            float(bias_params[0]),
            float(bias_params[1]),
            float(bias_params[2]),
        )

    elif bt == 2:  # MUSCLE
        # MuJoCo muscle biasprm layout is same as gainprm:
        # [range0, range1, force, scale, lmin, lmax, vmax, fpmax, fvmax]
        return MuscleBiasComputer(
            range=(
                float(bias_params[0]) if len(bias_params) > 0 else 0.75,
                float(bias_params[1]) if len(bias_params) > 1 else 1.05,
            ),
            force=float(bias_params[2]) if len(bias_params) > 2 else -1.0,
            scale=float(bias_params[3]) if len(bias_params) > 3 else 200.0,
            lmax=float(bias_params[5]) if len(bias_params) > 5 else 1.6,
            fpmax=float(bias_params[7]) if len(bias_params) > 7 else 1.3,
            lengthrange=lengthrange,
            acc0=acc0,
        )

    elif bt == 3:  # USER
        raise ValueError(
            "USER biastype requires custom callback, not supported in mapper"
        )

    else:
        raise ValueError(f"Unsupported bias type: {bias_type}")
