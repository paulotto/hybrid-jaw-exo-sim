# Copyright 2026 Paul-Otto Müller
# SPDX-License-Identifier: Apache-2.0
"""
Torch2JAX Neural Dynamics Wrapper.

Provides a bridge between PyTorch dynamics models and JAX-based
control algorithms using torch2jax for full differentiability support.

How torch2jax works:
--------------------
torch2jax does NOT convert PyTorch model architecture to JAX. Instead, it:

1. Wraps the PyTorch function as a JAX-compatible callable
2. At runtime, converts JAX arrays → PyTorch tensors
3. Executes the actual PyTorch model (with all layers, dropout, batch norm, etc.)
4. Converts PyTorch outputs → JAX arrays
5. For gradients, uses JAX's custom_vjp to bridge PyTorch's autograd

So the model runs AS PyTorch - JAX sees it as a black-box differentiable function.
All neurons, layers, activations execute in PyTorch; JAX just handles the
array conversions and gradient routing.
"""

from typing import Any, Callable, Dict, List, Optional, cast

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn as nn

from exoforge_control.core.dynamics.dynamics_model_abc import ForwardDynamicsModel

# Try to import torch2jax - provide helpful error if not installed
try:
    from torch2jax import t2j

    TORCH2JAX_AVAILABLE = True
except ImportError:
    TORCH2JAX_AVAILABLE = False

    def t2j(thing: Any) -> Any:  # type: ignore[misc]
        """Placeholder when torch2jax not available."""
        raise ImportError("torch2jax not installed")


# Try to import exoforge_ml types for prediction mode handling
try:
    from exoforge_ml.dynamics.config import (
        PredictionMode as _PredictionMode,
        ResidualTarget as _ResidualTarget,
    )

    EXOFORGE_ML_AVAILABLE = True

    # Use actual types
    PredictionMode = _PredictionMode
    ResidualTarget = _ResidualTarget
except ImportError:
    EXOFORGE_ML_AVAILABLE = False

    # Create placeholder classes for comparison when exoforge_ml not available
    class _PredictionModePlaceholder:  # type: ignore[no-redef]
        DIRECT = "direct"
        RESIDUAL = "residual"

    class _ResidualTargetPlaceholder:  # type: ignore[no-redef]
        DELTA = "delta"
        DELTA_NORMALIZED = "delta_normalized"

    PredictionMode = _PredictionModePlaceholder  # type: ignore[misc,assignment]
    ResidualTarget = _ResidualTargetPlaceholder  # type: ignore[misc,assignment]


class NeuralDynamicsTorch2Jax(ForwardDynamicsModel):
    """
    Wrapper that converts PyTorch DynamicsModel to JAX-compatible dynamics.

    Uses torch2jax library to bridge PyTorch models to JAX with full autodiff
    support. This enables gradient-based optimization of control parameters when
    using learned dynamics models.

    How it works:
    -------------
    torch2jax wraps PyTorch functions as JAX callables. At each forward pass:
    1. JAX arrays are converted to PyTorch tensors
    2. The PyTorch model executes normally (all layers, activations, etc.)
    3. PyTorch outputs are converted back to JAX arrays

    For differentiation, torch2jax registers custom VJP rules that:
    1. Run PyTorch's autograd for the backward pass
    2. Convert PyTorch gradients to JAX gradients

    Key features:
    - Converts discrete-time forward() to continuous-time state_dot()
    - Handles batch dimension conversion (PyTorch batched, diffmpc unbatched)
    - Supports different prediction modes (DIRECT, RESIDUAL with DELTA/DELTA_NORMALIZED)
    - Full JAX autodiff compatibility (jax.grad, jax.jit, jax.vmap)

    Example:
        >>> from exoforge_ml.dynamics.models import MLPDynamics
        >>> from exoforge_control.core.dynamics import NeuralDynamicsTorch2Jax
        >>>
        >>> # Load trained PyTorch model
        >>> torch_model = MLPDynamics.load("model.pt")
        >>>
        >>> # Wrap for control use
        >>> dynamics = NeuralDynamicsTorch2Jax(
        ...     pytorch_model=torch_model,
        ...     dt=0.01,  # Integration timestep
        ... )
        >>>
        >>> # Compute state derivative
        >>> dx_dt = dynamics.state_dot(state, control)
    """

    def __init__(
        self,
        pytorch_model: nn.Module,
        dt: float,
        state_names: Optional[List[str]] = None,
        control_names: Optional[List[str]] = None,
        use_jit: bool = True,
        device: str = "cpu",
    ):
        """
        Initialize the torch2jax dynamics wrapper.

        Args:
            pytorch_model: PyTorch dynamics model (DynamicsModel from exoforge_ml
                or any nn.Module with forward(state, action, dt) interface).
            dt: Timestep for discrete-to-continuous conversion.
            state_names: Optional names for state variables.
            control_names: Optional names for control variables.
            use_jit: Whether to JIT-compile the JAX function.
            device: Device for PyTorch model ("cpu" or "cuda").

        Raises:
            ImportError: If torch2jax is not installed.
            ValueError: If model interface is incompatible.
        """
        if not TORCH2JAX_AVAILABLE:
            raise ImportError(
                "torch2jax is required for NeuralDynamicsTorch2Jax. "
                "Install it with: pip install torch2jax"
            )

        # Store PyTorch model reference
        self._pytorch_model: nn.Module = pytorch_model.to(device)
        self._pytorch_model.eval()  # Set to eval mode for inference
        self._device: str = device
        self._dt: float = dt
        self._use_jit: bool = use_jit

        # Extract model dimensions using getattr to avoid type errors
        num_states: int
        num_controls: int

        state_dim = getattr(pytorch_model, "state_dim", None)
        action_dim = getattr(pytorch_model, "action_dim", None)
        input_dim = getattr(pytorch_model, "input_dim", None)
        output_dim = getattr(pytorch_model, "output_dim", None)

        if state_dim is not None and action_dim is not None:
            num_states = int(state_dim)
            num_controls = int(action_dim)
        elif input_dim is not None and output_dim is not None:
            # Try to infer from input/output dims
            # Assume input_dim = state_dim + action_dim, output_dim = state_dim
            num_states = int(output_dim)
            num_controls = int(input_dim) - num_states
        else:
            raise ValueError(
                "Cannot infer state/control dimensions from model. "
                "Model should have state_dim/action_dim or input_dim/output_dim attributes."
            )

        # Initialize base class
        super().__init__(
            num_states=num_states,
            num_controls=num_controls,
            state_names=state_names,
            control_names=control_names,
        )

        # Detect prediction mode if available
        self._prediction_mode: Optional[Any] = getattr(
            pytorch_model, "prediction_mode", None
        )
        self._residual_target: Optional[Any] = getattr(
            pytorch_model, "residual_target", None
        )
        self._is_delta_normalized: bool = self._check_delta_normalized()

        # JAX function placeholder (set up lazily or immediately)
        self._jax_forward_fn: Optional[Callable[..., Any]] = None

        # Set up the differentiable JAX wrapper
        self._setup_jax_bridge()

    def _check_delta_normalized(self) -> bool:
        """Check if model outputs normalized deltas (dx/dt directly)."""
        if self._prediction_mode is None or self._residual_target is None:
            return False

        # Compare by value since we might have placeholder enums
        pred_mode_val = getattr(self._prediction_mode, "value", self._prediction_mode)
        res_target_val = getattr(self._residual_target, "value", self._residual_target)

        return pred_mode_val == "residual" and res_target_val == "delta_normalized"

    def _setup_jax_bridge(self) -> None:
        """
        Set up the JAX-compatible bridge using torch2jax.

        This creates a JAX function that:
        1. Takes JAX arrays as input
        2. Internally converts to PyTorch, runs the model, converts back
        3. Supports JAX autodiff through torch2jax's custom VJP rules
        """
        # Reference to model and device for closure
        model = self._pytorch_model
        device = self._device

        # Create the torch function that will be wrapped
        def torch_forward_fn(
            state: torch.Tensor, control: torch.Tensor
        ) -> torch.Tensor:
            """
            PyTorch forward pass.

            This function runs entirely in PyTorch. torch2jax handles
            the JAX↔PyTorch array conversions around this function.
            """
            # Ensure proper device and dtype
            state = state.to(device=device, dtype=torch.float32)
            control = control.to(device=device, dtype=torch.float32)

            # Add batch dimension if needed (model expects batched input)
            state_batched = state.unsqueeze(0) if state.dim() == 1 else state
            control_batched = control.unsqueeze(0) if control.dim() == 1 else control

            # Concatenate state and control as model input
            x = torch.cat([state_batched, control_batched], dim=-1)

            # Call the network's internal forward
            # Use _forward_impl to get raw network output (before prediction mode handling)
            # This gives us the network's direct output which we'll convert to state_dot
            forward_impl = getattr(model, "_forward_impl", None)
            if forward_impl is not None and callable(forward_impl):
                output = cast(torch.Tensor, forward_impl(x))
            else:
                # Fallback for generic nn.Module
                output = model(x)

            # Remove batch dimension
            return output.squeeze(0)

        # Convert the torch function to a JAX function using torch2jax
        # t2j creates a JAX-compatible wrapper with autodiff support
        self._jax_forward_fn = t2j(torch_forward_fn)

        # Optionally JIT compile for better performance
        if self._use_jit and self._jax_forward_fn is not None:
            self._jax_forward_fn = jax.jit(self._jax_forward_fn)

    def _network_output_to_state_dot(
        self,
        network_output: jnp.ndarray,
        state: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Convert network output to continuous-time state derivative.

        Handles different prediction modes:
        - DIRECT: output is next_state, compute (next_state - state) / dt
        - RESIDUAL + DELTA: output is delta, compute delta / dt
        - RESIDUAL + DELTA_NORMALIZED: output is already dx/dt

        Args:
            network_output: Raw output from neural network.
            state: Current state (for DIRECT mode).

        Returns:
            State derivative dx/dt.
        """
        if self._is_delta_normalized:
            # Output is already dx/dt - pass through directly
            return network_output

        # Get prediction mode values for comparison
        pred_mode_val = getattr(self._prediction_mode, "value", self._prediction_mode)
        res_target_val = getattr(self._residual_target, "value", self._residual_target)

        if pred_mode_val == "direct":
            # output = next_state
            # dx/dt ≈ (next_state - state) / dt
            return (network_output - state) / self._dt

        elif pred_mode_val == "residual":
            if res_target_val == "delta":
                # output = next_state - state (delta)
                # dx/dt ≈ delta / dt
                return network_output / self._dt
            else:
                # DELTA_NORMALIZED: output is dx/dt
                return network_output

        else:
            # Default: assume output is delta (most common for learned dynamics)
            # dx/dt ≈ delta / dt
            return network_output / self._dt

    def state_dot(
        self,
        state: jnp.ndarray,
        control: jnp.ndarray,
        params: Optional[Dict[str, Any]] = None,
    ) -> jnp.ndarray:
        """
        Compute continuous-time state derivative using neural network.

        This is the non-differentiable version optimized for speed.
        Uses direct PyTorch execution without JAX tracing overhead.

        Args:
            state: Current state vector (num_states,).
            control: Control input vector (num_controls,).
            params: Optional parameters (unused, for API compatibility).

        Returns:
            State derivative dx/dt (num_states,).
        """
        # Convert JAX arrays to numpy, then to torch
        state_np = np.asarray(state)
        control_np = np.asarray(control)

        state_torch = torch.from_numpy(state_np).float().to(self._device)
        control_torch = torch.from_numpy(control_np).float().to(self._device)

        # Run through PyTorch model (no gradients needed for standard MPC)
        with torch.no_grad():
            # Add batch dim, concatenate, forward, remove batch dim
            x = torch.cat(
                [state_torch.unsqueeze(0), control_torch.unsqueeze(0)], dim=-1
            )

            forward_impl = getattr(self._pytorch_model, "_forward_impl", None)
            if forward_impl is not None and callable(forward_impl):
                output = cast(torch.Tensor, forward_impl(x))
            else:
                output = self._pytorch_model(x)

            output = output.squeeze(0)

        # Convert back to JAX array
        output_jax = jnp.array(output.cpu().numpy())
        state_jax = jnp.array(state_np)

        # Convert network output to state derivative
        return self._network_output_to_state_dot(output_jax, state_jax)

    def state_dot_differentiable(
        self,
        state: jnp.ndarray,
        control: jnp.ndarray,
        params: Optional[Dict[str, Any]] = None,
    ) -> jnp.ndarray:
        """
        Differentiable version of state_dot for gradient-based optimization.

        Uses torch2jax's bridging mechanism for full autodiff support.
        Use this method when gradients through the dynamics are needed
        (e.g., for RL-based MPC parameter optimization).

        How it works:
        1. JAX calls this function during forward/backward pass
        2. torch2jax converts JAX arrays to PyTorch tensors
        3. PyTorch model executes with autograd tracking
        4. torch2jax converts outputs and gradients back to JAX

        Note: This may be slower than state_dot() due to the bridging overhead.
        Use state_dot() for standard MPC where only forward passes are needed.

        Args:
            state: Current state vector (num_states,).
            control: Control input vector (num_controls,).
            params: Optional parameters (unused, for API compatibility).

        Returns:
            State derivative dx/dt (num_states,).
        """
        if self._jax_forward_fn is None:
            raise RuntimeError("JAX bridge not initialized")

        # Use the torch2jax-wrapped function
        # This goes through the full JAX↔PyTorch bridge with autodiff support
        output = self._jax_forward_fn(state, control)

        return self._network_output_to_state_dot(output, state)

    @property
    def dt(self) -> float:
        """Returns the integration timestep."""
        return self._dt

    @property
    def pytorch_model(self) -> nn.Module:
        """Returns the underlying PyTorch model."""
        return self._pytorch_model

    @property
    def is_delta_normalized(self) -> bool:
        """Returns whether model outputs dx/dt directly."""
        return self._is_delta_normalized

    def to_device(self, device: str) -> "NeuralDynamicsTorch2Jax":
        """
        Move the underlying PyTorch model to a different device.

        Args:
            device: Target device ("cpu" or "cuda").

        Returns:
            Self for method chaining.
        """
        self._pytorch_model = self._pytorch_model.to(device)
        self._device = device
        # Re-setup the JAX bridge with new device
        self._setup_jax_bridge()
        return self

    def __repr__(self) -> str:
        mode_str = ""
        if self._prediction_mode is not None:
            mode_val = getattr(
                self._prediction_mode, "value", str(self._prediction_mode)
            )
            mode_str = f", mode={mode_val}"
        return (
            f"NeuralDynamicsTorch2Jax("
            f"states={self._num_states}, "
            f"controls={self._num_controls}, "
            f"dt={self._dt}"
            f"{mode_str})"
        )
