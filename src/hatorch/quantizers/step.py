"""
Step function quantizer module
"""

from typing import Any, Tuple
import torch
from torch import Tensor

from .basequantizer import BaseQuantizer


__all__ = [
    "Step",
    "StepQuantizerSTE",
    "StepQuantizerPW",
    "TIE_BREAK_LEFT",
    "TIE_BREAK_RIGHT",
]

TIE_BREAK_LEFT = False
TIE_BREAK_RIGHT = True


def _step_quantizer_forward(
    x: Tensor, levels: Tensor, boundaries: Tensor, directions: Tensor
) -> Tensor:
    idx = torch.bucketize(x, boundaries, right=False)

    ties = x.unsqueeze(-1) == boundaries

    idx_shift = (ties * directions).sum(dim=-1)
    return levels[idx + idx_shift]


class StepQuantizerSTE(torch.autograd.Function):
    @staticmethod
    def forward(
        x: Tensor, levels: Tensor, boundaries: Tensor, directions: Tensor
    ) -> Tensor:
        return _step_quantizer_forward(x, levels, boundaries, directions)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, Tensor, Tensor, Tensor], output: Any
    ) -> None:
        """
        (Optional) Save context for backward pass.

        This method is provided for interface compatibility but does not
        store any tensors as all gradients use the straight-through estimator.
        """

    @staticmethod
    def backward(ctx, grad_output):
        """
        Define the formula for differentiating the `StepQuantizer`
        with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x, levels, midpoints))/(partial x) = 1 (STE)
        - (partial Q(x, levels, midpoints))/(partial *) = None otherwise
        """
        grad_input = None
        if ctx.needs_input_grad[0]:  # input
            grad_input = grad_output * 1  # STE

        return grad_input, None, None, None


class StepQuantizerPW(torch.autograd.Function):
    @staticmethod
    def forward(
        x: Tensor, levels: Tensor, boundaries: Tensor, directions: Tensor
    ) -> Tensor:
        return _step_quantizer_forward(x, levels, boundaries, directions)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, Tensor, Tensor, Tensor], output: Any
    ) -> None:
        x, _, boundaries, _ = inputs
        ctx.save_for_backward(x, boundaries)

    @staticmethod
    def backward(ctx, grad_output):
        """
        Define the formula for differentiating the `StepQuantizer`
        with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x, levels, midpoints))/(partial x) = 1 (PW)
        - (partial Q(x, levels, midpoints))/(partial *) = None otherwise
        """
        x, boundaries = ctx.saved_tensors
        grad_input = None
        if ctx.needs_input_grad[0]:  # input
            in_bound_mask = (boundaries[0] <= x) & (x <= boundaries[-1])
            grad_input = grad_output * in_bound_mask

        return grad_input, None, None, None


class Step(BaseQuantizer):
    def __init__(
        self,
        levels: Tensor,
        boundaries: Tensor,
        directions: Tensor,
        backward: str = "STE",
    ):
        # Validate shapes and ordering
        if levels.dim() != 1:
            raise ValueError(f"Expected levels to be 1-D, got {levels.dim()}-D tensor")
        if boundaries.dim() != 1:
            raise ValueError(
                f"Expected boundaries to be 1-D, got {boundaries.dim()}-D tensor"
            )
        if boundaries.shape[0] != levels.shape[0] - 1:
            raise ValueError(
                f"boundaries length must be levels length minus one: "
                f"got {boundaries.shape[0]} vs {levels.shape[0]-1}"
            )
        if directions.dim() != 1:
            raise ValueError(
                f"Expected directions to be 1-D, got {directions.dim()}-D tensor"
            )
        if directions.shape != boundaries.shape:
            raise ValueError(
                f"directions shape must match boundaries shape: "
                f"got {directions.shape} vs {boundaries.shape}"
            )
        if not torch.all(torch.diff(boundaries) > 0):
            raise ValueError("Boundaries tensor must be strictly increasing")

        if backward == "STE":
            self._quantizer = StepQuantizerSTE
        elif backward == "PW":
            self._quantizer = StepQuantizerPW
        else:
            raise ValueError("backward muste be one of: 'STE', 'PW'")

        self.levels = levels
        self.boundaries = boundaries
        self.directions = directions

    @property
    def quantizer(self):
        return self._quantizer

    def initialize_params(
        self,
        _weights: Tensor,
        _biases: Tensor,
        _channels: int = None,
        _is_first_layer: bool = None,
    ) -> dict:
        return {
            "levels": self.levels,
            "boundaries": self.boundaries,
            "directions": self.directions,
        }

    def learnable_params(self) -> dict:
        return {"levels": False, "boundaries": False, "directions": False}
