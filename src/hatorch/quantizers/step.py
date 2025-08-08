"""
Step function quantizer module
"""

from typing import Any, Tuple
import torch
from torch import Tensor

from .basequantizer import BaseQuantizer


__all__ = ["Step", "StepQuantizer", "TIE_BREAK_LEFT", "TIE_BREAK_RIGHT"]

TIE_BREAK_LEFT = False
TIE_BREAK_RIGHT = True


class StepQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        x: Tensor, levels: Tensor, boundaries: Tensor, directions: Tensor
    ) -> Tensor:
        idx = torch.bucketize(x, boundaries, right=False)

        ties = x.unsqueeze(-1) == boundaries

        idx_shift = (ties * directions).sum(dim=-1)
        return levels[idx + idx_shift]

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


class Step(BaseQuantizer):
    quantizer = StepQuantizer

    def __init__(self, levels: Tensor, boundaries: Tensor, directions: Tensor):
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

        self.levels = levels
        self.boundaries = boundaries
        self.directions = directions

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
