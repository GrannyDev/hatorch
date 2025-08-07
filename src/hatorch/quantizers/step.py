"""
Step function quantizer module
"""

from typing import Any, Tuple
import torch
from torch import Tensor

from .basequantizer import BaseQuantizer


__all__ = ["Step", "StepQuantizer"]


class StepQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(x: Tensor, levels: Tensor, midpoints: Tensor) -> Tensor:
        """
        Quantize each element of `x` by assigning it to one of the provided `levels`,
        using `midpoints` to define bin boundaries.

        Bucketization behavior (`right=False`) implies:
          - If x < midpoints[i], it maps to levels[i].
          - If x >= midpoints[i], it maps to levels[i+1].
        Consequently, values exactly equal to a midpoint m_i are assigned to levels[i+1].

        Parameters
        ----------
        x : Tensor
            Arbitrary-shape input tensor of real values.
        levels : Tensor
            1-D tensor of shape (L,) containing sorted quantization levels [l_1,...,l_L].
        midpoints : Tensor
            1-D tensor of shape (L-1,) with each m_i between levels[i] and levels[i+1].

        Returns
        -------
        Tensor
            Quantized tensor of same shape as `x`, where each element has been replaced by
            the nearest level according to the step-function rule.
        """
        idx = torch.bucketize(x, midpoints, right=False)
        return levels[idx]

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, Tensor, Tensor], output: Any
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

        return grad_input, None, None


class Step(BaseQuantizer):
    quantizer = StepQuantizer

    def __init__(self, levels: Tensor):
        assert levels.dim() == 1, "Levels tensor must be one-dimensional"
        assert torch.all(
            torch.diff(levels) > 0
        ), "Levels tensor must be sorted in increasing order"

        self.levels = levels

    def initialize_params(self, _weights: Tensor, _biases: Tensor, _channels: int = None, _is_first_layer: bool = None) -> dict:
        midpoints = (self.levels[:-1] + self.levels[1:]) / 2
        return {
            "levels": self.levels,
            "midpoints": midpoints,
        }

    def learnable_params(self) -> dict:
        return {"levels": False, "midpoints": False}
