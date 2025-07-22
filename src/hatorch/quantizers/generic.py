"""
Generic quantizer module: maps inputs to the nearest discrete levels using a STE for gradients.
"""

from typing import Any, Tuple
import warnings
import torch
from torch import Tensor

from .basequantizer import BaseQuantizer


__all__ = ["Generic"]


class GenericQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        x: Tensor, min_level: Tensor, max_level: Tensor, levels: Tensor
    ) -> Tensor:
        """
        Quantize each element of `x` to the nearest value in `levels`.

        Clamps `x` to the range [`min_level`, `max_level`], computes the
        absolute differences to each entry in `levels`, and selects the nearest
        level for each element.

        Parameters
        ----------
        x : Tensor
            The input tensor to be quantized.
        min_level : Tensor
            Scalar tensor representing the minimum quantization level.
        max_level : Tensor
            Scalar tensor representing the maximum quantization level.
        levels : Tensor
            1D tensor of allowed quantization levels.

        Returns
        -------
        Tensor
            A tensor of the same shape as `input`, where each element has been
            replaced by its nearest quantization level from `levels`.
        """
        input_clamped = x.clamp(min=min_level, max=max_level)
        # broadcast with levels (shape [..., 1] - [L] -> [..., L])
        diff = input_clamped.unsqueeze(-1) - levels
        # Smallest rounding error
        indices = diff.abs().argmin(dim=-1)
        return levels[indices]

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
        Define the formula for differentiating the `GenericQuantizer`
        with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x, min_levels, max_levels, levels))/(partial x) = 1 (STE)
        - (partial Q(x,  min_levels, max_levels, levels))/(partial *) = None otherwise
        """
        grad_input = None
        if ctx.needs_input_grad[0]:  # input
            grad_input = grad_output * 1  # STE

        return grad_input, None, None, None


class Generic(BaseQuantizer):
    quantizer = GenericQuantizer

    def __init__(self, levels: Tensor, device: torch.device):
        """
        Initialize the Generic quantizer.

        Parameters
        ----------
        levels : Tensor
            1D tensor of quantization levels. Must be one-dimensional.
        device : torch.device
            Device on which quantization will be performed.
        """
        assert levels.dim() == 1, "Levels tensor must be one-dimensional"

        super().__init__(device)
        self.levels = levels
        warnings.warn(
            "Use hatorch.quantizers.Step instead of hatorch.quantizers.Generic",
            DeprecationWarning,
        )

    def initialize_params(self, _weights: Tensor, _biases: Tensor):
        """
        Compute and return the initial quantization parameters.

        Finds the minimum and maximum levels from `self.levels` and returns
        them along with the full levels tensor.

        Returns
        -------
        dict
            Dictionary containing:
              - 'min_level': scalar tensor for minimum quantization level
              - 'max_level': scalar tensor for maximum quantization level
              - 'levels': the full 1D tensor of quantization levels
        """
        min_level = self.levels.min()
        max_level = self.levels.max()
        return {"min_level": min_level, "max_level": max_level, "levels": self.levels}

    def learnable_params(self) -> dict:
        return {"min_level": False, "max_level": False, "levels": False}
