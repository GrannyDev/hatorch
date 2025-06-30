"""
Generic quantizer module: maps inputs to the nearest discrete levels using a STE for gradients.
"""

from typing import Any, Tuple
import torch
from torch import Tensor

from .basequantizer import BaseQuantizer


__all__ = ["Generic"]


class GenericQuantizer(torch.autograd.Function):
    """
    Autograd Function that quantizes input tensors to the nearest levels
    using a straight-through estimator (STE) for the backward pass.
    """

    @staticmethod
    def forward(
        input: Tensor, min_level: Tensor, max_level: Tensor, levels: Tensor
    ) -> Tensor:
        """
        Quantize each element of `input` to the nearest value in `levels`.

        Clamps `input` to the range [`min_level`, `max_level`], computes the
        absolute differences to each entry in `levels`, and selects the nearest
        level for each element.

        Parameters
        ----------
        input : Tensor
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
        input_clamped = input.clamp(min=min_level, max=max_level)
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
        Straight-through estimator for gradients.

        Passes the incoming gradient through unchanged for the `input`
        tensor, and returns `None` for all other inputs.

        Parameters
        ----------
        ctx : Context
            Context object containing information about the forward pass.
        grad_output : Tensor
            Gradient of the loss with respect to the output.

        Returns
        -------
        Tuple[Optional[Tensor], None, None, None]
            Gradient(s) with respect to each forward input. Only the first
            element (`input`) receives a non-None gradient.
        """
        grad_input = None
        if ctx.needs_input_grad[0]:  # input
            grad_input = grad_output * 1  # STE

        return grad_input, None, None, None


class Generic(BaseQuantizer):
    """
    Generic quantizer module that wraps `GenericQuantizer` to provide
    initialization of quantization levels and parameter settings.
    """

    quantizer = GenericQuantizer

    def __init__(self, levels: torch.Tensor, device: torch.device):
        """
        Initialize the Generic quantizer.

        Parameters
        ----------
        levels : torch.Tensor
            1D tensor of quantization levels. Must be one-dimensional.
        device : torch.device
            Device on which quantization will be performed.
        """
        assert levels.dim() == 1, "Levels tensor must be one-dimensional"

        super().__init__(device)
        self.levels = levels

    def initialize_params(self, _weights: torch.Tensor, _biases: torch.Tensor):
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
        """
        Specify which quantization parameters are learnable.

        Returns
        -------
        dict
            Mapping of parameter names to booleans indicating
            whether they should be optimized (all False).
        """
        return {"min_level": False, "max_level": False, "levels": False}
