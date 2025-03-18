from typing import Any, Tuple

import math
import torch
import torch.nn as nn
from torch import Tensor

from .base import NumberFormat, Quantizer


__all__ = ["ScaledInt", "ScaledIntQuantizer"]


class ScaledInt(NumberFormat):
    def __init__(self, scale, bits, g):
        assert scale > 0
        assert bits > 0
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, device="cuda"))
        self.bits_ = nn.Parameter(torch.tensor(bits, device="cuda"), requires_grad=False)
        self.Qn = nn.Parameter(torch.tensor(-2 ** (bits - 1), device="cuda"), requires_grad=False) # Minimum value
        self.Qp = nn.Parameter(torch.tensor(2 ** (bits - 1) - 1, device="cuda"), requires_grad=False) # Maximum value
        self.g = nn.Parameter(torch.tensor(g, device="cuda"), requires_grad=False)

    def bits(self) -> int:
        return self.bits_

    def quantizer_class(self) -> "ScaledIntQuantizer":
        return ScaledIntQuantizer

    def __repr__(self):
        return f"Int(scale={self.scale.data:.3f}, bits={self.bits_.data})"

    @staticmethod
    def from_weight(weight, bits) -> "ScaledInt":
        Qp = torch.tensor(2 ** (bits - 1), device=weight.device)
        g = torch.tensor( 1.0 / math.sqrt(weight.numel() * Qp), device=weight.device)
        scale = torch.tensor(
            2 * weight.abs().mean() / math.sqrt(Qp), device=weight.device
        )
        return ScaledInt(scale, bits, g)


class ScaledIntQuantizer(Quantizer):
    @staticmethod
    def forward(input: Tensor, scale: Tensor, bits: Tensor, Qn: Tensor, Qp: Tensor, g: Tensor) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip(x/s, min, max))

        """
        return (input / scale).clip(Qn, Qp).round() * scale

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], output: Any
    ) -> None:
        input, scale, bits, Qn, Qp, g = inputs
        ctx.save_for_backward(input, scale)
        ctx.other = Qn, Qp, g

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `ScaledSFixQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,scale,bits))/(partial x) = 1
        - (partial Q(x,scale,bits))/(partial scale) = LSQ
        - (partial Q(x,scale,bits))/(partial bits) = None
        """
        grad_input = grad_scale = None
        input, scale = ctx.saved_tensors
        Qn, Qp, g = ctx.other
        if ctx.needs_input_grad[0]: # input
            grad_input = grad_output # STE
        if ctx.needs_input_grad[1]: # scale
            scaled_input = input / scale
            mask = (scaled_input > Qn) & (scaled_input < Qp)
            grad_scale = torch.sum(grad_input * g * torch.where(mask, -scaled_input + scaled_input.round(),
                                                         torch.where(scaled_input <= Qn, Qn, Qp)))
        return grad_input, grad_scale, None, None, None, None
