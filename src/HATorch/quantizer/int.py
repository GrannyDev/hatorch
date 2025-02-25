from typing import Any, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .base import NumberFormat, Quantizer


__all__ = ["ScaledInt", "ScaledIntQuantizer"]


class ScaledInt(NumberFormat):
    def __init__(self, scale, bits):
        assert scale > 0
        assert bits > 0
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale))
        self.bits_ = nn.Parameter(torch.tensor(bits), requires_grad=False)

    def bits(self) -> int:
        return self.bits_

    def quantizer_class(self) -> "ScaledIntQuantizer":
        return ScaledIntQuantizer

    def __repr__(self):
        return f"Int(scale={self.scale.data:.3f}, bits={self.bits_.data})"

    @staticmethod
    def from_weight(weight, bits) -> "ScaledInt":
        two = torch.tensor(2.0, device=weight.device)
        max_int = torch.pow(two, bits - 1) - 1
        scale = torch.tensor(
            weight.abs().mean() * 2 / (max_int) ** 0.5, device=weight.device
        )
        return ScaledInt(scale, bits)


class ScaledIntQuantizer(Quantizer):
    @staticmethod
    def forward(input: Tensor, scale: Tensor, bits: Tensor) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip(x/s, min, max))

        """
        two = torch.tensor(2.0, device=input.device)
        min_int = -torch.pow(two, bits - 1)
        max_int = -min_int - 1

        return scale * torch.floor(
            torch.clip(input / scale + 0.5, min=min_int, max=max_int)
        )

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, Tensor, Tensor], output: Any
    ) -> None:
        input, scale, bits = inputs
        ctx.save_for_backward(input, scale, bits)

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `ScaledSFixQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,scale,bits))/(partial x) = 1
        - (partial Q(x,scale,bits))/(partial scale) = LSQ
        - (partial Q(x,scale,bits))/(partial bits) = None
        """
        input, scale, bits = ctx.saved_tensors
        two = torch.tensor(2.0, device=input.device)
        min_int = -torch.pow(two, bits - 1)
        max_int = -min_int - 1

        # X
        grad_input = 1 * grad_output

        # Scale
        scaled_input = input / scale
        mask = (min_int < scaled_input) & (scaled_input < max_int)
        grad_scale = grad_output * torch.where(
            mask,
            -scaled_input + torch.floor(scaled_input + 0.5),
            torch.where(scaled_input <= min_int, min_int, max_int),
        )

        # Bits
        grad_bits = None

        return grad_input, grad_scale, grad_bits
