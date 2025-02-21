from typing import Any, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .base import NumberFormat, Quantizer


__all__ = ["SFix", "SFixQuantizer"]


class SFix(NumberFormat):
    def __init__(self, msb, lsb):
        assert msb > lsb
        super().__init__()
        # TODO: msb and lsb are int thus requires_grad=False. How to learn ? make them float
        self.msb = nn.Parameter(torch.tensor(msb), requires_grad=False)
        self.lsb = nn.Parameter(torch.tensor(lsb), requires_grad=False)

    def bits(self) -> int:
        return self.msb - self.lsb + 1

    def quantizer_class(self) -> "SFixQuantizer":
        return SFixQuantizer

    def __repr__(self):
        return f"SFix({self.msb.data}, {self.lsb.data})"


class SFixQuantizer(Quantizer):
    @staticmethod
    def forward(input: Tensor, msb: Tensor, lsb: Tensor) -> Tensor:
        r"""
        Rounds half up elements of :attr:`input` to the nearest signed fixed-point in :attr:`sfix`.
        The formula used is:

            q(x) = clamp(2^l * floor(x * 2^(-l) + 0.5), -2^m, 2^m - ulp)

        """
        two = torch.tensor(2.0, device=input.device)
        ulp = torch.pow(two, lsb)
        min_sfix = -torch.pow(two, msb)
        max_sfix = -min_sfix - ulp

        # +0.5 for round half up
        return torch.clamp(
            ulp * torch.floor(input / ulp + 0.5), min=min_sfix, max=max_sfix
        )

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, Tensor, Tensor], output: Any
    ) -> None:
        pass

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `SFixQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,msb,lsb))/(partial x) = 1
        - (partial Q(x,msb,lsb))/(partial msb) = None
        - (partial Q(x,msb,lsb))/(partial lsb) = None
        """
        return 1 * grad_output, None, None
