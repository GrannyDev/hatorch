from typing import Any, Tuple
import torch
from torch import Tensor

from .base import NumberFormat, Quantizer


__all__ = ["SFix", "SFixQuantizer"]


class SFix(NumberFormat):
    def __init__(self, msb: int, lsb: int):
        assert msb > lsb
        self.msb = msb
        self.lsb = lsb

    def bits(self) -> int:
        return self.msb - self.lsb + 1

    def __str__(self):
        return f"SFix({self.msb}, {self.lsb})"

    def quantizer_class(self) -> "SFixQuantizer":
        return SFixQuantizer


class SFixQuantizer(Quantizer):
    @staticmethod
    def forward(input: Tensor, sfix: SFix) -> Tensor:
        r"""
        Rounds half up elements of :attr:`input` to the nearest signed fixed-point in :attr:`sfix`.
        The formula used is:

            q(x) = clamp(2^l * floor(x * 2^(-l) + 0.5), -2^m, 2^m - ulp)

        """
        two = torch.Tensor([2.0]).to(input.device)
        lsb = torch.Tensor([sfix.lsb]).to(input.device)
        msb = torch.Tensor([sfix.msb]).to(input.device)
        ulp = torch.pow(two, lsb)

        min_sfix = -torch.pow(two, msb)
        max_sfix = -min_sfix - ulp
        # +0.5 for round half up
        return torch.clamp(
            ulp * torch.floor(input / ulp + 0.5), min=min_sfix, max=max_sfix
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Tensor, SFix], output: Any) -> None:
        pass

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `SFixQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,sfix))/(partial x) = 1
        - (partial Q(x,sfix))/(partial sfix) = None
        """
        return 1 * grad_output, None
