from typing import Any, Tuple
import torch
from torch import Tensor

from .base import NumberFormat, Quantizer
from .sfix import SFix, SFixQuantizer

__all__ = ["LNS", "LNSQuantizer"]


# TODO: 0, infinity, Nan ?
class LNS(NumberFormat):
    def __init__(self, base: float, msb: int, lsb: int):
        assert base > 0
        assert msb > lsb
        self.msb = msb
        self.lsb = lsb
        self.base = base

    def bits(self) -> int:
        sfix_bits = self.msb - self.lsb + 1
        return sfix_bits + 1  # sign bit

    def __str__(self):
        return f"LNS({self.base}, {self.msb}, {self.lsb})"

    def quantizer_class(self) -> "LNSQuantizer":
        return LNSQuantizer


class LNSQuantizer(Quantizer):
    @staticmethod
    def forward(input: Tensor, lns: LNS) -> Tensor:
        base = torch.Tensor([lns.base]).to(input.device)

        # log_b(abs(input))
        log_input = torch.log(torch.abs(input)) / torch.log(base)

        # round log_input to sfix
        log_input_sfix = SFixQuantizer.apply(log_input, SFix(lns.msb, lns.lsb))

        # b^log_input
        return torch.pow(base, log_input_sfix) * torch.where(input < 0, -1, 1)

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Tensor, LNS], output: Any) -> None:
        pass

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `LNSQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,lns))/(partial x) = 1
        - (partial Q(x,lns))/(partial lns) = None
        """
        return 1 * grad_output, None
