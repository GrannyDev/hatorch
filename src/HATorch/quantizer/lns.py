from typing import Any, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .base import NumberFormat, Quantizer
from .sfix import SFix, SFixQuantizer

__all__ = ["LNS", "LNSQuantizer"]


# TODO: 0, infinity, Nan ?
class LNS(NumberFormat):
    def __init__(self, base: float, msb: int, lsb: int):
        assert base > 0
        assert msb > lsb
        super().__init__()
        self.base = nn.Parameter(torch.tensor(base))
        # TODO: msb and lsb are int thus requires_grad=False. How to learn ?
        self.msb = nn.Parameter(torch.tensor(msb), requires_grad=False)
        self.lsb = nn.Parameter(torch.tensor(lsb), requires_grad=False)

    def bits(self) -> int:
        sfix_bits = self.msb - self.lsb + 1
        return sfix_bits + 1  # sign bit

    def quantizer_class(self) -> "LNSQuantizer":
        return LNSQuantizer

    def __repr__(self):
        return f"LNS({self.base.data:.3f}, {self.msb.data}, {self.lsb.data})"


class LNSQuantizer(Quantizer):
    @staticmethod
    def forward(input: Tensor, base: Tensor, msb: Tensor, lsb: Tensor) -> Tensor:
        # log_b(abs(input))
        log_input = torch.log(torch.abs(input)) / torch.log(base)

        # round log_input to sfix
        log_input_sfix = SFixQuantizer.apply(log_input, msb, lsb)

        # b^log_input
        return torch.pow(base, log_input_sfix) * torch.where(input < 0, -1, 1)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, Tensor, Tensor, Tensor], output: Any
    ) -> None:
        pass

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `LNSQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,lns))/(partial x) = 1
        - (partial Q(x,lns))/(partial lns) = None
        """
        return 1 * grad_output, None, None, None
