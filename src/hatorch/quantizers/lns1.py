from typing import Any, Tuple

import torch
from torch import Tensor
import math

from .basequantizer import BaseQuantizer


__all__ = ["LNS1"]


class LNS1Quantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        input: Tensor,
        base: float,
        ulp_ufix: float,
        max_ufix: float,
        min_ufix: float,
    ) -> Tensor:
        r"""
        The formula used is:

            TODO

        """
        abs_input = torch.abs(input)
        clamp_input = torch.clamp(abs_input, max=1.0)
        log_input = -torch.log(clamp_input) / math.log(base)
        log_input = torch.clamp(log_input, min=min_ufix, max=max_ufix)
        # round log_input to ufix
        lx = ulp_ufix * torch.round(log_input / ulp_ufix)

        # b^(-log_input)
        return torch.pow(base, -lx) * torch.where(input < 0, -1, 1)

    @staticmethod
    def setup_context(
        ctx: Any,
        inputs: Tuple[Tensor, float, float, float, float],
        output: Any,
    ) -> None:
        input, base, ulp_ufix, max_ufix, min_ufix = inputs
        ctx.save_for_backward(input)

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `LNS1Quantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix))/(partial x) = 1 if ... (PWL)
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix))/(partial base) = None
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix))/(partial ulp_ufix) = None
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix))/(partial max_ufix) = None
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix))/(partial min_ufix) = None
        """
        input = ctx.saved_tensors[0]
        grad_input = None
        if ctx.needs_input_grad[0]:  # input
            mask = (-1 <= input) & (input <= 1)
            grad_input = grad_output * mask  # PWL

        return grad_input, None, None, None, None


class LNS1(BaseQuantizer):
    quantizer = LNS1Quantizer

    def __init__(self, base: float, msb: int, lsb: int):
        assert base > 0
        assert msb > lsb
        self.base = base
        self.msb = msb
        self.lsb = lsb

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor):
        ulp_ufix = math.pow(2.0, self.lsb)
        max_ufix = math.pow(2.0, self.msb + 1) - ulp_ufix
        min_ufix = 0
        _lns_zero = math.pow(self.base, -max_ufix)

        return {
            "base": self.base,
            "ulp_ufix": ulp_ufix,
            "max_ufix": max_ufix,
            "min_ufix": min_ufix,
        }

    def learnable_params(self) -> dict:
        return {
            "base": False,
            "ulp_ufix": False,
            "max_ufix": False,
            "min_ufix": False,
        }
