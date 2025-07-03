from typing import Any, Tuple

import torch
from torch import Tensor
import numpy as np
import math


from .basequantizer import BaseQuantizer


__all__ = ["LNS1Scale"]


class LNS1ScaleQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        input: Tensor,
        base: float,
        ulp_ufix: float,
        max_ufix: float,
        min_ufix: float,
        lns_zero: float,
        s: float,
        b: float,
    ) -> Tensor:
        r"""
        Quantize a tensor in Logarithmic Number System (LNS).

        The quantization is performed by converting the absolute input values to
        the log-domain, clamping to the specified unsigned fixed-point range,
        rounding to the nearest representable ULP, and converting back. Inputs
        below half the zero threshold are set to zero.

        The formula is:

            y              = -log_b(|x|)
            y_clamped      = clamp(y, min_ufix, max_ufix)
            y_quantized    = round(y_clamped / ulp_ufix) * ulp_ufix
            x_quantized    = sign(x) * b^(-y_quantized)   if |x| > lns_zero / 2
                           = 0                            otherwise
        """
        input = s * input + b
        abs_input = torch.abs(input)
        log_input = -torch.log(abs_input) / math.log(base)
        log_input = torch.clamp(log_input, min=min_ufix, max=max_ufix)
        # round log_input to ufix
        lx = ulp_ufix * torch.round(log_input / ulp_ufix)

        # Zero emulation
        mask = lns_zero / 2 < abs_input

        # b^(-lx)
        output = torch.pow(base, -lx) * torch.sgn(input) * mask
        return output / s - b / s

    @staticmethod
    def setup_context(
        ctx: Any,
        inputs: Tuple[Tensor, float, float, float, float, float],
        output: Any,
    ) -> None:
        pass

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `LNS1Quantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix, lns_zero))/(partial x) = 1 (STE)
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix, lns_zero))/(partial base) = None
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix, lns_zero))/(partial ulp_ufix) = None
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix, lns_zero))/(partial max_ufix) = None
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix, lns_zero))/(partial min_ufix) = None
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix, lns_zero))/(partial lns_zero) = None
        """
        grad_input = None
        if ctx.needs_input_grad[0]:  # input
            grad_input = grad_output * 1  # STE

        return grad_input, None, None, None, None, None, None, None


class LNS1Scale(BaseQuantizer):
    quantizer = LNS1ScaleQuantizer

    def __init__(self, base: float, msb: int, lsb: int, device: torch.device):
        super(LNS1Scale, self).__init__(device)
        assert base > 0
        assert msb > lsb
        self.base = base
        self.msb = msb
        self.lsb = lsb

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor):
        ulp_ufix = math.pow(2.0, self.lsb)
        max_ufix = math.pow(2.0, self.msb + 1) - ulp_ufix
        min_ufix = 0
        lns_zero = math.pow(self.base, -max_ufix)
        max_weigths = torch.max(weights).clone().detach()
        min_weigths = torch.min(weights).clone().detach()
        s = 2 / (max_weigths - min_weigths)
        b = -2 * min_weigths / (max_weigths - min_weigths) - 1

        return {
            "base": self.base,
            "ulp_ufix": ulp_ufix,
            "max_ufix": max_ufix,
            "min_ufix": min_ufix,
            "lns_zero": lns_zero,
            "s": s,
            "b": b,
        }

    def learnable_params(self) -> dict:
        return {
            "base": False,
            "ulp_ufix": False,
            "max_ufix": False,
            "min_ufix": False,
            "lns_zero": False,
            "s": False,
            "b": False,
        }

    def __str__(self) -> str:
        return f"LNS1S({self.base:.4f}, {self.msb}, {self.lsb})"
