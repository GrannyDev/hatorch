from typing import Any, Tuple

import torch
from torch import Tensor
import numpy as np
import math


from .basequantizer import BaseQuantizer


__all__ = ["LNS1", "lns1_zero_emulation"]


class LNS1Quantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        input: Tensor,
        base: float,
        ulp_ufix: float,
        max_ufix: float,
        min_ufix: float,
        lns_zero: float,
    ) -> Tensor:
        r"""
        The formula used is:

            TODO

        """
        abs_input = torch.abs(input)
        # clamp_input = torch.clamp(abs_input, max=1.0)
        log_input = -torch.log(abs_input) / math.log(base)
        log_input = torch.clamp(log_input, min=min_ufix, max=max_ufix)
        # round log_input to ufix
        lx = ulp_ufix * torch.round(log_input / ulp_ufix)

        # mask = lns_zero / 2 < clamp_input

        # b^(-log_input)
        return torch.pow(base, -lx) * torch.sgn(input)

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

        return grad_input, None, None, None, None, None


class LNS1(BaseQuantizer):
    quantizer = LNS1Quantizer

    def __init__(self, base: float, msb: int, lsb: int, device: torch.device):
        super(LNS1, self).__init__(device)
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

        return {
            "base": self.base,
            "ulp_ufix": ulp_ufix,
            "max_ufix": max_ufix,
            "min_ufix": min_ufix,
            "lns_zero": lns_zero,
        }

    def learnable_params(self) -> dict:
        return {
            "base": False,
            "ulp_ufix": False,
            "max_ufix": False,
            "min_ufix": False,
            "lns_zero": False,
        }

    def __str__(self) -> str:
        return f"LNS1({self.base:.4f}, {self.msb}, {self.lsb})"

    # def get_bucket_limits(self, min_edge: float, max_edge: float):
    #     ufix_bits = self.msb - self.lsb + 1
    #     ulp_ufix = np.power(2.0, self.lsb)
    #     ufix_range = np.arange(0, ufix_bits + 1) * ulp_ufix
    #     positive_lns = np.pow(self.base, -ufix_range)
    #     negative_lns = -positive_lns
    #     lns1 = np.concat([negative_lns, [0], np.flip(positive_lns)])
    #     mid_edges = (lns1[1:] + lns1[:-1]) / 2
    #     edges = np.concat([[min_edge], mid_edges, [max_edge]])
    #     return edges


def lns1_zero_emulation(lsb_lns: int, lsb_sfix: int, device: torch.device) -> float:
    # k = 2**(msb - lsb + 1) + 1
    left_b = math.pow(2, -(lsb_sfix - 1) / (4 - 2**lsb_lns))
    right_b = math.pow(2, -(lsb_sfix - 1) / (4 - 2 ** (lsb_lns + 1)))
    mid_b = (left_b + right_b) / 2
    return LNS1(mid_b, 1, lsb_lns, device)
