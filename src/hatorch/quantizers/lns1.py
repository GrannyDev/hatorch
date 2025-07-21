"""LNS quantization with STE backward."""

from typing import Any, Tuple
import math
import torch
from torch import Tensor


from .basequantizer import BaseQuantizer


__all__ = ["LNS1", "lns1_zero_emulation"]


class LNS1Quantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        x: Tensor,
        base: float,
        ulp_ufix: float,
        max_ufix: float,
        min_ufix: float,
        lns_zero: float,
    ) -> Tensor:
        r"""
        Quantize a tensor in Logarithmic Number System (LNS).

        The quantization is performed by converting the absolute input values to
        the log-domain, clamping to the specified unsigned fixed-point range,
        rounding to the nearest representable ULP, and converting back.

        Inputs below half the zero threshold are set to zero.

        The formula is:

            y              = -log_b(|x|)
            y_clamped      = clamp(y, min_ufix, max_ufix)
            y_quantized    = round(y_clamped / ulp_ufix) * ulp_ufix
            x_quantized    = sign(x) * b^(-y_quantized)   if |x| > lns_zero / 2
                           = 0                            otherwise
        """
        abs_x = torch.abs(x)
        log_abs_x = -torch.log(abs_x) / math.log(base)
        log_abs_x = torch.clamp(log_abs_x, min=min_ufix, max=max_ufix)
        # round log_input to ufix
        ufix_log_abs_x = ulp_ufix * torch.round(log_abs_x / ulp_ufix)

        # Zero emulation
        mask = lns_zero / 2 < abs_x

        # b^(-lx)
        return torch.pow(base, -ufix_log_abs_x) * torch.sgn(x) * mask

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
        - (partial Q(x, base, ulp_ufix, max_ufix, min_ufix, lns_zero))/(partial *) = None otherwise
        """
        grad_input = None
        if ctx.needs_input_grad[0]:  # input
            grad_input = grad_output * 1  # STE

        return grad_input, None, None, None, None, None


class LNS1(BaseQuantizer):
    quantizer = LNS1Quantizer

    def __init__(self, base: float, msb: int, lsb: int, device: torch.device):
        super().__init__(device)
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


def lns1_zero_emulation(lsb_lns: int, lsb_sfix: int, device: torch.device) -> LNS1:
    """
    Create an LNS1 format instance whose base ensures exactly one zero entry
    in the b**(-x) lookup table when converting from logarithmic to signed-fixed.

    The returned LNS1 object uses:
      - MSB = 1
      - LSB = lsb_lns

    Parameters
    ----------
    lsb_lns : int
        Position of the least significant bit in the logarithmic number system (LNS)
        representation (i.e., the exponent’s LSB) used for LNS-domain multiplications.
    lsb_sfix : int
        Position of the least significant bit in the signed-fixed (sfix) format
        used for accumulation after converting from LNS. This determines the rounding
        behavior of the b**(-x) lookup table.
    device : torch.device
        Torch device on which to place the returned LNS1 object.

    Returns
    -------
    LNS1
        An LNS1 object with base set to the arithmetic midpoint between two bounds
        derived from `lsb_lns` and `lsb_sfix`. This guarantees exactly one entry in
        the b**(-x) lookup table will round to zero.

    Notes
    -----
    Bounds computation:

        left_b  = 2**(-(lsb_sfix - 1) / (4 - 2**lsb_lns))
        right_b = 2**(-(lsb_sfix - 1) / (4 - 2**(lsb_lns + 1)))
        base    = (left_b + right_b) / 2

    The usage of the LNS neuron (MSB=1, LSB=lsb_lns) follows:
        M. Christ, F. de Dinechin, and F. Pétrot,
        "Low-precision logarithmic arithmetic for neural network accelerators"
        ASAP 2022.
    """
    # k = 2**(msb - lsb + 1) + 1
    left_b = math.pow(2, -(lsb_sfix - 1) / (4 - 2**lsb_lns))
    right_b = math.pow(2, -(lsb_sfix - 1) / (4 - 2 ** (lsb_lns + 1)))
    mid_b = (left_b + right_b) / 2
    return LNS1(mid_b, 1, lsb_lns, device)
