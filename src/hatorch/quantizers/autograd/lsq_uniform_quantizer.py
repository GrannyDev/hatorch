import math
from bdb import effective
from typing import Any, Tuple

import torch
from torch import Tensor


class LsqUniformQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, scale: Tensor, qn: int, qp: int, g: int, is_init: Tensor) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip(x/s, min, max))

        """
        # Initialize the scale
        if not is_init:
            scale.data.copy_(2 * x.abs().mean() / math.sqrt(qp))
            is_init.fill_(True)

        #F = 31  # fractional bits
        #scale_fp = quantize_scale_qformat(scale, F=F)
        #effective_scale = scale_fp.detach() + (scale - scale.detach())
        effective_scale = scale

        ctx.save_for_backward(x, scale)
        ctx.other = qn, qp, g
        return (x / effective_scale).clip(qn, qp).round() * effective_scale

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `ScaledSFixQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,scale,bits))/(partial x) = 1
        - (partial Q(x,scale,bits))/(partial scale) = LSQ
        - (partial Q(x,scale,bits))/(partial bits) = None
        """
        grad_x = grad_scale = None
        x, scale = ctx.saved_tensors
        qn, qp, g = ctx.other
        if ctx.needs_input_grad[0]:  # input
            scaled_weights = x / scale
            mask = (scaled_weights > qn) & (scaled_weights < qp)
            grad_x = grad_output * mask  # STE
        if ctx.needs_input_grad[1]:  # scale
            scaled_input = x / scale
            grad_scale = torch.sum(
                grad_output
                * g
                * torch.where(
                    scaled_input < qn,
                    qn,
                    torch.where(
                        scaled_input > qp, qp, -scaled_input + scaled_input.round()
                    ),
                )
            ).unsqueeze(dim=0)
        return grad_x, grad_scale, None, None, None, None
    

def quantize_scale_qformat(scale: torch.Tensor, F: int = 31) -> torch.Tensor:
    POW = 2 ** F
    quant_int = torch.round(scale * float(POW))
    scale_fp = quant_int / float(POW)
    return scale_fp
