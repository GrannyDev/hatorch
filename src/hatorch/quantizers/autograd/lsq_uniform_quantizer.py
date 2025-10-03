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
            with torch.no_grad():
                scale.data.copy_(max(abs(x.mean() - 3 * x.std()), abs(x.mean() + 3 * x.std())) /
                                 (2 ** ((math.floor(math.log2(qp - qn + 1))) - 1)))
                is_init.fill_(True)

        # compute scaled representation, clamp & round
        scaled = x / scale  # scale
        rounded = scaled.clamp(qn, qp).round()  # clamp

        # save what backward needs
        ctx.save_for_backward(scaled, rounded, scale)
        ctx.other = (qn, qp, g)
        return rounded * scale

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `ScaledSFixQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,scale,bits))/(partial x) = 1
        - (partial Q(x,scale,bits))/(partial scale) = LSQ
        - (partial Q(x,scale,bits))/(partial bits) = None
        """
        scaled, rounded, scale = ctx.saved_tensors
        qn, qp, g = ctx.other

        grad_x = grad_scale = None

        if ctx.needs_input_grad[0]:
            mask_x = (scaled > qn) & (scaled < qp)  # strict as original
            grad_x = grad_output * mask_x

        if ctx.needs_input_grad[1]:
            # compute interior delta
            delta = rounded - scaled  # interior contribution
            # create contribution tensor and fill per region
            contrib = delta.clone()  # start with interior values
            mask = (scaled <= qn)
            if mask.any():
                contrib[mask] = qn
            mask = (scaled >= qp)
            if mask.any():
                contrib[mask] = qp

            # grad_scale is sum( grad_output * g * contrib )
            grad_scale = (grad_output * g * contrib).sum()
            grad_scale = grad_scale.view_as(scale)

        # other grads (qn, qp, g, is_init) are None (not learned)
        return grad_x, grad_scale, None, None, None, None
