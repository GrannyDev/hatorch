import math
from bdb import effective
from typing import Any, Tuple

import torch
from torch import Tensor


class LsqUniformQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, scale: Tensor, bias: Tensor, qn: int, qp: int, g: int) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip((x+b)/s, min, max))

        """
        # compute scaled representation, clamp & round
        scaled = (x - bias) / scale  # scale
        rounded = scaled.clamp(qn, qp).round()  # clamp

        # save what backward needs
        ctx.save_for_backward(scaled, scale)
        ctx.other = (qn, qp, g)
        return rounded * scale + bias

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `ScaledSFixQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,scale,bits))/(partial x) = 1
        - (partial Q(x,scale,bits))/(partial scale) = LSQ
        - (partial Q(x,scale,bits))/(partial bits) = None
        """
        scaled, scale = ctx.saved_tensors
        qn, qp, g = ctx.other

        grad_x = grad_scale = grad_bias = None

        if ctx.needs_input_grad[0]:
            mask_x = (scaled > qn) & (scaled < qp)  # strict as original
            grad_x = grad_output * mask_x
        if ctx.needs_input_grad[1]:
            # compute interior delta
            delta = - scaled + scaled.round()  # interior contribution
            # create contribution tensor and fill per region
            contrib = delta.clone()  # start with interior values
            mask = scaled < qn
            if mask.any():
                contrib[mask] = qn
            mask = scaled > qp
            if mask.any():
                contrib[mask] = qp
            # grad_scale is sum( grad_output * g * contrib )
            grad_scale = (grad_output * g * contrib).sum()
            grad_scale = grad_scale.view_as(scale)
        if ctx.needs_input_grad[2]:
            # zero point gradient: -1 inside range, 0 when clipped
            # When inside: dq/dzp = -scale/scale + 1 = 0 + 1 = ... actually need to think about this
            # Forward: q = scale * round((x - zp) / scale) + zp
            # dq/dzp = scale * 0 + 1 = 1 when not saturated
            # But we need the gradient w.r.t the input to round, which is -1/scale
            # Then times scale = -1, plus the direct +zp term = +1, net = 0... 
            # Actually for LSQ zero point: gradient is 1 when clipped, 0 when not clipped
            inside = (scaled > qn) & (scaled < qp)
            outside = ~inside
            grad_bias = (grad_output * g * outside).sum()

            # other grads (qn, qp, g, is_init) are None (not learned)
        return grad_x, grad_scale, grad_bias, None, None, None

