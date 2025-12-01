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
        if scale.numel() > 1:
            # for broadcasting, assume channel first
            new_shape = [scale.numel()] + [1] * (x.ndim - 1) 
            scale = scale.view(new_shape)
            bias = bias.view(new_shape)
        scaled = (x - bias) / scale  # scale
        rounded = scaled.clamp(qn, qp).round()  # clamp

        # save what backward needs
        ctx.save_for_backward(scaled, scale)
        ctx.other = (qn, qp, g)
        return rounded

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
        sum_dims = list(range(1, scale.ndim))

        if ctx.needs_input_grad[0]:
            mask_x = (scaled > qn) & (scaled < qp)  # strict as original
            grad_x = grad_output * mask_x / scale
        if ctx.needs_input_grad[1]:
            delta = -scaled / scale
            contrib = delta.clone()
            mask_saturated = (scaled < qn) | (scaled > qp)
            if mask_saturated.any():
                contrib[mask_saturated] = 0
            grad_scale = (grad_output * contrib).sum(dim=sum_dims)
        if ctx.needs_input_grad[2]:
            grad_bias_contrib = -1.0 / scale
            # Zero out gradients if saturated (Bias shouldn't move if we are clamped)
            mask_active = (scaled > qn) & (scaled < qp)
            grad_bias_contrib = grad_bias_contrib * mask_active.float()
            # Sum unscaled gradients
            grad_bias = (grad_output * grad_bias_contrib).sum(dim=sum_dims)

        # other grads (qn, qp, g, is_init) are None (not learned)
        return grad_x, grad_scale, grad_bias, None, None, None

