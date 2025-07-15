import math
from typing import Any

import torch
from torch import Tensor


class HaLsqUniformQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, scale: Tensor, qn: int, qp: int, g: int, is_init: Tensor, is_scaled: Tensor) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip(x/s, min, max))

        """
        # Initialize the scale
        if not is_init:
            scale.data.copy_(2 * x.abs().mean() / math.sqrt(qp))
            is_init.fill_(True)

        ctx.save_for_backward(x, scale)
        ctx.other = qn, qp, g, is_scaled

        if not is_scaled:
            return x

        return (x / scale).clip(qn, qp).round()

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
        qn, qp, g, is_scaled = ctx.other

        if not is_scaled:
            return grad_output, None, None, None, None, None, None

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
        return grad_x, grad_scale, None, None, None, None, None
