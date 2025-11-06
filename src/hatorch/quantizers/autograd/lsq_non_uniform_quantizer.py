import math
from typing import Any, Tuple

import torch
from torch import Tensor


class LsqNonUniformQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: any, x: Tensor, scale: Tensor, targets: Tensor, qn: int, qp: int, g: float, is_init: Tensor
    ) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip(x/s, min, max))

        """
        # Initialize the scale
        if not is_init:
            scale.data.copy_(max(abs(x.mean() - 3 * x.std()), abs(x.mean() + 3 * x.std())) /
                             (2 ** (math.floor(math.log2(qp - qn - 1)))))
            is_init.fill_(True)

        scaled = x / scale  # scale
        # Expand the coefficients and weights to match the shape of the weights for broadcasting
        extended_targets = targets.unsqueeze(0).unsqueeze(0)
        extended_weights = torch.clamp(scaled, qn, qp).unsqueeze(-1)

        # Find the closest values in targets for each weight
        differences = torch.abs(extended_weights - extended_targets)
        rounded = targets[torch.argmin(differences, dim=-1)]

        ctx.save_for_backward(scaled, scale, rounded)
        ctx.other = (targets, qn, qp, g)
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
        grad_input = grad_scale = None
        scaled, scale, rounded = ctx.saved_tensors
        targets, qn, qp, g = ctx.other
        if ctx.needs_input_grad[0]:  # input
            mask = (scaled > qn) & (scaled < qp)
            grad_input = grad_output * mask  # STE
        if ctx.needs_input_grad[1]:  # scale
            delta = - scaled + rounded  # interior contribution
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

        return grad_input, grad_scale, None, None, None, None, None

