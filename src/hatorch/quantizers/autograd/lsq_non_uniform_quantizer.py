import math
from typing import Any, Tuple

import torch
from torch import Tensor


class LsqNonUniformQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: any, x: Tensor, scale: Tensor, targets: Tensor, qn: int, qp: int, g: int, is_init: Tensor
    ) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip(x/s, min, max))

        """
        # Initialize the scale
        if not is_init:
            scale.data.copy_(2 * x.abs().mean() / math.sqrt(qp))
            is_init.fill_(True)

        ctx.save_for_backward(x, scale)
        ctx.other = targets, qn, qp, g

        # Expand the coefficients and weights to match the shape of the weights for broadcasting
        extended_targets = targets.unsqueeze(0).unsqueeze(0)
        extended_weights = torch.clamp(x / scale, qn, qp).unsqueeze(-1)

        # Find the closest values in targets for each weight
        differences = torch.abs(extended_weights - extended_targets)
        closest_indices = torch.argmin(differences, dim=-1)

        return targets[closest_indices] * scale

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
        x, scale = ctx.saved_tensors
        targets, qn, qp, g = ctx.other
        if ctx.needs_input_grad[0]:  # input
            scaled_weights = x / scale
            mask = (scaled_weights > qn) & (scaled_weights < qp)
            grad_input = grad_output * mask  # STE
        if ctx.needs_input_grad[1]:  # scale
            scaled_weights = x / scale
            extended_targets = targets.unsqueeze(0).unsqueeze(0)
            extended_scaled_weights = scaled_weights.unsqueeze(-1)
            differences = torch.abs(extended_scaled_weights - extended_targets)
            closest_indices = torch.argmin(differences, dim=-1)
            grad_scale = torch.sum(
                grad_output
                * g
                * torch.where(
                    scaled_weights < qn,
                    qn,
                    torch.where(
                        scaled_weights > qp,
                        qp,
                        -scaled_weights + targets[closest_indices],
                    ),
                )
            ).unsqueeze(dim=0)
        return grad_input, grad_scale, None, None, None, None, None
