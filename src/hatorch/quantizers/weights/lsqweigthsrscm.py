from typing import Any, Tuple

import torch
from torch import Tensor
import math

from ..basequantizer import BaseQuantizer


__all__ = ["LsqWeightsRscm"]


class LsqWeightsRscmQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        input: Tensor, scale: Tensor, targets: Tensor, qn: int, qp: int, g: int
    ) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip(x/s, min, max))

        """

        # Expand the coefficients and weights to match the shape of the weights for broadcasting
        extended_targets = targets.unsqueeze(0).unsqueeze(0)
        extended_weights = torch.clamp(input / scale, qn, qp).unsqueeze(-1)

        # Find the closest values in targets for each weight
        differences = torch.abs(extended_weights - extended_targets)
        closest_indices = torch.argmin(differences, dim=-1)

        return targets[closest_indices] * scale

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, Tensor, Tensor, int, int, int], output: Any
    ) -> None:
        input, scale, targets, qn, qp, g = inputs
        ctx.save_for_backward(input, scale)
        ctx.other = targets, qn, qp, g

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
        input, scale = ctx.saved_tensors
        targets, qn, qp, g = ctx.other
        if ctx.needs_input_grad[0]:  # input
            scaled_weights = input / scale
            mask = (scaled_weights > qn) & (scaled_weights < qp)
            grad_input = grad_output * mask  # STE
        if ctx.needs_input_grad[1]:  # scale
            scaled_weights = input / scale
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
        return grad_input, grad_scale, None, None, None, None


class LsqWeightsRscm(BaseQuantizer):
    quantizer = LsqWeightsRscmQuantizer

    def __init__(self, targets: torch.Tensor, device: torch.device):
        super(LsqWeightsRscm, self).__init__(device)
        self.targets = targets

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor):
        qn = torch.min(self.targets).item()
        qp = torch.max(self.targets).item()
        g = 1.0 / math.sqrt(weights.numel() * qp)
        scale = (
            (2 * weights.abs().mean() / math.sqrt(qp))
            .clone()
            .detach()
            .to(device=self.device, dtype=weights.dtype)
        )
        return {"scale": scale, "targets": self.targets, "qn": qn, "qp": qp, "g": g}

    def learnable_params(self) -> dict:
        return {"scale": True, "targets": False, "qn": False, "qp": False, "g": False}
