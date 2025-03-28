from typing import Any, Tuple

import torch
from torch import Tensor
import math

from ..basequantizer import BaseQuantizer


__all__ = ["LsqWeights"]


class LsqWeightsQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(input: Tensor, scale: Tensor, qn: int, qp: int, g: int) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip(x/s, min, max))

        """
        return (input / scale).clip(qn, qp).round() * scale

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, Tensor, int, int, int], output: Any
    ) -> None:
        input, scale, qn, qp, g = inputs
        ctx.save_for_backward(input, scale)
        ctx.other = qn, qp, g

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
        qn, qp, g = ctx.other
        if ctx.needs_input_grad[0]:  # input
            scaled_weights = input / scale
            mask = (scaled_weights > qn) & (scaled_weights < qp)
            grad_input = grad_output * mask  # STE
        if ctx.needs_input_grad[1]:  # scale
            scaled_input = input / scale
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
        return grad_input, grad_scale, None, None, None


class LsqWeights(BaseQuantizer):
    quantizer = LsqWeightsQuantizer

    def __init__(self, bits: int, device: torch.device):
        super(LsqWeights, self).__init__(device)
        self.bits = bits

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor):
        qn = -(2 ** (self.bits - 1))
        qp = 2 ** (self.bits - 1) - 1
        g = 1.0 / math.sqrt(weights.numel() * qp)
        scale = (
            (2 * weights.abs().mean() / math.sqrt(qp))
            .clone()
            .detach()
            .to(device=self.device, dtype=weights.dtype)
        )
        return {"scale": scale, "qn": qn, "qp": qp, "g": g}

    def learnable_params(self) -> dict:
        return {"scale": True, "qn": False, "qp": False, "g": False}
