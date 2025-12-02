import torch
from torch import Tensor
from torch.autograd import Function

from hatorch.quantizers.utils import _forward_bucketize_tie


class StepMAD(Function):
    """
    Exact step quantizer with Magnitude-aware Differentiation (MAD) [1] approximator for backward:
    dQ/dx = 1 if x is in bound otherwise 0

    [1] C. Sakr, S. Dai, R. Venkatesan, B. Zimmer, W. J. Dally, et B. Khailany,
    "Optimal Clipping and Magnitude-aware Differentiation for Improved Quantization-aware Training",
    2022. doi: 10.48550/arXiv.2206.06501.
    """

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        levels: Tensor,
        boundaries: Tensor,
        directions: Tensor,
    ) -> Tensor:
        ctx.save_for_backward(x, boundaries, levels)
        return _forward_bucketize_tie(x, levels, boundaries, directions)

    @staticmethod
    def backward(ctx, grad_output: Tensor):  # type: ignore
        x, boundaries, levels = ctx.saved_tensors

        b0 = boundaries[0]
        b1 = boundaries[-1]

        left_mask = x < b0
        in_mask = (b0 <= x) & (x <= b1)
        right_mask = x > b1

        left_term = torch.where(left_mask, levels[0] / x, torch.zeros_like(x))
        right_term = torch.where(right_mask, levels[-1] / x, torch.zeros_like(x))

        grad_x = grad_output * (left_term + in_mask.to(x.dtype) + right_term)
        return grad_x, None, None, None
