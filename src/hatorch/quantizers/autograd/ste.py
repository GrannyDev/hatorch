from torch import Tensor
from torch.autograd import Function

from hatorch.quantizers.utils import _forward_bucketize_tie


class StepSTE(Function):
    """
    Exact step quantizer with straight-through estimator:
    dQ/dx = 1
    """

    @staticmethod
    def forward(
        ctx, x: Tensor, levels: Tensor, boundaries: Tensor, directions: Tensor
    ) -> Tensor:
        return _forward_bucketize_tie(x, levels, boundaries, directions)

    @staticmethod
    def backward(ctx, grad_output: Tensor):  # type: ignore
        grad_x = grad_output  # STE
        return grad_x, None, None, None
