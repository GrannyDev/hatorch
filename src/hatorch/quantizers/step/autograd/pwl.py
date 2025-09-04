from torch import Tensor
from torch.autograd import Function

from hatorch.quantizers.step.utils import _forward_bucketize_tie


class StepPWL(Function):
    """
    Exact step quantizer with piece wise linear approximator for backward:
    dQ/dx = 1 if x is in bound otherwise 0
    """

    @staticmethod
    def forward(
        ctx, x: Tensor, levels: Tensor, boundaries: Tensor, directions: Tensor
    ) -> Tensor:
        ctx.save_for_backward(x, boundaries)
        return _forward_bucketize_tie(x, levels, boundaries, directions)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x, boundaries = ctx.saved_tensors

        b0 = boundaries[0]
        b1 = boundaries[-1]

        in_bound = ((b0 <= x) & (x <= b1)).to(x.dtype)

        grad_x = grad_output * in_bound

        return grad_x, None, None, None
