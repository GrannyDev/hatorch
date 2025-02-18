from typing import Any, Tuple
import torch
from torch import Tensor

from .base import NumberFormat, Quantizer


__all__ = ["SFix"]


class SFix(NumberFormat):
    def __init__(self, msb: int, lsb: int):
        assert msb > lsb
        self.msb = msb
        self.lsb = lsb

    def bits(self) -> int:
        return self.msb - self.lsb + 1
    
    def __str__(self):
        return f"SFix({self.msb}, {self.lsb})"
    
    def quantizer_class(self) -> 'SFixQuantizer':
        return SFixQuantizer


class SFixQuantizer(Quantizer):
    
    #TODO: Clipping
    @staticmethod
    def forward(input: Tensor, sfix: SFix) -> Tensor:
        two = torch.Tensor([2])
        ulp = torch.pow(two, sfix.lsb)
        
        ulp = ulp.to(input.device)
        
        return ulp * torch.round(input / ulp)
    
    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Tensor, SFix], output: Any) -> None:
        pass

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `SFixQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,sfix))/(partial x) = 1
        - (partial Q(x,sfix))/(partial sfix) = None
        """
        return 1 * grad_output, None