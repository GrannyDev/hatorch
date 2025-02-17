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
    
    def to_quantizer(self) -> 'SFixQuantizer':
        return SFixQuantizer(self)


class SFixQuantizer(Quantizer):
    def __init__(self, sfix: SFix):
        super().__init__(sfix)

    def quantize(self, input: Tensor) -> Tensor:
        two = torch.Tensor([2])
        ulp = torch.pow(two, self.number_format.lsb)
        
        ulp = ulp.to(input.device)
        
        return ulp * torch.round(input / ulp)