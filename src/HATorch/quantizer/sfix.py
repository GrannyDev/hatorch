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
    def __init__(self, number_format: SFix):
        self.number_format = number_format

    def quantize(self, input: Tensor) -> Tensor:
        return torch.round(input)