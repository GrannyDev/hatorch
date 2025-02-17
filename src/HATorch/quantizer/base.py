from torch import Tensor
import torch.nn as nn

class NumberFormat:
    def bits(self) -> int:
        r"""Return the number of bits used to represent this number format."""
        raise NotImplemented

    def __str__(self) -> str:
        raise NotImplemented

    def to_quantizer(self) -> 'Quantizer':
        return Quantizer(self)

class Quantizer(nn.Module):
    def __init__(self, number_format: NumberFormat):
        super().__init__()
        self.number_format = number_format

    def quantize(self, input: Tensor) -> Tensor:
        raise NotImplemented