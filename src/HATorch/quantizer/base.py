import torch
import torch.nn as nn
from torch import Tensor

from abc import ABC
from typing import Any, Tuple


class NumberFormat(ABC, nn.Module):
    def bits(self) -> int:
        r"""Return the number of bits used to represent this number format."""
        raise NotImplementedError

    def quantizer_class(self) -> "Quantizer":
        return Quantizer


class Quantizer(torch.autograd.Function):
    @staticmethod
    def forward(input: Tensor, *args, **kwargs) -> Tensor:
        pass

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
        pass

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        pass
