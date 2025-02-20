from abc import ABC
from typing import Any, Tuple
import torch
from torch import Tensor


class NumberFormat(ABC):
    def bits(self) -> int:
        r"""Return the number of bits used to represent this number format."""
        raise NotImplementedError

    def quantizer_class(self) -> "Quantizer":
        return Quantizer


class Quantizer(torch.autograd.Function):
    @staticmethod
    def forward(input: Tensor, number_format: NumberFormat) -> Tensor:
        pass

    @staticmethod
    def setup_context(
        ctx: Any, inputs: Tuple[Tensor, NumberFormat], output: Any
    ) -> None:
        pass

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        pass
