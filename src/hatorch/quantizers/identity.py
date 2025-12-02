from typing import Any, Dict, Union

import torch
from torch import Tensor

from .base import BaseQuantizer
from hatorch.tensors import IntTensor, QuantizedTensor


class IdentityQuantizer(BaseQuantizer):
    """
    Identity quantizer that performs no quantization (pass-through).

    Useful as a placeholder when no quantization is desired for certain tensors.
    """

    def __init__(self):
        super().__init__(enabled=True)

    def forward(self, x: Union[Tensor, QuantizedTensor]) -> QuantizedTensor:
        """Return input as QuantizedTensor with identity scale."""
        # Extract tensor if QuantizedTensor input
        if isinstance(x, QuantizedTensor):
            return x  # Pass through existing quantized tensor

        # Wrap plain tensor as IntTensor with identity quantization
        return IntTensor(
            value=x,
            scale=torch.tensor(1.0, device=x.device, dtype=x.dtype),
            zero_point=None,
            bit_width=None,
            signed=True,
        )

    def extra_repr(self) -> str:
        return "Identity (no quantization)"

    def _initialize_from_qparams(self, qparams: Dict[str, Any]) -> None:
        """No parameters to initialize."""
        pass
