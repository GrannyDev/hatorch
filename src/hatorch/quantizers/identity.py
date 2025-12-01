from typing import Any, Dict, Union

import torch
from torch import Tensor

from hatorch.quantizers.base import BaseQuantizer
from hatorch.layers.quantized_tensor import QuantTensor


class IdentityQuantizer(BaseQuantizer):
    """
    Identity quantizer that performs no quantization (pass-through).

    Useful as a placeholder when no quantization is desired for certain tensors.
    """

    def __init__(self):
        super().__init__(enabled=True)

    def forward(self, x: Union[Tensor, QuantTensor]) -> QuantTensor:
        """Return input as QuantTensor with identity scale."""
        # Extract tensor if QuantTensor input
        if isinstance(x, QuantTensor):
            return x  # Pass through existing QuantTensor

        # Wrap plain tensor as QuantTensor with identity quantization
        return QuantTensor(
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
