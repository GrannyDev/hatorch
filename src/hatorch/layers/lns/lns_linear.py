"""
Pure LNS linear layer.

This layer quantizes inputs/weights/bias to LNS (or passes through) and applies
torch.nn.functional.linear directly on the quantized values. Accumulation stays in
the LNS domain (no integer accumulator).
"""

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from hatorch.quantizers import BaseQuantizer, IdentityQuantizer
from hatorch.tensors import LNSTensor, QuantizedTensor


class LNSLinear(nn.Module):
    """
    Linear layer operating entirely in the LNS domain.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        weight_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        activation_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        bias_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        return_quant_tensor: bool = True,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.return_quant_tensor = return_quant_tensor

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

        self.weight_quantizer = (
            weight_quantizer if weight_quantizer is not None else IdentityQuantizer()
        )
        self.activation_quantizer = (
            activation_quantizer
            if activation_quantizer is not None
            else IdentityQuantizer()
        )
        self.bias_quantizer = (
            bias_quantizer if bias_quantizer is not None else IdentityQuantizer()
        )

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / fan_in**0.5
            nn.init.uniform_(self.bias, -bound, bound)

    def _metadata_from(
        self, quantized: Union[LNSTensor, QuantizedTensor]
    ) -> tuple[float, int, int, bool]:
        if isinstance(quantized, LNSTensor):
            return (
                quantized.log_base,
                quantized.exponent_msb,
                quantized.exponent_lsb,
                quantized.signed_exponent,
            )
        return 2.0, 1, 0, False

    def forward(self, x: Union[Tensor, QuantizedTensor]) -> Union[Tensor, LNSTensor]:
        q_input = self.activation_quantizer(x)
        q_weight = self.weight_quantizer(self.weight)

        if self.bias is not None:
            q_bias = self.bias_quantizer(self.bias)
            bias_val = q_bias.value
        else:
            q_bias = None
            bias_val = None

        out = F.linear(q_input.value, q_weight.value, bias_val)

        if not self.return_quant_tensor:
            return out

        # Use input metadata when available; fall back to weight metadata/defaults.
        log_base, exp_msb, exp_lsb, signed_exp = self._metadata_from(q_input)
        if isinstance(q_input, QuantizedTensor) and not isinstance(q_input, LNSTensor):
            log_base, exp_msb, exp_lsb, signed_exp = self._metadata_from(q_weight)

        return LNSTensor(
            value=out,
            scale=torch.tensor([1.0], device=out.device, dtype=out.dtype),
            zero_point=None,
            log_base=log_base,
            exponent_msb=exp_msb,
            exponent_lsb=exp_lsb,
            signed_exponent=signed_exp,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        weight_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        activation_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        bias_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        return_quant_tensor: bool = True,
    ) -> "LNSLinear":
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            weight_quantizer=weight_quantizer,
            activation_quantizer=activation_quantizer,
            bias_quantizer=bias_quantizer,
            return_quant_tensor=return_quant_tensor,
        )

        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None:
                layer.bias.copy_(linear.bias)

        return layer

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"
