"""
Quantized linear (fully connected) layer.

This module provides a quantized version of PyTorch's Linear layer,
using LNSTensor wrappers for proper quantization flow and configurable quantizers.
"""

import math
from typing import Optional, Union
import torch
import torch.nn as nn
from torch import Tensor

from hatorch.tensors import IntTensor, LNSTensor, QuantizedTensor
from hatorch.quantizers import (
    IntQuantizer,
    BaseQuantizer,
    IdentityQuantizer,
)


class LNSNeuronLinear(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        weight_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        activation_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        accumulator_quantizer: Optional[IntQuantizer] = None,
        return_quant_tensor: bool = True,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.return_quant_tensor = return_quant_tensor

        # Initialize weight and bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

        # Set up quantizers
        self.weight_quantizer_fallback = (
            weight_quantizer if weight_quantizer is not None else IdentityQuantizer()
        )
        self.activation_quantizer_fallback = (
            activation_quantizer
            if activation_quantizer is not None
            else IdentityQuantizer()
        )
        self.accumulator_quantizer = (
            accumulator_quantizer
            if accumulator_quantizer is not None
            else IdentityQuantizer()
        )

    def reset_parameters(self) -> None:
        """Initialize parameters using Kaiming initialization."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Union[Tensor, QuantizedTensor]) -> Union[Tensor, LNSTensor]:
        """
        Forward pass with quantization.

        Args:
            x: Input tensor or LNSTensor

        Returns:
            Output tensor or LNSTensor
        """
        # Quantize inputs and weights in LNS domain
        quant_input = self.activation_quantizer_fallback(x)
        quant_weight = self.weight_quantizer_fallback(self.weight)

        # Elementwise products in LNS space (broadcasted over batch and output dim)
        products = quant_input.value.unsqueeze(1) * quant_weight.value.unsqueeze(0)

        # Accumulator quantization before reduction
        quant_products = self.accumulator_quantizer(products)
        summed = quant_products.value.sum(dim=-1)

        if self.bias is not None:
            summed = summed + self.accumulator_quantizer(self.bias)

        if not self.return_quant_tensor:
            return summed

        if isinstance(quant_products, IntTensor):
            return IntTensor(
                value=summed,
                scale=quant_products.scale,
                zero_point=quant_products.zero_point,
                bit_width=quant_products.bit_width,
                signed=quant_products.signed,
            )

        # Fallback: preserve quantization metadata if accumulator uses identity or other QT
        return QuantizedTensor(
            value=summed,
            scale=quant_products.scale,
            zero_point=quant_products.zero_point,
        )

    def extra_repr(self) -> str:
        """Return string representation of layer parameters."""
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"

    # @classmethod
    # def from_linear(
    #     cls,
    #     linear: nn.Linear,
    #     weight_quantizer: Optional[BaseQuantizer] = None,
    #     activation_quantizer: Optional[BaseQuantizer] = None,
    #     bias_quantizer: Optional[BaseQuantizer] = None,
    #     return_quant_tensor: bool = False,
    # ) -> "LNSLinear":
    #     """
    #     Create an IntLinear from an existing Linear layer.

    #     Args:
    #         linear: Original Linear layer
    #         weight_quantizer: Quantizer for weights
    #         activation_quantizer: Quantizer for activations
    #         bias_quantizer: Quantizer for bias
    #         return_quant_tensor: Whether to return a quantized tensor

    #     Returns:
    #         IntLinear layer with copied parameters
    #     """
    #     quant_linear = cls(
    #         in_features=linear.in_features,
    #         out_features=linear.out_features,
    #         bias=linear.bias is not None,
    #         activation_quantizer_fallback=weight_quantizer,
    #         activation_quantizer=activation_quantizer,
    #         bias_quantizer=bias_quantizer,
    #         return_quant_tensor=return_quant_tensor,
    #     )

    #     # Copy weights
    #     with torch.no_grad():
    #         quant_linear.weight.copy_(linear.weight)
    #         if linear.bias is not None:
    #             quant_linear.bias.copy_(linear.bias)

    #     return quant_linear
