"""
Quantized linear (fully connected) layer.

This module provides a quantized version of PyTorch's Linear layer,
using QuantTensor for proper quantization flow and configurable quantizers.
"""

import math
from typing import Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from hatorch.tensors.lns_tensor import LNSTensor
from hatorch.quantizers.base import BaseQuantizer, IdentityQuantizer


class LNSLinear(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        # TODO: weight quantizer is typed LNSQuantizer
        weight_quantizer_fallback: Optional[BaseQuantizer] = None,
        # TODO: activation quantizer is typed LNSQuantizer
        activation_quantizer_fallback: Optional[BaseQuantizer] = None,
        # TODO: accumulator quantizer is typed SfixQuantizer
        accumulator_quantizer: Optional[BaseQuantizer] = None,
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
            weight_quantizer_fallback
            if weight_quantizer_fallback is not None
            else IdentityQuantizer()
        )
        self.activation_quantizer_fallback = (
            activation_quantizer_fallback
            if activation_quantizer_fallback is not None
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

    # TODO: implement the forward. If x is LNSTensor then quantize with s
    def forward(self, x: Union[Tensor, LNSTensor]) -> Union[Tensor, LNSTensor]:
        """
        Forward pass with quantization.

        Args:
            x: Input tensor or QuantTensor

        Returns:
            Output tensor or QuantTensor
        """
        if isinstance(x, Tensor):
            x_lns = self.activation_quantizer_fallback(x)
            # TODO: quant self.weight to same lns format of x_lns
            weight_lns = self.weight
            return x_lns
        else:
            x_lns: LNSTensor = x
            # TODO: quant self.weight to same lns format of x_lns
            weight_lns = self.weight
            return x_lns


        # Quantize bias if present (returns QuantTensor)
        if self.bias is not None:
            quant_bias_qt = self.bias_quantizer(self.bias)
            quant_bias = quant_bias_qt.value
        else:
            quant_bias = None
            quant_bias_qt = None

        # Perform linear operation with quantized values (extract .value from QuantTensors)
        output = F.linear(quant_input_qt.value, quant_weight_qt.value, quant_bias)

        # Return as QuantTensor if requested
        if self.return_quant_tensor:
            # Compute output scale: weight_scale * input_scale
            output_scale = quant_weight_qt.scale * quant_input_qt.scale

            # Handle per-channel scales (weight quantization might be per-channel)
            if output_scale.numel() > 1:
                # Per-channel output scale - reshape to broadcast correctly
                output_scale = output_scale.view(-1, 1)

            return QuantTensor(
                value=output,
                scale=output_scale,
                zero_point=None,
                bit_width=quant_input_qt.bit_width,
                signed=True,
            )
        else:
            # Return plain tensor
            return output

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
    #     Create a QuantLinear from an existing Linear layer.

    #     Args:
    #         linear: Original Linear layer
    #         weight_quantizer: Quantizer for weights
    #         activation_quantizer: Quantizer for activations
    #         bias_quantizer: Quantizer for bias
    #         return_quant_tensor: Whether to return QuantTensor

    #     Returns:
    #         QuantLinear layer with copied parameters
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
