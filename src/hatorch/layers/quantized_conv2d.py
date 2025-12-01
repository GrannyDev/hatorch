"""
Quantized 2D convolution layer.

This module provides a quantized version of PyTorch's Conv2d layer,
using QuantTensor for proper quantization flow and configurable quantizers.
"""

import math
from typing import Optional, Union, Literal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from hatorch.layers.quantized_tensor import QuantTensor
from hatorch.quantizers.base import BaseQuantizer, IdentityQuantizer
from quantized_tensor import QuantTensor


class QuantConv2d(nn.Module):
    """
    Quantized 2D convolution layer.
    
    Applies quantization to weights, activations, and optionally bias.
    Supports different quantizers for each component.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of the convolution kernel
        stride: Stride of the convolution (default: 1)
        padding: Padding added to input (default: 0)
        dilation: Spacing between kernel elements (default: 1)
        groups: Number of blocked connections (default: 1)
        bias: Whether to include bias term (default: True)
        weight_quantizer: Quantizer for weights (default: IdentityQuantizer)
        activation_quantizer: Quantizer for activations (default: IdentityQuantizer)
        bias_quantizer: Quantizer for bias (default: IdentityQuantizer)
        return_quant_tensor: Whether to return QuantTensor or regular Tensor (default: False)
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, tuple],
        stride: Union[int, tuple] = 1,
        padding: Union[int, tuple] = 0,
        dilation: Union[int, tuple] = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
        reversed_padding_repeated_twice: list[int] = None,
        weight_quantizer: Optional[BaseQuantizer] = None,
        activation_quantizer: Optional[BaseQuantizer] = None,
        bias_quantizer: Optional[BaseQuantizer] = None,
        return_quant_tensor: bool = False,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.padding_mode = padding_mode
        self.reversed_padding_repeated_twice = reversed_padding_repeated_twice
        self.groups = groups
        self.return_quant_tensor = return_quant_tensor
        
        # Initialize weight and bias
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
        
        # Set up quantizers
        self.weight_quantizer = weight_quantizer if weight_quantizer is not None else IdentityQuantizer()
        self.activation_quantizer = activation_quantizer if activation_quantizer is not None else IdentityQuantizer()
        self.bias_quantizer = bias_quantizer if bias_quantizer is not None else IdentityQuantizer()
    
    def reset_parameters(self) -> None:
        """Initialize parameters using Kaiming initialization."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(self, x: Union[Tensor, QuantTensor]) -> Union[Tensor, QuantTensor]:
        """
        Forward pass with quantization.
        
        Args:
            x: Input tensor or QuantTensor
            
        Returns:
            Output tensor or QuantTensor (depending on return_quant_tensor)
        """
        # Quantize input activation (quantizers now return QuantTensor)
        quant_input_qt = self.activation_quantizer(x)
        
        # Quantize weight (returns QuantTensor)
        quant_weight_qt = self.weight_quantizer(self.weight)

        # Quantize bias if present (returns QuantTensor)
        if self.bias is not None:
            quant_bias = self.bias_quantizer(self.bias).value
        else:
            quant_bias = None

        # Reshape scales/zero_points for per-channel quantization (channel-first)
        if quant_weight_qt.value.numel() > 1:
            # Weight: [out_channels, in_channels/groups, kH, kW]
            # Scale: [out_channels] -> [out_channels, 1, 1, 1]
            new_shape = [quant_weight_qt.scale.numel()] + [1] * (x.ndim - 1)
            quant_weight_qt.scale = quant_weight_qt.scale.view(new_shape)
            if quant_weight_qt.zero_point is not None:
                quant_weight_qt.zero_point = quant_weight_qt.zero_point.view(new_shape)
        
        # Perform convolution with quantized values (extract .value from QuantTensors)
        if self.padding_mode != "zeros":
            x = F.pad(
                quant_input_qt.value,
                self.reversed_padding_repeated_twice,
                mode=self.padding_mode,
            )
        else:
            x = quant_input_qt.value
        output = F.conv2d(
            x * quant_input_qt.scale + quant_input_qt.zero_point,
            quant_weight_qt.value * quant_weight_qt.scale + quant_weight_qt.zero_point,
            quant_bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        
        # Return as QuantTensor if requested
        if self.return_quant_tensor:
            # Compute output scale: weight_scale * input_scale
            # This is the proper scale for the output of convolution
            output_scale = quant_weight_qt.scale * quant_input_qt.scale
            
            # Handle per-channel scales (weight quantization might be per-channel)
            if output_scale.numel() > 1:
                # Per-channel output scale - reshape to broadcast correctly
                output_scale = output_scale.view(-1, 1, 1, 1)
            
            return QuantTensor(
                value=output,
                scale=output_scale,
                zero_point=None,
                bit_width=quant_input_qt.bit_width,  # Use input bit width for output
                signed=True,
            )
        else:
            # Return plain tensor
            return output
    
    def extra_repr(self) -> str:
        """Return string representation of layer parameters."""
        s = (f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
             f"stride={self.stride}")
        if self.padding != (0, 0):
            s += f", padding={self.padding}"
        if self.dilation != (1, 1):
            s += f", dilation={self.dilation}"
        if self.groups != 1:
            s += f", groups={self.groups}"
        if self.bias is None:
            s += ", bias=False"
        return s
    
    @classmethod
    def from_conv2d(
        cls,
        conv: nn.Conv2d,
        weight_quantizer: Optional[BaseQuantizer] = None,
        activation_quantizer: Optional[BaseQuantizer] = None,
        bias_quantizer: Optional[BaseQuantizer] = None,
        return_quant_tensor: bool = False,
    ) -> 'QuantConv2d':
        """
        Create a QuantConv2d from an existing Conv2d layer.
        
        Copies weights and configuration from the original layer.
        
        Args:
            conv: Original Conv2d layer
            weight_quantizer: Quantizer for weights
            activation_quantizer: Quantizer for activations
            bias_quantizer: Quantizer for bias
            return_quant_tensor: Whether to return QuantTensor
            
        Returns:
            QuantConv2d layer with copied parameters
        """
        quant_conv = cls(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=conv.bias is not None,
            padding_mode=conv.padding_mode,
            reversed_padding_repeated_twice=conv._reversed_padding_repeated_twice, # No idea why this is private
            weight_quantizer=weight_quantizer,
            activation_quantizer=activation_quantizer,
            bias_quantizer=bias_quantizer,
            return_quant_tensor=return_quant_tensor,
        )
        
        # Copy weights
        with torch.no_grad():
            quant_conv.weight.copy_(conv.weight)
            if conv.bias is not None:
                quant_conv.bias.copy_(conv.bias)
        
        return quant_conv
