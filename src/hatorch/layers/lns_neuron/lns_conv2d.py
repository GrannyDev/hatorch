"""
LNS-based 2D convolution layer.

Performs elementwise products in LNS space and accumulates in integer space via an
accumulator quantizer, mirroring the LNSNeuronLinear behavior for spatial kernels.
"""

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from hatorch.quantizers import BaseQuantizer, IdentityQuantizer, IntQuantizer
from hatorch.tensors import LNSTensor, QuantizedTensor


class LNSNeuronConv2d(nn.Module):
    """
    Convolution that multiplies activations/weights in LNS and accumulates with an Int quantizer.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        groups: int = 1,
        bias: bool = True,
        weight_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        activation_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        accumulator_quantizer: Optional[IntQuantizer] = None,
        return_quant_tensor: bool = True,
    ):
        super().__init__()
        if groups != 1:
            raise NotImplementedError(
                "Grouped convolution is not supported for LNSNeuronConv2d."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (
            kernel_size
            if isinstance(kernel_size, tuple)
            else (kernel_size, kernel_size)
        )
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = (
            dilation if isinstance(dilation, tuple) else (dilation, dilation)
        )
        self.groups = groups
        self.return_quant_tensor = return_quant_tensor

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, *self.kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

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
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def _output_shape(self, h: int, w: int) -> tuple[int, int]:
        h_out = (
            h + 2 * self.padding[0] - self.dilation[0] * (self.kernel_size[0] - 1) - 1
        ) // self.stride[0] + 1
        w_out = (
            w + 2 * self.padding[1] - self.dilation[1] * (self.kernel_size[1] - 1) - 1
        ) // self.stride[1] + 1
        return h_out, w_out

    def forward(
        self, x: Union[Tensor, QuantizedTensor]
    ) -> Union[Tensor, LNSTensor, QuantizedTensor]:
        # Quantize activations and weights in LNS domain
        quant_input = self.activation_quantizer_fallback(x)
        quant_weight = self.weight_quantizer_fallback(self.weight)

        # Unfold input to (N, C * kH * kW, L) where L = H_out * W_out
        unfolded = F.unfold(
            quant_input.value,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            padding=self.padding,
            stride=self.stride,
        )

        weight_flat = quant_weight.value.view(self.out_channels, -1)
        # products shape: (N, out_channels, C*kH*kW, L)
        products = unfolded.unsqueeze(1) * weight_flat.unsqueeze(0).unsqueeze(-1)

        quant_products = self.accumulator_quantizer(products)
        summed = quant_products.value.sum(dim=2)

        if self.bias is not None:
            quant_bias = self.accumulator_quantizer(self.bias)
            summed = summed + quant_bias.value.view(1, -1, 1)

        h_out, w_out = self._output_shape(x.shape[2], x.shape[3])
        summed = summed.view(x.shape[0], self.out_channels, h_out, w_out)

        output = self.activation_quantizer_fallback(summed)

        if not self.return_quant_tensor:
            return output.value

        return output

    def extra_repr(self) -> str:
        s = f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}"
        if self.padding != (0, 0):
            s += f", padding={self.padding}"
        if self.dilation != (1, 1):
            s += f", dilation={self.dilation}"
        if self.bias is None:
            s += ", bias=False"
        return s

    @classmethod
    def from_conv2d(
        cls,
        conv: nn.Conv2d,
        weight_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        activation_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        accumulator_quantizer: Optional[IntQuantizer] = None,
        return_quant_tensor: bool = True,
    ) -> "LNSNeuronConv2d":
        quant_conv = cls(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=conv.bias is not None,
            weight_quantizer=weight_quantizer,
            activation_quantizer=activation_quantizer,
            accumulator_quantizer=accumulator_quantizer,
            return_quant_tensor=return_quant_tensor,
        )

        with torch.no_grad():
            quant_conv.weight.copy_(conv.weight)
            if conv.bias is not None:
                quant_conv.bias.copy_(conv.bias)

        return quant_conv
