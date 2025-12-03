"""
Pure LNS 2D convolution layer.

Quantizes inputs/weights/bias to LNS (or passes through) and applies torch.nn.functional.conv2d
directly on the quantized values. Accumulation stays in LNS domain.
"""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from hatorch.quantizers import BaseQuantizer, IdentityQuantizer
from hatorch.tensors import LNSTensor, QuantizedTensor


class LNSConv2d(nn.Module):
    """
    Conv2d operating entirely in the LNS domain.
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
        bias_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        return_quant_tensor: bool = True,
    ):
        super().__init__()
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

        out = F.conv2d(
            q_input.value,
            q_weight.value,
            bias=bias_val,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

        if not self.return_quant_tensor:
            return out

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
    def from_conv2d(
        cls,
        conv: nn.Conv2d,
        weight_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        activation_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        bias_quantizer: Optional[BaseQuantizer[LNSTensor]] = None,
        return_quant_tensor: bool = True,
    ) -> "LNSConv2d":
        layer = cls(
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
            bias_quantizer=bias_quantizer,
            return_quant_tensor=return_quant_tensor,
        )

        with torch.no_grad():
            layer.weight.copy_(conv.weight)
            if conv.bias is not None:
                layer.bias.copy_(conv.bias)

        return layer

    def extra_repr(self) -> str:
        s = f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}"
        if self.padding != (0, 0):
            s += f", padding={self.padding}"
        if self.dilation != (1, 1):
            s += f", dilation={self.dilation}"
        if self.groups != 1:
            s += f", groups={self.groups}"
        if self.bias is None:
            s += ", bias=False"
        return s
