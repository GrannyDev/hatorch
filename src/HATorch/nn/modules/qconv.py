from typing import Optional
from torch import Tensor
import torch.nn as nn
from torch.nn import functional as F

from HATorch.quantizer import NumberFormat


__all__ = ["QConv2d"]


class QConv2d(nn.Conv2d):
    r"""
    Applies a 2D convolution over an input signal composed of several input
    planes.

    QUANTIZATION NOT FULLY IMPLEMENTED

    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        input_number_format: Optional[NumberFormat] = None,
        weight_number_format: Optional[NumberFormat] = None,
        bias_number_format: Optional[NumberFormat] = None,
        output_number_format: Optional[NumberFormat] = None,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        padding_mode="zeros",
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}

        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
            **factory_kwargs,
        )

        # Number formats
        self.input_number_format = input_number_format
        self.weight_number_format = weight_number_format
        self.bias_number_format = bias_number_format
        self.output_number_format = output_number_format

        self.reset_quant_function()

    def reset_quant_function(self):
        # Input
        if self.input_number_format is not None:
            self.Qi = self.input_number_format.quantizer_class().apply
        # Weight
        if self.weight_number_format is not None:
            self.Qw = self.weight_number_format.quantizer_class().apply
        # Bias
        if self.bias_number_format is not None:
            self.Qb = self.bias_number_format.quantizer_class().apply
        # Output
        if self.output_number_format is not None:
            self.Qo = self.output_number_format.quantizer_class().apply

    # https://github.com/pytorch/pytorch/blob/574371d828e8435cc74318101619208aaf17c416/torch/nn/modules/conv.py#L536
    def forward(self, input: Tensor) -> Tensor:
        # Input
        if self.input_number_format is not None:
            input = self.Qi(input, *self.input_number_format.parameters())

        # Weight
        if self.weight_number_format is not None:
            weight = self.Qw(self.weight, *self.weight_number_format.parameters())
        else:
            weight = self.weight

        # Bias
        if self.bias_number_format is not None:
            bias = self.Qb(self.bias, *self.bias_number_format.parameters())
        else:
            bias = self.bias

        # Output
        if self.padding_mode != "zeros":
            output = F.conv2d(
                F.pad(
                    input, self._reversed_padding_repeated_twice, mode=self.padding_mode
                ),
                weight,
                bias,
                self.stride,
                (0, 0),
                self.dilation,
                self.groups,
            )
        else:
            output = F.conv2d(
                input,
                weight,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )

        if self.output_number_format is not None:
            return self.Qo(output, *self.output_number_format.parameters())
        else:
            return output
