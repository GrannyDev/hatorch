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
        weight_number_format: NumberFormat,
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
        self.weight_number_format = weight_number_format
        self.weight_quantizer = weight_number_format.quantizer_class()

    # https://github.com/pytorch/pytorch/blob/574371d828e8435cc74318101619208aaf17c416/torch/nn/modules/conv.py#L536
    def forward(self, input: Tensor) -> Tensor:
        quantized_weight = self.weight_quantizer.apply(
            self.weight, *self.weight_number_format.parameters()
        )

        if self.padding_mode != "zeros":
            return F.conv2d(
                F.pad(
                    input, self._reversed_padding_repeated_twice, mode=self.padding_mode
                ),
                quantized_weight,
                self.bias,
                self.stride,
                (0, 0),
                self.dilation,
                self.groups,
            )

        return F.conv2d(
            input,
            quantized_weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
