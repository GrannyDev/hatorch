# import torch
from typing import Optional
from torch import Tensor
import torch.nn as nn
from torch.nn import functional as F

from HATorch.quantizer import NumberFormat


__all__ = ["QLinear"]


class QLinear(nn.Linear):
    r"""Applies an affine linear transformation to the incoming data: :math:`y = xA^T + b`.

    Args:
        in_features: size of each input sample
        out_features: size of each output sample
        bias: If set to ``False``, the layer will not learn an additive bias.
            Default: ``True``

    Shape:
        - Input: :math:`(*, H_{in})` where :math:`*` means any number of
          dimensions including none and :math:`H_{in} = \text{in\_features}`.
        - Output: :math:`(*, H_{out})` where all but the last dimension
          are the same shape as the input and :math:`H_{out} = \text{out\_features}`.

    Attributes:
        weight: the learnable weights of the module of shape
            :math:`(\text{out\_features}, \text{in\_features})`. The values are
            initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`, where
            :math:`k = \frac{1}{\text{in\_features}}`
        bias:   the learnable bias of the module of shape :math:`(\text{out\_features})`.
                If :attr:`bias` is ``True``, the values are initialized from
                :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})` where
                :math:`k = \frac{1}{\text{in\_features}
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        input_number_format: Optional[NumberFormat] = None,
        weight_number_format: Optional[NumberFormat] = None,
        bias_number_format: Optional[NumberFormat] = None,
        output_number_format: Optional[NumberFormat] = None,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(in_features, out_features, bias, **factory_kwargs)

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
        output = F.linear(input, weight, bias)

        if self.output_number_format is not None:
            return self.Qo(output, *self.output_number_format.parameters())
        else:
            return output
