# import torch
from torch import Tensor
import torch.nn as nn
from torch.nn import functional as F

from HATorch.quantizer import NumberFormat


__all__ = ["QLinear"]


class QLinear(nn.Linear):
    r"""Applies an affine linear transformation to the incoming data: :math:`y = xA^T + b`.

    QUANTIZATION NOT FULLY IMPLEMENTED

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
        weight_number_format: NumberFormat,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(in_features, out_features, bias, **factory_kwargs)
        self.weight_number_format = weight_number_format
        self.weight_quantizer = weight_number_format.quantizer_class()

    def forward(self, input: Tensor) -> Tensor:
        quantized_weight = self.weight_quantizer.apply(
            self.weight, *self.weight_number_format.parameters()
        )
        return F.linear(input, quantized_weight, self.bias)
