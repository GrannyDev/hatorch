from torch.nn import Dropout

from hatorch.layers.quantized_tensor import QuantTensor


class QuantDropout(Dropout):
    """
    Quantized version of nn.Dropout.
    Handles QuantTensor inputs and outputs while performing dropout.
    """
    def forward(self, x: QuantTensor) -> QuantTensor:
        x.value = super().forward(x.value)
        return x
