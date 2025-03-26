from torch import nn

from .quantizedLinear import QuantizedLinear
from .quantizedConv2d import QuantizedConv2d
from .quantizeConfig import QuantizeConfig


class ModelQuantizer:
    def __init__(self, model, linear_quantizers: QuantizeConfig | None = None, conv_quantizers: QuantizeConfig | None = None):
        self.model = model
        self.linear_quantizers = linear_quantizers
        self.conv_quantizers = conv_quantizers

    def _quantize_model(self, model):
        # Recursively traverse the model and replace layers in-place
        for name, child in model.named_children():
            # First, apply recursion so that submodules get quantized
            self._quantize_model(child)

            # Replace nn.Linear layers with QuantizedLinear, if desired
            if isinstance(child, nn.Linear) and self.linear_quantizers is not None:
                quant_layer = QuantizedLinear(child, self.linear_quantizers)
                model._modules[name] = quant_layer
                print(f"Quantized linear layer: {name}")

            # Replace nn.Conv2d layers with QuantizedConv2d, if desired
            elif isinstance(child, nn.Conv2d) and self.conv_quantizers is not None:
                quant_layer = QuantizedConv2d(child, self.conv_quantizers)
                model._modules[name] = quant_layer
                print(f"Quantized conv2d layer: {name}")
        return model

    def get_quantized_model(self):
        return self._quantize_model(self.model)