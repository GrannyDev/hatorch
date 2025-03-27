from torch import nn

from models import Model
from .quantizedLinear import QuantizedLinear
from .quantizedConv2d import QuantizedConv2d
from .quantizeConfig import QuantizeConfig
from .logger import logger

class ModelQuantizer:
    def __init__(self, model : Model, linear_quantizers: QuantizeConfig | None = None, conv_quantizers: QuantizeConfig | None = None):
        self.model = model
        self.linear_quantizers = linear_quantizers
        self.conv_quantizers = conv_quantizers
        self.nbLinearLayers = 0
        self.nbConvLayers = 0

    def quantize_model(self):
        self._quantize_layers(self.model.model)
        logger.info(f"Quantized {self.nbLinearLayers} Linear layers and {self.nbConvLayers} Conv2d layers of {self.model.__class__.__name__}")

    def _quantize_layers(self, model):
        # Recursively traverse the model and replace layers in-place
        for name, child in model.named_children():
            # First, apply recursion so that submodules get quantized
            self._quantize_layers(child)

            if isinstance(child, nn.Conv2d):
                self.nbConvLayers += 1

            if isinstance(child, nn.Linear):
                self.nbLinearLayers += 1

            # Replace nn.Linear layers with QuantizedLinear, if desired
            if isinstance(child, nn.Linear) and self.linear_quantizers is not None:
                quant_layer = QuantizedLinear(child, self.linear_quantizers)
                model._modules[name] = quant_layer

            # Replace nn.Conv2d layers with QuantizedConv2d, if desired
            elif isinstance(child, nn.Conv2d) and self.conv_quantizers is not None:
                quant_layer = QuantizedConv2d(child, self.conv_quantizers)
                model._modules[name] = quant_layer
