from torch import nn
from torch.fx.experimental.unification.unification_tools import first

from haquantizedConv2d import HaQuantizedConv2d
from haquantizedLinear import HaQuantizedLinear
from hatorch.utils.quantizeConfig import QuantizeConfig
from hatorch.utils.logger import logger

class HaModelQuantizer:
    def __init__(
            self,
            model : 'Model',
            linear_quantizers: QuantizeConfig | None = None,
            conv_quantizers: QuantizeConfig | None = None,
            first_layer_quantizers: QuantizeConfig | None = None,
            last_layer_quantizers: QuantizeConfig | None = None
    ):
        self.model = model
        self.linear_quantizers = linear_quantizers
        self.conv_quantizers = conv_quantizers
        self.first_layer_quantizers = first_layer_quantizers
        self.last_layer_quantizers = last_layer_quantizers
        self.nbLinearLayers = 0
        self.nbConvLayers = 0
        self.lastConv2dLayer = None
        self.lastConv2dLayerModule = None
        self.lastLinearLayer = None
        self.lastLinearLayerModule = None
        self.lastName = None

    def quantize_model(self):
        self.quantize_layers(self.model.model)

        if self.lastLinearLayer is not None and self.last_layer_quantizers is not None:
            self.lastLinearLayer = HaQuantizedLinear(self.lastLinearLayer, self.last_layer_quantizers)
            self.lastLinearLayerModule._modules[self.lastName] = self.lastLinearLayer
            logger.info(f"Quantized Linear layer {self.nbLinearLayers + self.nbConvLayers} of {self.model.__class__.__name__}")

        if self.lastConv2dLayer is not None and self.last_layer_quantizers is not None:
            self.lastConv2dLayer = HaQuantizedConv2d(self.lastConv2dLayer, self.last_layer_quantizers)
            self.lastConv2dLayerModule._modules[self.lastName] = self.lastConv2dLayer
            logger.info(f"Quantized Conv2d {self.nbLinearLayers + self.nbConvLayers} layer of {self.model.__class__.__name__}")

        logger.info(f"Quantized {self.nbLinearLayers} Linear layers and {self.nbConvLayers} Conv2d layers of {self.model.__class__.__name__}")

    def quantize_layers(self, model):
        # Recursively traverse the model and replace layers in-place
        for name, child in model.named_children():
            # First, apply recursion so that submodules get quantized
            self.quantize_layers(child)

            if isinstance(child, nn.Conv2d):
                self.nbConvLayers += 1

            if isinstance(child, nn.Linear):
                self.nbLinearLayers += 1

            # Replace nn.Linear layers with QuantizedLinear, if desired
            if isinstance(child, nn.Linear) and self.linear_quantizers is not None:
                if self.nbLinearLayers + self.nbConvLayers == 1 and self.first_layer_quantizers is not None:
                    quant_layer = HaQuantizedLinear(child, self.first_layer_quantizers, True)
                else :
                    quant_layer = HaQuantizedLinear(child, self.linear_quantizers)
                model._modules[name] = quant_layer
                self.lastName = name
                self.lastLinearLayer = child
                self.lastLinearLayerModule = model
                self.lastConv2dLayer = None
                self.lastConv2dLayerModule = None

            # Replace nn.Conv2d layers with QuantizedConv2d, if desired
            elif isinstance(child, nn.Conv2d) and self.conv_quantizers is not None:
                if self.nbLinearLayers + self.nbConvLayers == 1 and self.first_layer_quantizers is not None:
                    quant_layer = HaQuantizedConv2d(child, self.first_layer_quantizers, True)
                else :
                    quant_layer = HaQuantizedConv2d(child, self.conv_quantizers)
                model._modules[name] = quant_layer
                self.lastName = name
                self.lastLinearLayer = None
                self.lastLinearLayerModule = None
                self.lastConv2dLayer = child
                self.lastConv2dLayerModule = model
