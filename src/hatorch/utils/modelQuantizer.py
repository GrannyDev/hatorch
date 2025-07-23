from torch import nn
from torch.fx.experimental.unification.unification_tools import first

from .quantizedLinear import QuantizedLinear
from .quantizedConv2d import QuantizedConv2d
from .quantizeConfig import QuantizeConfig
from .logger import logger

class ModelQuantizer:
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
        self.__quantize_layers(self.model.model)

        if self.lastLinearLayer is not None:
            if self.last_layer_quantizers is not None:
                self.lastLinearLayer = QuantizedLinear(self.lastLinearLayer, self.last_layer_quantizers)
                self.lastLinearLayerModule._modules[self.lastName] = self.lastLinearLayer
                print("Quantizing last linear layer:", self.lastName, "with quantizers:", self.last_layer_quantizers)
            else:
                self.model.model._modules[self.lastName] = self.lastLinearLayer

        if self.lastConv2dLayer is not None:
            if self.last_layer_quantizers is not None:
                self.lastConv2dLayer = QuantizedConv2d(self.lastConv2dLayer, self.last_layer_quantizers)
                self.lastConv2dLayerModule._modules[self.lastName] = self.lastConv2dLayer
                print("Quantizing last conv layer:", self.lastName, "with quantizers:", self.last_layer_quantizers)
            else:
                self.model.model._modules[self.lastName] = self.lastConv2dLayer

        logger.info(f"Quantized {self.nbLinearLayers} Linear layers and {self.nbConvLayers} Conv2d layers of {self.model.__class__.__name__}")

    def __quantize_layers(self, model):
        # Recursively traverse the model and replace layers in-place
        for name, child in model.named_children():
            # First, apply recursion so that submodules get quantized
            self.__quantize_layers(child)

            if isinstance(child, nn.Conv2d):
                self.nbConvLayers += 1

            if isinstance(child, nn.Linear):
                self.nbLinearLayers += 1

            # Replace nn.Linear layers with QuantizedLinear, if desired
            if isinstance(child, nn.Linear):
                if self.linear_quantizers is not None:
                    if self.nbLinearLayers + self.nbConvLayers == 1:
                        if self.first_layer_quantizers is not None:
                            model._modules[name] = QuantizedLinear(child, self.first_layer_quantizers, True)
                            print("Quantizing first linear layer:", name, "with quantizers:", self.first_layer_quantizers)
                    else :
                        model._modules[name] = QuantizedLinear(child, self.linear_quantizers)
                        print("Quantizing linear layer:", name, "with quantizers:", self.linear_quantizers)
                self.lastName = name
                self.lastLinearLayer = child
                self.lastLinearLayerModule = model
                self.lastConv2dLayer = None
                self.lastConv2dLayerModule = None

            # Replace nn.Conv2d layers with QuantizedConv2d, if desired
            elif isinstance(child, nn.Conv2d):
                if self.conv_quantizers is not None:
                    if self.nbLinearLayers + self.nbConvLayers == 1:
                        if self.first_layer_quantizers is not None:
                            model._modules[name] = QuantizedConv2d(child, self.first_layer_quantizers, True)
                            print("Quantizing first conv layer:", name, "with quantizers:", self.first_layer_quantizers)
                    else :
                        model._modules[name] = QuantizedConv2d(child, self.conv_quantizers)
                        print("Quantizing conv layer:", name, "with quantizers:", self.conv_quantizers)
                self.lastName = name
                self.lastLinearLayer = None
                self.lastLinearLayerModule = None
                self.lastConv2dLayer = child
                self.lastConv2dLayerModule = model
