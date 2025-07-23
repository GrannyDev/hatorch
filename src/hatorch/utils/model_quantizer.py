from torch import nn

from .logger import logger
from .quantized_linear import QuantizedLinear
from .quantized_conv2d import QuantizedConv2d
from .quantize_config import QuantizeConfig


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
                logger.info(f"Quantized last Linear layer {self.nbLinearLayers + self.nbConvLayers} with QuantizedLinear")
            else:
                self.model.model._modules[self.lastName] = self.lastLinearLayer # Restore the last Linear layer without quantization
                logger.info(f"Restored last Linear layer {self.nbLinearLayers + self.nbConvLayers} without quantization")

        if self.lastConv2dLayer is not None:
            if self.last_layer_quantizers is not None:
                self.lastConv2dLayer = QuantizedConv2d(self.lastConv2dLayer, self.last_layer_quantizers)
                self.lastConv2dLayerModule._modules[self.lastName] = self.lastConv2dLayer
                logger.info(f"Quantized last Conv2d layer {self.nbLinearLayers + self.nbConvLayers} with QuantizedConv2d")
            else:
                self.model.model._modules[self.lastName] = self.lastConv2dLayer # Restore the last Conv2d layer without quantization
                logger.info(f"Restored last Conv2d layer {self.nbLinearLayers + self.nbConvLayers} without quantization")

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
                            logger.info(f"Quantizing first linear layer (number {self.nbLinearLayers + self.nbConvLayers}) with QuantizedLinear")
                    else :
                        model._modules[name] = QuantizedLinear(child, self.linear_quantizers)
                        logger.info(f"Quantizing linear layer {self.nbLinearLayers + self.nbConvLayers} with QuantizedLinear")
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
                            logger.info(f"Quantizing first conv layer (number {self.nbLinearLayers + self.nbConvLayers}) with QuantizedConv2d")
                    else :
                        model._modules[name] = QuantizedConv2d(child, self.conv_quantizers)
                        logger.info(f"Quantizing conv layer {self.nbLinearLayers + self.nbConvLayers} with QuantizedConv2d")
                self.lastName = name
                self.lastLinearLayer = None
                self.lastLinearLayerModule = None
                self.lastConv2dLayer = child
                self.lastConv2dLayerModule = model
