from typing import TYPE_CHECKING
from torch import nn

from .logger import logger
from .quantized_linear import QuantizedLinear
from .quantized_conv2d import QuantizedConv2d
from .quantize_config import QuantizeConfig

if TYPE_CHECKING:
    from ..models import Model


class ModelQuantizer:
    def __init__(
            self,
            model : 'Model',
            linear_quantizers: QuantizeConfig | None = None,
            conv_quantizers: QuantizeConfig | None = None,
            first_layer_quantizers: QuantizeConfig | None = None,
            last_layer_quantizers: QuantizeConfig | None = None
    ):
        self._model = model
        self._linear_quantizers = linear_quantizers
        self._conv_quantizers = conv_quantizers
        self._first_layer_quantizers = first_layer_quantizers
        self._last_layer_quantizers = last_layer_quantizers
        self._num_linear_layers = 0
        self._num_conv_layers = 0
        self._last_conv2d_layer = None
        self._last_conv2d_layer_module = None
        self._last_linear_layer = None
        self._last_linear_layer_module = None
        self._last_name = None

    def quantize_model(self):
        self._quantize_layers(self._model.model)

        if self._last_linear_layer is not None:
            if self._last_layer_quantizers is not None:
                self._last_linear_layer = QuantizedLinear(self._last_linear_layer, self._last_layer_quantizers)
                self._last_linear_layer_module._modules[self._last_name] = self._last_linear_layer
                logger.info(f"Quantized last Linear layer {self._num_linear_layers + self._num_conv_layers} with QuantizedLinear")
            else:
                self._model.model._modules[self._last_name] = self._last_linear_layer # Restore the last Linear layer without quantization
                logger.info(f"Restored last Linear layer {self._num_linear_layers + self._num_conv_layers} without quantization")

        if self._last_conv2d_layer is not None:
            if self._last_layer_quantizers is not None:
                self._last_conv2d_layer = QuantizedConv2d(self._last_conv2d_layer, self._last_layer_quantizers)
                self._last_conv2d_layer_module._modules[self._last_name] = self._last_conv2d_layer
                logger.info(f"Quantized last Conv2d layer {self._num_linear_layers + self._num_conv_layers} with QuantizedConv2d")
            else:
                self._model.model._modules[self._last_name] = self._last_conv2d_layer # Restore the last Conv2d layer without quantization
                logger.info(f"Restored last Conv2d layer {self._num_linear_layers + self._num_conv_layers} without quantization")

        logger.info(f"Quantized {self._num_linear_layers} Linear layers and {self._num_conv_layers} Conv2d layers of {self._model.__class__.__name__}")

    def _quantize_layers(self, model):
        # Recursively traverse the model and replace layers in-place
        module_list = list(model.named_children())
        
        for i, (name, child) in enumerate(module_list):
            # First, apply recursion so that submodules get quantized
            self._quantize_layers(child)

            if isinstance(child, nn.Conv2d):
                self._num_conv_layers += 1

            if isinstance(child, nn.Linear):
                self._num_linear_layers += 1

            # Replace nn.Linear layers with QuantizedLinear, if desired
            if isinstance(child, nn.Linear):
                if self._linear_quantizers is not None:
                    if self._num_linear_layers + self._num_conv_layers == 1:
                        if self._first_layer_quantizers is not None:
                            model._modules[name] = QuantizedLinear(child, self._first_layer_quantizers, True)
                            logger.info(f"Quantizing first linear layer (number {self._num_linear_layers + self._num_conv_layers}) with QuantizedLinear")
                    else :
                        model._modules[name] = QuantizedLinear(child, self._linear_quantizers)
                        logger.info(f"Quantizing linear layer {self._num_linear_layers + self._num_conv_layers} with QuantizedLinear")
                self._last_name = name
                self._last_linear_layer = child
                self._last_linear_layer_module = model
                self._last_conv2d_layer = None
                self._last_conv2d_layer_module = None

            # Replace nn.Conv2d layers with QuantizedConv2d, if desired
            elif isinstance(child, nn.Conv2d):
                # Look for BatchNorm2d layer immediately following this Conv2d
                bn_layer = None
                bn_name = None
                if i + 1 < len(module_list):
                    next_name, next_child = module_list[i + 1]
                    if isinstance(next_child, nn.BatchNorm2d):
                        bn_layer = next_child
                        bn_name = next_name
                        logger.info(f"Found BatchNorm2d layer '{bn_name}' following Conv2d layer '{name}' - will fuse")
                
                if self._conv_quantizers is not None:
                    if self._num_linear_layers + self._num_conv_layers == 1:
                        if self._first_layer_quantizers is not None:
                            model._modules[name] = QuantizedConv2d(child, self._first_layer_quantizers, True, bn_layer)
                            logger.info(f"Quantizing first conv layer (number {self._num_linear_layers + self._num_conv_layers}) with QuantizedConv2d")
                    else :
                        model._modules[name] = QuantizedConv2d(child, self._conv_quantizers, False, bn_layer)
                        logger.info(f"Quantizing conv layer {self._num_linear_layers + self._num_conv_layers} with QuantizedConv2d")
                
                # Replace the BatchNorm2d with Identity if found
                if bn_layer is not None:
                    model._modules[bn_name] = nn.Identity()
                    logger.info(f"Replaced BatchNorm2d layer '{bn_name}' with Identity layer (fused into preceding Conv2d)")
                
                self._last_name = name
                self._last_linear_layer = None
                self._last_linear_layer_module = None
                self._last_conv2d_layer = child
                self._last_conv2d_layer_module = model
