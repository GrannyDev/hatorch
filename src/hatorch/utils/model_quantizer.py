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
        # Track preceding quantized layers for layer chaining
        self._preceding_quantized_layer = None
        self._quantized_layers = []  # Keep track of all quantized layers

    def quantize_model(self):
        self._quantize_layers(self._model.model)

        if self._last_linear_layer is not None:
            if self._last_layer_quantizers is not None:
                # Get the preceding layer (last quantized layer)
                preceding_layer = self._quantized_layers[-1] if self._quantized_layers else None
                is_first = len(self._quantized_layers) == 0
                
                quantized_linear = QuantizedLinear(
                    self._last_linear_layer, 
                    self._last_layer_quantizers, 
                    is_first_layer=is_first,
                    is_last_layer=True,
                    preceding_layer=preceding_layer
                )
                self._last_linear_layer_module._modules[self._last_name] = quantized_linear
                self._quantized_layers.append(quantized_linear)
                logger.info(f"Quantized last Linear layer {self._num_linear_layers + self._num_conv_layers} with QuantizedLinear (is_first={is_first}, is_last=True)")
            else:
                self._model.model._modules[self._last_name] = self._last_linear_layer # Restore the last Linear layer without quantization
                logger.info(f"Restored last Linear layer {self._num_linear_layers + self._num_conv_layers} without quantization")

        if self._last_conv2d_layer is not None:
            if self._last_layer_quantizers is not None:
                # Get the preceding layer (last quantized layer)
                preceding_layer = self._quantized_layers[-1] if self._quantized_layers else None
                is_first = len(self._quantized_layers) == 0
                
                quantized_conv = QuantizedConv2d(
                    self._last_conv2d_layer, 
                    self._last_layer_quantizers,
                    is_first_layer=is_first,
                    is_last_layer=True,
                    preceding_layer=preceding_layer,
                    bn_layer=None  # TODO: Handle BN layer if needed
                )
                self._last_conv2d_layer_module._modules[self._last_name] = quantized_conv
                self._quantized_layers.append(quantized_conv)
                logger.info(f"Quantized last Conv2d layer {self._num_linear_layers + self._num_conv_layers} with QuantizedConv2d (is_first={is_first}, is_last=True)")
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
                    total_quantized_layers = len(self._quantized_layers)
                    is_first = total_quantized_layers == 0
                    preceding_layer = self._quantized_layers[-1] if self._quantized_layers else None
                    
                    if is_first and self._first_layer_quantizers is not None:
                        quantized_linear = QuantizedLinear(
                            child, 
                            self._first_layer_quantizers, 
                            is_first_layer=True,
                            is_last_layer=False,  # Will be updated later if this is actually the last
                            preceding_layer=None
                        )
                        logger.info(f"Quantizing first linear layer (number {total_quantized_layers + 1}) with QuantizedLinear")
                    else:
                        quantized_linear = QuantizedLinear(
                            child, 
                            self._linear_quantizers,
                            is_first_layer=False,
                            is_last_layer=False,  # Will be updated later if this is actually the last
                            preceding_layer=preceding_layer
                        )
                        logger.info(f"Quantizing linear layer {total_quantized_layers + 1} with QuantizedLinear")
                    
                    model._modules[name] = quantized_linear
                    self._quantized_layers.append(quantized_linear)
                    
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
                    total_quantized_layers = len(self._quantized_layers)
                    is_first = total_quantized_layers == 0
                    preceding_layer = self._quantized_layers[-1] if self._quantized_layers else None
                    
                    if is_first and self._first_layer_quantizers is not None:
                        quantized_conv = QuantizedConv2d(
                            child, 
                            self._first_layer_quantizers,
                            is_first_layer=True,
                            is_last_layer=False,  # Will be updated later if this is actually the last
                            preceding_layer=None,
                            bn_layer=None
                        )
                        logger.info(f"Quantizing first conv layer (number {total_quantized_layers + 1}) with QuantizedConv2d")
                    else:
                        quantized_conv = QuantizedConv2d(
                            child, 
                            self._conv_quantizers,
                            is_first_layer=False,
                            is_last_layer=False,  # Will be updated later if this is actually the last
                            preceding_layer=preceding_layer,
                            bn_layer=None
                        )
                        logger.info(f"Quantizing conv layer {total_quantized_layers + 1} with QuantizedConv2d")
                    
                    model._modules[name] = quantized_conv
                    self._quantized_layers.append(quantized_conv)
                
                # Replace the BatchNorm2d with Identity if found
                if bn_layer is not None:
                    #model._modules[bn_name] = nn.Identity()
                    logger.info(f"Replaced BatchNorm2d layer '{bn_name}' with Identity layer (fused into preceding Conv2d)")
                
                self._last_name = name
                self._last_linear_layer = None
                self._last_linear_layer_module = None
                self._last_conv2d_layer = child
                self._last_conv2d_layer_module = model
