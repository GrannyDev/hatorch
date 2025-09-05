# from typing import TYPE_CHECKING
import copy
from torch import nn

from hatorch.utils.logger import logger
from .quantized_linear import QuantizedLinear

from .quantized_conv2d import QuantizedConv2d
from .quantization_config import QuantizationConfig


class ModelQuantizer:
    _WRAPPERS = {
        nn.Linear: QuantizedLinear,
        nn.Conv2d: QuantizedConv2d,
    }

    def __init__(
        self,
        model: "Model",
        linear_quant_config: QuantizationConfig | None = None,
        conv_quant_config: QuantizationConfig | None = None,
        first_layer_quant_config: QuantizationConfig | None = None,
        last_layer_quant_config: QuantizationConfig | None = None,
    ):
        self._model = model
        self._linear_quant_config = linear_quant_config
        self._conv_quant_config = conv_quant_config
        self._first_layer_quant_config = first_layer_quant_config
        self._last_layer_quant_config = last_layer_quant_config

        self._layer_count = 0
        self._num_linear_layers = 0
        self._num_conv_layers = 0
        self._last_layer_info = None  # (parent_module, name, original_layer, type)

    # def quantize_model(self):
    #     self._quantize_layers(self._model.model)

    #     if self._last_linear_layer is not None:
    #         if self._last_layer_quant_config is not None:
    #             self._last_linear_layer = QuantizedLinear(
    #                 self._last_linear_layer, self._last_layer_quant_config
    #             )
    #             self._last_linear_layer_module._modules[self._last_name] = (
    #                 self._last_linear_layer
    #             )
    #             logger.info(
    #                 f"Quantized last Linear layer {self._num_linear_layers + self._num_conv_layers} with QuantizedLinear"
    #             )
    #         else:
    #             self._model.model._modules[self._last_name] = (
    #                 self._last_linear_layer
    #             )  # Restore the last Linear layer without quantization
    #             logger.info(
    #                 f"Restored last Linear layer {self._num_linear_layers + self._num_conv_layers} without quantization"
    #             )

    #     if self._last_conv2d_layer is not None:
    #         if self._last_layer_quant_config is not None:
    #             self._last_conv2d_layer = QuantizedConv2d(
    #                 self._last_conv2d_layer, self._last_layer_quant_config
    #             )
    #             self._last_conv2d_layer_module._modules[self._last_name] = (
    #                 self._last_conv2d_layer
    #             )
    #             logger.info(
    #                 f"Quantized last Conv2d layer {self._num_linear_layers + self._num_conv_layers} with QuantizedConv2d"
    #             )
    #         else:
    #             self._model.model._modules[self._last_name] = (
    #                 self._last_conv2d_layer
    #             )  # Restore the last Conv2d layer without quantization
    #             logger.info(
    #                 f"Restored last Conv2d layer {self._num_linear_layers + self._num_conv_layers} without quantization"
    #             )

    #     logger.info(
    #         f"Quantized {self._num_linear_layers} Linear layers and {self._num_conv_layers} Conv2d layers of {self._model.__class__.__name__}"
    #     )

    def quantize_model(self):
        self._quantize_layers(self._model.model)

        if self._last_layer_info:
            parent, name, original, layer_type = self._last_layer_info
            wrapper_cls = self._WRAPPERS[layer_type]
            if self._last_layer_quant_config:
                parent._modules[name] = wrapper_cls(
                    original, copy.deepcopy(self._last_layer_quant_config)
                )
                logger.info(
                    f"Quantized last {layer_type.__name__} layer {self._layer_count} with {wrapper_cls.__name__}"
                )
            else:
                parent._modules[name] = original
                logger.info(
                    f"Restored last {layer_type.__name__} layer {self._layer_count} without quantization"
                )

        logger.info(
            f"Quantized {self._num_linear_layers} Linear layers and {self._num_conv_layers} Conv2d layers of {self._model.__class__.__name__}"
        )

    def _quantize_layers(self, module: nn.Module):
        for name, child in module.named_children():
            self._quantize_layers(child)  # recurse first

            if type(child) in self._WRAPPERS:
                self._layer_count += 1
                cfg = None
                if isinstance(child, nn.Linear):
                    self._num_linear_layers += 1
                    cfg = self._linear_quant_config
                elif isinstance(child, nn.Conv2d):
                    self._num_conv_layers += 1
                    cfg = self._conv_quant_config

                if cfg is not None:
                    # First layer?
                    if self._layer_count == 1 and self._first_layer_quant_config:
                        cfg = copy.deepcopy(self._first_layer_quant_config)
                        module._modules[name] = self._WRAPPERS[type(child)](
                            child, qcfg, is_first_layer=True
                        )
                        logger.info(
                            "Quantizing first %s (layer %d)",
                            type(child).__name__,
                            self._layer_count,
                        )
                    else:
                        qcfg = copy.deepcopy(cfg)
                        module._modules[name] = self._WRAPPERS[type(child)](child, qcfg)
                        logger.info(
                            "Quantizing %s layer %d",
                            type(child).__name__,
                            self._layer_count,
                        )

                # always record as last layer candidate
                self._last_layer_info = (module, name, child, type(child))
