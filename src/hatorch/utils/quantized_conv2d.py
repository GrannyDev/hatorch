import torch
from torch import nn, Tensor
from torch.nn import functional as F

from hatorch.quantizers import BaseQuantizer
from .quantize_config import QuantizeConfig


class QuantizedConv2d(nn.Conv2d):
    def __init__(
        self,
        conv_layer,
        quantizers_config: QuantizeConfig,
        is_first_layer: bool = False,
        is_first_quantized_layer: bool = False,
        is_last_layer: bool = False,
        is_last_quantized_layer: bool = False
    ):
        super(QuantizedConv2d, self).__init__(
            conv_layer.in_channels,
            conv_layer.out_channels,
            conv_layer.kernel_size,
            conv_layer.stride,
            conv_layer.padding,
            conv_layer.dilation,
            conv_layer.groups,
            conv_layer.bias is not None,
            conv_layer.padding_mode,
        )
        self._is_first_layer = is_first_layer
        self._is_first_quantized_layer = is_first_quantized_layer
        self._is_last_layer = is_last_layer
        self._is_last_quantized_layer = is_last_quantized_layer

        self.weight = nn.Parameter(conv_layer.weight.clone(), True)
        if conv_layer.bias is not None:
            self.bias = nn.Parameter(conv_layer.bias.clone(), True)

        self._quant_weights_params = self._initialize_quantizer_params(
            quantizers_config.weight, "quant_weight"
        )
        self._quant_biases_params = self._initialize_quantizer_params(
            quantizers_config.bias, "quant_bias"
        )
        self._quant_activations_params = self._initialize_quantizer_params(
            quantizers_config.activation, "quant_activation"
        )
        self._quant_output_params = self._initialize_quantizer_params(
            quantizers_config.output, "quant_output"
        )

        self._weight_quantizer = quantizers_config.weight.quantizer.apply if quantizers_config.weight else None
        self._bias_quantizer = quantizers_config.bias.quantizer.apply if quantizers_config.bias else None
        self._activation_quantizer = quantizers_config.activation.quantizer.apply if quantizers_config.activation else None
        self._output_quantizer = quantizers_config.output.quantizer.apply if quantizers_config.output else None


    def _initialize_quantizer_params(
        self, quantizer: BaseQuantizer | None, param_name_prefix: str
    ):
        quant_params_dict = {}
        if quantizer is not None:
            params = quantizer.initialize_params(self.weight, self.bias, self.out_channels, self._is_first_layer)
        else:
            return quant_params_dict

        quant_params_dict = params.copy()

        for name, value in quantizer.learnable_params().items():
            param_name = f"{param_name_prefix}_{name}"
            if value:
                self.register_parameter(
                    param_name, nn.Parameter(params[name], requires_grad=True)
                )
                quant_params_dict[name] = getattr(self, param_name)

        return quant_params_dict

    @property
    def activation_quantizer_scale(self) -> Tensor | None:
        """Expose this layer's activation quantizer scale parameter."""
        return self._quant_activations_params.get("scale")

    @property
    def weight_quantizer_scale(self) -> Tensor | None:
        """Expose this layer's weight quantizer scale parameter."""
        return self._quant_weights_params.get("scale")

    def forward(self, activation: Tensor) -> Tensor:
        if self._activation_quantizer is not None:
            activation = self._activation_quantizer(activation, *self._quant_activations_params.values())

        if self._weight_quantizer:
            weight = self._weight_quantizer(self.weight, *self._quant_weights_params.values()) if self._weight_quantizer else self.weight
        else:
            weight = self.weight

        if self._bias_quantizer and self.bias is not None:
            bias_scale = 1.0
            if self.activation_quantizer_scale is not None:
                bias_scale *= self.activation_quantizer_scale
            if self.weight_quantizer_scale is not None:
                bias_scale *= self.weight_quantizer_scale
            bias = self._bias_quantizer(self.bias, bias_scale, *self._quant_biases_params.values())
        else:
            bias = self.bias

        out = F.conv2d(activation, weight, bias, self.stride, self.padding, self.dilation, self.groups)

        if self._output_quantizer:
            out = self._output_quantizer(out, *self._quant_output_params.values())
        return out

