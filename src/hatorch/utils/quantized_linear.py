from torch import nn, Tensor
from torch.nn import functional as F

from hatorch.quantizers import BaseQuantizer
from .quantize_config import QuantizeConfig


class QuantizedLinear(nn.Linear):
    def __init__(
        self, linear_layer, quantizers_config: QuantizeConfig,
         is_first_layer: bool = False,
         is_first_quantized_layer: bool = False,
         is_last_layer: bool = False,
         is_last_quantized_layer: bool = False
    ):
        super(QuantizedLinear, self).__init__(
            linear_layer.in_features,
            linear_layer.out_features,
            linear_layer.bias is not None,
        )
        self._is_first_layer = is_first_layer
        self._is_first_quantized_layer = is_first_quantized_layer
        self._is_last_layer = is_last_layer
        self._is_last_quantized_layer = is_last_quantized_layer

        self.weight = nn.Parameter(
            linear_layer.weight.clone(), True
        )  # Weights are learnable
        if linear_layer.bias is not None:
            self.bias = nn.Parameter(linear_layer.bias.clone(), True)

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

        self._weight_quantizer = (
            quantizers_config.weight.quantizer.apply
            if quantizers_config.weight is not None
            else None
        )
        self._bias_quantizer = (
            quantizers_config.bias.quantizer.apply
            if quantizers_config.bias is not None
            else None
        )
        self._activation_quantizer = (
            quantizers_config.activation.quantizer.apply
            if quantizers_config.activation is not None
            else None
        )
        self._output_quantizer = (
            quantizers_config.output.quantizer.apply
            if quantizers_config.output is not None
            else None
        )

    def _initialize_quantizer_params(
        self, quantizer: BaseQuantizer | None, param_name_prefix: str
    ):
        quant_params_dict = {}
        if quantizer is not None:
            params = quantizer.initialize_params(self.weight, self.bias, self.out_features, self._is_first_layer)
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

        out = F.linear(activation, weight, bias)

        if self._output_quantizer:
            out = self._output_quantizer(out, *self._quant_output_params.values())
        return out
