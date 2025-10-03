from torch import nn, Tensor
from torch.nn import functional as F

from hatorch.quantizers import BaseQuantizer
from .quantize_config import QuantizeConfig


class QuantizedLinear(nn.Linear):
    def __init__(self, linear_layer, quantizers_config: QuantizeConfig, is_first_layer: bool = False, is_last_layer: bool = False, preceding_layer=None):
        super(QuantizedLinear, self).__init__(
            linear_layer.in_features,
            linear_layer.out_features,
            linear_layer.bias is not None,
        )
        self._is_first_layer = is_first_layer
        self._is_last_layer = is_last_layer
        self._preceding_layer = preceding_layer
        self.weight = nn.Parameter(
            linear_layer.weight.clone(), True
        )  # Weights are learnable
        if self.bias is not None:
            self.bias = nn.Parameter(
                linear_layer.bias.clone(), True
            )  # Bias is learnable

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
    def preceding_weight_quantizer_scale(self) -> Tensor | None:
        """
        Expose the preceding layer's weight quantizer scale parameter.

        Returns:
            Tensor | None: The preceding layer's weight quantizer scale parameter if a preceding
                         layer exists and has a weight quantizer with a 'scale' parameter, 
                         None otherwise (including when this is the first layer).

        Note:
            This property provides access to the scale parameter from the preceding quantized layer.
            For the first layer of the model, this will return None since there's no preceding layer.
        """
        if self._is_first_layer or self._preceding_layer is None:
            return None
        
        if (hasattr(self._preceding_layer, '_weight_quantizer') and 
            self._preceding_layer._weight_quantizer is not None and 
            hasattr(self._preceding_layer, '_quant_weights_params') and
            "scale" in self._preceding_layer._quant_weights_params):
            return self._preceding_layer._quant_weights_params["scale"]
        return None

    @property
    def preceding_activation_quantizer_scale(self) -> Tensor | None:
        """
        Expose the preceding layer's activation quantizer scale parameter.

        Returns:
            Tensor | None: The preceding layer's activation quantizer scale parameter if a preceding
                          layer exists and has an activation quantizer with a 'scale' parameter,
                          None otherwise (including when this is the first layer).

        Note:
            This property provides access to the scale parameter from the preceding quantized layer's
            activation quantizer. For the first layer of the model, this will return None since 
            there's no preceding layer.
        """
        if self._is_first_layer or self._preceding_layer is None:
            return None
            
        if (hasattr(self._preceding_layer, '_activation_quantizer') and 
            self._preceding_layer._activation_quantizer is not None and 
            hasattr(self._preceding_layer, '_quant_activations_params') and
            "scale" in self._preceding_layer._quant_activations_params):
            return self._preceding_layer._quant_activations_params["scale"]
        return None

    @property
    def activation_quantizer_scale(self) -> Tensor | None:
        """
        Expose this layer's activation quantizer scale parameter.

        Returns:
            Tensor | None: This layer's activation quantizer scale parameter if an activation
                          quantizer is configured and has a 'scale' parameter, None otherwise.

        Note:
            This property provides direct access to the scale parameter used by LSQ-based
            activation quantizers of the current layer. The scale is typically initialized
            during the first forward pass and can be modified for testing quantization behavior.
        """
        if self._activation_quantizer is not None and "scale" in self._quant_activations_params:
            return self._quant_activations_params["scale"]
        return None

    @property
    def weight_quantizer_scale(self) -> Tensor | None:
        """
        Expose this layer's weight quantizer scale parameter.

        Returns:
            Tensor | None: This layer's weight quantizer scale parameter if a weight
                          quantizer is configured and has a 'scale' parameter, None otherwise.

        Note:
            This property provides direct access to the scale parameter used by LSQ-based
            weight quantizers of the current layer. The scale is typically initialized
            during the first forward pass and can be modified for testing quantization behavior.
        """
        if self._weight_quantizer is not None and "scale" in self._quant_weights_params:
            return self._quant_weights_params["scale"]
        return None

    @property
    def is_last_layer(self) -> bool:
        """
        Check if this is the last quantized layer in the model.

        Returns:
            bool: True if this is the last quantized layer (conv or linear), False otherwise.

        Note:
            This property can be used to apply different quantization strategies or 
            post-processing operations specifically for the final quantized layer.
        """
        return self._is_last_layer

    def _quantized_weight(self) -> Tensor:
        return self._weight_quantizer(self.weight, *self._quant_weights_params.values())

    def _quantized_bias(self) -> Tensor:
        return self._bias_quantizer(self.bias, *self._quant_biases_params.values())

    def forward(self, activation: Tensor) -> Tensor:
        if self._weight_quantizer is not None:
            weight = self._quantized_weight()
        else:
            weight = self.weight

        if self._bias_quantizer is not None and self._bias_quantizer is not None:
            bias = self._quantized_bias()
        else:
            bias = self.bias

        if self._activation_quantizer is not None:
            activation = self._activation_quantizer(activation, *self._quant_activations_params.values())

        out = F.linear(activation, weight, bias)

        if self._output_quantizer is not None:
            return self._output_quantizer(out, *self._quant_output_params.values())
        else:
            return out
