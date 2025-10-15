from torch import nn, Tensor
from torch.nn import functional as F

from hatorch.quantizers import BaseQuantizer
from .quantize_config import QuantizeConfig


class QuantizedLinear(nn.Linear):
    def __init__(self, linear_layer, quantizers_config: QuantizeConfig, 
                 is_first_layer: bool = False, 
                 is_first_quantized_layer: bool = False,
                 is_last_layer: bool = False, 
                 is_last_quantized_layer: bool = False):
        super(QuantizedLinear, self).__init__(
            linear_layer.in_features,
            linear_layer.out_features,
            linear_layer.bias is not None,
        )
        self._is_first_layer = is_first_layer
        self._is_first_quantized_layer = is_first_quantized_layer
        self._is_last_layer = is_last_layer
        self._is_last_quantized_layer = is_last_quantized_layer
         #print(f"QuantizedLinear: first_layer={is_first_layer}, first_quantized_layer={is_first_quantized_layer}, last_layer={is_last_layer}, last_quantized_layer={is_last_quantized_layer}")

        # Store reference to quantizer config objects for calibration
        self._activation_quantizer_config = quantizers_config.activation
        self._weight_quantizer_config = quantizers_config.weight
        self._bias_quantizer_config = quantizers_config.bias
        self._output_quantizer_config = quantizers_config.output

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

        # Register calibrator as a submodule if we're in calibration mode
        if (quantizers_config.activation is not None and 
            hasattr(quantizers_config.activation, '_is_calibrating') and
            quantizers_config.activation._is_calibrating and
            'layer_id' in self._quant_activations_params):
            layer_id = self._quant_activations_params['layer_id']
            calibrator = quantizers_config.activation.get_calibrator(layer_id)
            self.add_module(f'_activation_calibrator', calibrator)
        
        # Register weight calibrator as a submodule if we're in calibration mode
        if (quantizers_config.weight is not None and 
            hasattr(quantizers_config.weight, '_is_calibrating') and
            quantizers_config.weight._is_calibrating and
            'layer_id' in self._quant_weights_params):
            layer_id = self._quant_weights_params['layer_id']
            calibrator = quantizers_config.weight.get_calibrator(layer_id)
            self.add_module(f'_weight_calibrator', calibrator)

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
        
        # For activation quantizer during calibration, use the calibrator; otherwise use the quantizer class
        if quantizers_config.activation is not None:
            if (hasattr(quantizers_config.activation, '_is_calibrating') and 
                quantizers_config.activation._is_calibrating and
                'layer_id' in self._quant_activations_params):
                # During calibration: use the layer-specific calibrator
                layer_id = self._quant_activations_params['layer_id']
                self._activation_quantizer = quantizers_config.activation.get_calibrator(layer_id)
            else:
                # After calibration: use the quantizer class
                self._activation_quantizer = quantizers_config.activation.quantizer.apply
        else:
            self._activation_quantizer = None
        
        # For weight quantizer during calibration, use the calibrator; otherwise use the quantizer class
        if quantizers_config.weight is not None:
            if (hasattr(quantizers_config.weight, '_is_calibrating') and 
                quantizers_config.weight._is_calibrating and
                'layer_id' in self._quant_weights_params):
                # During calibration: use the layer-specific calibrator
                layer_id = self._quant_weights_params['layer_id']
                self._weight_quantizer = quantizers_config.weight.get_calibrator(layer_id)
            else:
                # After calibration: use the quantizer class
                self._weight_quantizer = quantizers_config.weight.quantizer.apply
        else:
            self._weight_quantizer = None
        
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

    def _quantized_weight(self) -> Tensor:
        # Filter out layer_id from params (it's metadata, not a quantizer param)
        weight_params = {k: v for k, v in self._quant_weights_params.items() if k != 'layer_id'}
        return self._weight_quantizer(self.weight, *weight_params.values())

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
            # Filter out layer_id from params (it's metadata, not a quantizer param)
            activation_params = {k: v for k, v in self._quant_activations_params.items() if k != 'layer_id'}
            activation = self._activation_quantizer(activation, *activation_params.values())

        out = F.linear(activation, weight, bias)

        if self._output_quantizer is not None:
            return self._output_quantizer(out, *self._quant_output_params.values())
        else:
            return out
