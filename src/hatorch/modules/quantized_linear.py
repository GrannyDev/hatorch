from torch import nn, Tensor
from torch.nn import functional as F

from hatorch.quantizers import BaseQuantizer
from .quantization_config import QuantizationConfig
from .quantization_mode import QuantizationMode
from .execution_phase import ExecutionPhase


class QuantizedLinear(nn.Linear):
    def __init__(
        self,
        linear_layer,
        quantization_config: QuantizationConfig,
        is_first_layer: bool = False,
        quantization_mode: QuantizationMode = QuantizationMode.ENABLED,
        exec_phase: ExecutionPhase = ExecutionPhase.TRAINING,
    ):
        # Constructor from nn.Linear
        super().__init__(
            linear_layer.in_features,
            linear_layer.out_features,
            linear_layer.bias is not None,
        )

        # Copy original parameters
        self.weight = nn.Parameter(linear_layer.weight.clone(), True)
        if self.bias is not None:
            self.bias = nn.Parameter(linear_layer.bias.clone(), True)

        self.quantization_config = quantization_config
        self.quantization_mode = quantization_mode

        # Add parameters for quantization to nn.Module
        self._quant_weights_params = self._initialize_quantizer_params(
            quantization_config.weight, "quant_weight"
        )
        self._quant_biases_params = self._initialize_quantizer_params(
            quantization_config.bias, "quant_bias"
        )
        self._quant_activations_params = self._initialize_quantizer_params(
            quantization_config.activation, "quant_activation"
        )
        self._quant_output_params = self._initialize_quantizer_params(
            quantization_config.output, "quant_output"
        )

        # Add quantizers
        self._weight_quantizer = (
            quantization_config.weight.quantizer.apply
            if quantization_config.weight is not None
            else None
        )
        self._bias_quantizer = (
            quantization_config.bias.quantizer.apply
            if quantization_config.bias is not None
            else None
        )
        self._activation_quantizer = (
            quantization_config.activation.quantizer.apply
            if quantization_config.activation is not None
            else None
        )
        self._output_quantizer = (
            quantization_config.output.quantizer.apply
            if quantization_config.output is not None
            else None
        )

        # TODO: additional info, a bit ugly
        self._is_first_layer = is_first_layer

    def set_execution_phase(self, execution_phase: ExecutionPhase):
        self.execution_phase = execution_phase
        if execution_phase == ExecutionPhase.TRAINING:
            self.train()
        elif execution_phase in (ExecutionPhase.CALIBRATION, ExecutionPhase.INFERENCE):
            self.eval()


    def set_quantization_mode(self, quantization_mode: QuantizationMode):
        self.quantization_mode = quantization_mode
        logger.info("Model quantization mode set to %s", quantization_mode.name)

        def set_quantization_mode_aux(module):
            if hasattr(module, "set_quantization_mode"):
                module.set_quantization_mode(quantization_mode)

        # apply recursively
        self.model.apply(set_quantization_mode_aux)

    # def set_quantization_mode(self, quantization_mode: QuantizationMode):
    #     self.quantization_mode = quantization_mode


    def _initialize_quantizer_params(
        self, quantizer: BaseQuantizer | None, param_name_prefix: str
    ):
        quant_params_dict = {}
        if quantizer is not None:
            params = quantizer.initialize_params(
                self.weight, self.bias, self.out_features, self._is_first_layer
            )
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
        return self._weight_quantizer(self.weight, *self._quant_weights_params.values())

    def _quantized_bias(self) -> Tensor:
        return self._bias_quantizer(self.bias, *self._quant_biases_params.values())

    def forward(self, input: Tensor) -> Tensor:
        if self.quantization_mode == QuantizationMode.DISABLED:
            return F.linear(input, self.weight, self.bias)

        if self._weight_quantizer is not None:
            weight = self._quantized_weight()
        else:
            weight = self.weight

        if self._bias_quantizer is not None:
            bias = self._quantized_bias()
        else:
            bias = self.bias

        if self._activation_quantizer is not None:
            activation = self._activation_quantizer(
                input, *self._quant_activations_params.values()
            )

        out = F.linear(input, weight, bias)

        if self._output_quantizer is not None:
            return self._output_quantizer(out, *self._quant_output_params.values())
        else:
            return out
