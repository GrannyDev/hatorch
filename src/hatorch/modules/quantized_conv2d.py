from torch import nn, Tensor
from torch.nn import functional as F

from hatorch.quantizers import BaseQuantizer
from .quantization_config import QuantizationConfig
from .quantization_mode import QuantizationMode
from .execution_phase import ExecutionPhase


class QuantizedConv2d(nn.Conv2d):
    def __init__(
        self,
        conv_layer,
        quantization_config: QuantizationConfig,
        is_first_layer: bool = False,
        quantization_mode: QuantizationMode = QuantizationMode.ENABLED,
        execution_phase: ExecutionPhase = ExecutionPhase.TRAINING,
    ):
        super().__init__(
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

        # Copy original parameters
        self.weight = nn.Parameter(conv_layer.weight.clone(), True)
        if self.bias is not None:
            self.bias = nn.Parameter(conv_layer.bias.clone(), True)

        # Metadata & config
        self._is_first_layer = is_first_layer
        self.quantization_config = quantization_config
        self.set_quantization_mode(quantization_mode)
        self.set_execution_phase(execution_phase)

        # Save base quantizers
        self._weight_base_quantizer = quantization_config.weight
        self._bias_base_quantizer = quantization_config.bias
        self._activation_base_quantizer = quantization_config.activation
        self._output_base_quantizer = quantization_config.output

        # Save and initialize quantizer parameters to current instance
        self._quant_weights_params = self._init_quantizer_params(
            quantization_config.weight, "quant_weight"
        )
        self._quant_biases_params = self._init_quantizer_params(
            quantization_config.bias, "quant_bias"
        )
        self._quant_activations_params = self._init_quantizer_params(
            quantization_config.activation, "quant_activation"
        )
        self._quant_output_params = self._init_quantizer_params(
            quantization_config.output, "quant_output"
        )

        # Add quantization functions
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

    # TODO: REFACTOR with QuantizedLinear
    def set_execution_phase(self, execution_phase: ExecutionPhase):
        self.execution_phase = execution_phase

        if execution_phase == ExecutionPhase.TRAINING:
            self.training = True
        else:
            self.training = False

    def set_quantization_mode(self, quantization_mode: QuantizationMode):
        self.quantization_mode = quantization_mode

    def _init_quantizer_params(
        self, quantizer: BaseQuantizer | None, param_name_prefix: str
    ):
        quant_params_dict = {}
        if quantizer is not None:
            params = quantizer.initialize_params(
                self.weight, self.bias, self.out_channels, self._is_first_layer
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

    def _observe(self, activation: Tensor):
        base_quantizers = [
            self._weight_base_quantizer,
            self._bias_base_quantizer,
            self._output_base_quantizer,
            self._activation_base_quantizer,
        ]
        for base in base_quantizers:
            if base is not None:
                base.observe(activation, None)

    def calibrate(self):
        base_quantizers = [
            self._weight_base_quantizer,
            self._bias_base_quantizer,
            self._output_base_quantizer,
            self._activation_base_quantizer,
        ]
        for base in base_quantizers:
            if base is not None:
                base.calibrate()

    def forward(self, activation: Tensor) -> Tensor:
        if self.quantization_mode == QuantizationMode.DISABLED:
            if self.execution_phase == ExecutionPhase.OBSERVATION:
                self._observe(activation)
            return F.conv2d(
                activation,
                self.weight,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )

        if self._activation_quantizer is not None:
            activation = self._activation_quantizer(
                activation, *self._quant_activations_params.values()
            )

        # Observe after activation quantization
        if self.execution_phase == ExecutionPhase.OBSERVATION:
            self._observe(activation)

        if self._weight_quantizer is not None:
            weight = self._quantized_weight()
        else:
            weight = self.weight

        if self._bias_quantizer is not None and self._bias_quantizer is not None:
            bias = self._quantized_bias()
        else:
            bias = self.bias

        out = F.conv2d(
            activation,
            weight,
            bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

        if self._output_quantizer is not None:
            return self._output_quantizer(out, *self._quant_output_params.values())
        else:
            return out
