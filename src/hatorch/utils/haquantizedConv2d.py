from torch import nn, Tensor
from torch.nn import functional as F

from autograd import HaLsqUniformOutQuantizer
from hatorch.quantizers import BaseQuantizer
from hatorch.utils.quantizeConfig import QuantizeConfig

class HaQuantizedConv2d(nn.Conv2d):
    def __init__(self, conv_layer, quantizers_config: QuantizeConfig, is_first_layer: bool = False):
        super(HaQuantizedConv2d, self).__init__(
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
        self.is_first_layer = is_first_layer
        self.weight = nn.Parameter(conv_layer.weight.clone(), True)
        if self.bias is not None:
            self.bias = nn.Parameter(conv_layer.bias.clone(), True)

        self.quant_weights_params = self.initialize_quantizer_params(
            quantizers_config.weight, "quant_weight"
        )
        self.quant_biases_params = self.initialize_quantizer_params(
            quantizers_config.bias, "quant_bias"
        )
        self.quant_activations_params = self.initialize_quantizer_params(
            quantizers_config.activation, "quant_activation"
        )

        self.Qw = (
            quantizers_config.weight.quantizer.apply
            if quantizers_config.weight is not None
            else None
        )
        self.Qb = (
            quantizers_config.bias.quantizer.apply
            if quantizers_config.bias is not None
            else None
        )
        self.Qa = (
            quantizers_config.activation.quantizer.apply
            if quantizers_config.activation is not None
            else None
        )
        self.Qo = (
            HaLsqUniformOutQuantizer.apply
        )

    def initialize_quantizer_params(
        self, quantizer: BaseQuantizer | None, param_name_prefix: str
    ):
        quant_params_dict = {}
        if quantizer is not None:
            params = quantizer.initialize_params(self.weight, self.bias, self.out_channels, self.is_first_layer)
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

    def qweight(self) -> Tensor:
        return self.Qw(self.weight, *self.quant_weights_params.values())

    def qbias(self) -> Tensor:
        return self.Qb(self.bias, *self.quant_biases_params.values())

    def forward(self, activation: Tensor) -> Tensor:
        weight_values = dict(self.quant_weights_params)  # Convert to a dictionary
        activation_values = dict(self.quant_activations_params)  # Convert to a dictionary

        if self.Qw is not None:
            weight = self.qweight()
        else:
            weight = self.weight

        if self.Qb is not None and self.bias_quantizer is not None:
            bias = self.qbias()
        else:
            bias = self.bias

        if self.Qa is not None:
            activation = self.Qa(activation, *activation_values.values())

        out = F.conv2d(
            activation, weight, bias, self.stride, self.padding, self.dilation, self.groups
        )

        out_values = []
        out_values.append(weight_values["scale"])
        out_values.append(activation_values["scale"])
        out_values.append(activation_values["qn"])
        out_values.append(activation_values["qp"])

        return self.Qo(out, bias, *out_values)
