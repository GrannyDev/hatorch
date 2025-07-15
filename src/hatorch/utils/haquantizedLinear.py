from torch import nn, Tensor
from torch.nn import functional as F

from autograd import HaLsqUniformOutQuantizer
from hatorch.quantizers import BaseQuantizer
from hatorch.utils.quantizeConfig import QuantizeConfig


class HaQuantizedLinear(nn.Linear):
    def __init__(self, linear_layer, quantizers_config: QuantizeConfig, is_first_layer: bool = False):
        super(HaQuantizedLinear, self).__init__(
            linear_layer.in_features,
            linear_layer.out_features,
            linear_layer.bias is not None,
        )
        self.is_first_layer = is_first_layer
        self.weight = nn.Parameter(
            linear_layer.weight.clone(), True
        )  # Weights are learnable
        if self.bias is not None:
            self.bias = nn.Parameter(
                linear_layer.bias.clone(), True
            )  # Bias is learnable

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
            params = quantizer.initialize_params(self.weight, self.bias, self.out_features, self.is_first_layer)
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
        # grab the dicts themselves, not just their .values() views
        weight_values = self.quant_weights_params
        activation_values = self.quant_activations_params

        if self.Qw is not None:
            weight = self.qweight()
        else:
            weight = self.weight

        if self.Qb is not None and self.bias_quantizer is not None:
            bias = self.qbias()
        else:
            bias = self.bias

        if self.Qa is not None:
            # now pass in the scale, zero‐point, etc. via **activation_values
            activation = self.Qa(activation, *activation_values.values())

        out = F.linear(activation, weight, bias)

        out_values = []
        out_values.append(weight_values["scale"])
        out_values.append(activation_values["scale"])
        out_values.append(activation_values["qn"])
        out_values.append(activation_values["qp"])

        return self.Qo(out, bias, *out_values)
