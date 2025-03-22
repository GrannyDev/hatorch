from torch import nn, Tensor
from torch.nn import functional as F

from quantizers import BaseQuantizer


class QuantizedConv2d(nn.Conv2d):
    def __init__(self, conv_layer, weight_quantizer: BaseQuantizer | None = None, bias_quantizer: BaseQuantizer | None = None , activation_quantizer: BaseQuantizer | None = None , output_quantizer: BaseQuantizer | None = None ):
        super(QuantizedConv2d, self).__init__(conv_layer.in_channels, conv_layer.out_channels, conv_layer.kernel_size, conv_layer.stride, conv_layer.padding, conv_layer.dilation, conv_layer.groups, conv_layer.bias is not None, conv_layer.padding_mode)
        self.weight = nn.Parameter(conv_layer.weight.clone(), True)
        if self.bias is not None:
            self.bias = nn.Parameter(conv_layer.bias.clone(), True)

        self.weight_quantizer = weight_quantizer
        self.bias_quantizer = bias_quantizer
        self.activation_quantizer = activation_quantizer
        self.output_quantizer = output_quantizer

        self.quant_weights_params = self.initialize_quantizer_params(weight_quantizer, "weight", "quant_weight")
        self.quant_biases_params = self.initialize_quantizer_params(bias_quantizer, "bias", "quant_bias")
        self.quant_activations_params = self.initialize_quantizer_params(activation_quantizer, "activation",
                                                                         "quant_activation")
        self.quant_output_params = self.initialize_quantizer_params(output_quantizer, "output", "quant_output")

        if self.activation_quantizer is not None:
            self.Qa = self.activation_quantizer.quantizer.apply
        if self.weight_quantizer is not None:
            self.Qw = self.weight_quantizer.quantizer.apply
        if self.bias_quantizer is not None:
            self.Qb = self.bias_quantizer.quantizer.apply
        if self.output_quantizer is not None:
            self.Qo = self.output_quantizer.quantizer.apply


    def initialize_quantizer_params(self, quantizer: BaseQuantizer | None , param_type: str, param_name_prefix: str):
        quant_params_dict = {}
        if quantizer is not None:
            params = quantizer.initialize_params(self.weight, self.bias)
        else:
            return quant_params_dict

        quant_params_dict = params.copy()

        for name, value in quantizer.learnable_params().items():
            param_name = f"{param_name_prefix}_{name}"
            if value:
                self.register_parameter(param_name, nn.Parameter(params[name], requires_grad=True))
                quant_params_dict[name] = getattr(self, param_name)

        return quant_params_dict

    def forward(self, input: Tensor) -> Tensor:
        if self.activation_quantizer is not None:
            input =  self.Qa(input, *self.quant_activations_params.values())

        if self.weight_quantizer is not None:
            weight = self.Qw(self.weight, *self.quant_weights_params.values())
        else:
            weight = self.weight

        if self.bias is not None and self.bias_quantizer is not None:
            bias =  self.Qb(self.bias, *self.quant_biases_params.values())
        else:
            bias = self.bias

        out = F.conv2d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)

        if self.output_quantizer is not None:
            return  self.Qo(out, *self.quant_output_params.values())
        else:
            return out
