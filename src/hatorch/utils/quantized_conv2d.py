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
        is_last_quantized_layer: bool = False,
        preceding_layer: 'QuantizedConv2d' = None,
        bn_layer: nn.BatchNorm2d = None,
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
        self._preceding_layer = preceding_layer
        # print(f"QuantizedConv2d: first_layer={is_first_layer}, first_quantized_layer={is_first_quantized_layer}, last_layer={is_last_layer}, last_quantized_layer={is_last_quantized_layer}")

        self.weight = nn.Parameter(conv_layer.weight.clone(), True)
        if self.bias is not None:
            self.bias = nn.Parameter(conv_layer.bias.clone(), True)

        # Fold conv bias into BN if BN layer is present
        self.bn_layer = bn_layer
        if self.bn_layer is not None:
            with torch.no_grad():
                gamma = self.bn_layer.weight
                running_var = self.bn_layer.running_var
                eps = self.bn_layer.eps
                
                root = torch.sqrt(running_var + eps)
                self.bn_layer.bias.data = self.bn_layer.bias + self.bias * (gamma / root)
            self.register_parameter('bias', None)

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

        self.register_hooks()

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
    def preceding_weight_quantizer_scale(self) -> Tensor | None:
        """Expose the preceding layer's weight quantizer scale parameter."""
        if self._preceding_layer and "scale" in self._preceding_layer._quant_weights_params:
            return self._preceding_layer._quant_weights_params["scale"]
        return None

    @property
    def preceding_activation_quantizer_scale(self) -> Tensor | None:
        """Expose the preceding layer's activation quantizer scale parameter."""
        if self._preceding_layer and "scale" in self._preceding_layer._quant_activations_params:
            return self._preceding_layer._quant_activations_params["scale"]
        return None

    @property
    def activation_quantizer_scale(self) -> Tensor | None:
        """Expose this layer's activation quantizer scale parameter."""
        return self._quant_activations_params.get("scale")

    @property
    def weight_quantizer_scale(self) -> Tensor | None:
        """Expose this layer's weight quantizer scale parameter."""
        return self._quant_weights_params.get("scale")

    def register_hooks(self):
        if "scale" in self._quant_activations_params and "g" in self._quant_activations_params:
            self._quant_activations_params["scale"].register_hook(
                lambda grad: grad * self._quant_activations_params["g"])
        if "scale" in self._quant_weights_params and "g" in self._quant_weights_params:
            self._quant_weights_params["scale"].register_hook(
                lambda grad: grad * self._quant_weights_params["g"])

    def forward(self, activation: Tensor) -> Tensor:
        # No BN: standard quantized convolution
        if self.bn_layer is None:
            activation = self._activation_quantizer(activation, *self._quant_activations_params.values())

            weight = self._weight_quantizer(self.weight, *self._quant_weights_params.values()) if self._weight_quantizer else self.weight

            bias = self.bias
            if self._bias_quantizer and self.bias is not None:
                bias = self._bias_quantizer(self.bias,
                                           self.activation_quantizer_scale * self.weight_quantizer_scale,
                                           *self._quant_biases_params.values())

            out = F.conv2d(activation, weight, bias, self.stride, self.padding, self.dilation, self.groups)
            out *= self.activation_quantizer_scale * self.weight_quantizer_scale

            if self._output_quantizer:
                out = self._output_quantizer(out, *self._quant_output_params.values())
            return out

        # BN path: QAT with batch norm folding
        # Step 1: Scale and quantize input activation
        if self._activation_quantizer:
            m_scale = 1.0 if self._is_first_quantized_layer else (
                self.preceding_activation_quantizer_scale * self.preceding_weight_quantizer_scale
            )
            activation = self._activation_quantizer(activation * m_scale, *self._quant_activations_params.values())

        # Step 2: Compute BN folding constants (detached to prevent gradients through folding algebra)
        running_var = self.bn_layer.running_var
        running_mean_det = self.bn_layer.running_mean.detach()
        gamma = self.bn_layer.weight
        beta_det = self.bn_layer.bias.detach()
        eps = self.bn_layer.eps

        sigma = torch.sqrt(running_var + eps)
        gamma_over_sigma_det = (gamma / sigma).detach().view(1, -1, 1, 1)

        # Step 3: Fold BN into conv parameters
        w_fold = self.weight * gamma_over_sigma_det.view(-1, 1, 1, 1)
        b_fold = beta_det - gamma_over_sigma_det.squeeze() * running_mean_det

        # Step 4: Quantize folded parameters
        w_q = self._weight_quantizer(w_fold, *self._quant_weights_params.values()) if self._weight_quantizer else w_fold

        bias_quantizer_scale = (self.activation_quantizer_scale * self.weight_quantizer_scale
                               if self.activation_quantizer_scale and self.weight_quantizer_scale else None)

        b_q = (self._bias_quantizer(b_fold, bias_quantizer_scale, *self._quant_biases_params.values())
               if self._bias_quantizer else b_fold)

        # Step 5: Convolution with folded&quantized parameters
        conv_forward = F.conv2d(activation, w_q, b_q, self.stride, self.padding, self.dilation, self.groups)

        # Step 6: Algebraically unfold to recover pre-BN conv output
        bn_input = (running_mean_det.view(1, -1, 1, 1) + conv_forward - b_q.view(1, -1, 1, 1)) / gamma_over_sigma_det

        # Step 7: Scale to float domain for BN statistics
        scale_factor_det = bias_quantizer_scale.detach() if bias_quantizer_scale is not None else 1.0
        bn_input_scaled = bn_input * scale_factor_det

        # Step 8: Compute batch statistics and apply BN
        batch_mean = bn_input_scaled.mean(dim=(0, 2, 3))
        batch_var = bn_input_scaled.var(dim=(0, 2, 3), unbiased=False)

        x_norm = (bn_input_scaled - batch_mean.view(1, -1, 1, 1)) / torch.sqrt(batch_var + eps).view(1, -1, 1, 1)
        bn_out_float = x_norm * gamma.view(1, -1, 1, 1) + self.bn_layer.bias.view(1, -1, 1, 1)

        # Step 9: Requantize to integer domain
        bn_out = bn_out_float / scale_factor_det

        # Step 10: Update running statistics
        if self.training:
            with torch.no_grad():
                momentum = self.bn_layer.momentum if self.bn_layer.momentum is not None else 0.1
                self.bn_layer.running_mean.data = self.bn_layer.running_mean.data * (1.0 - momentum) + momentum * batch_mean
                self.bn_layer.running_var.data = self.bn_layer.running_var.data * (1.0 - momentum) + momentum * batch_var.clamp(min=1e-6)

        # Step 11: Surrogate gradient (forward: conv_forward, backward: bn_out)
        out = conv_forward.detach() + (bn_out - bn_out.detach())

        # Step 12: Dequantize if last quantized layer
        if self._is_last_quantized_layer:
            out *= self.activation_quantizer_scale * self.weight_quantizer_scale

        if self._output_quantizer:
            out = self._output_quantizer(out, *self._quant_output_params.values())

        return out

