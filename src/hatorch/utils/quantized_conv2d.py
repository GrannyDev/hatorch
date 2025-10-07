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
        self._preceding_layer = None
        #print(f"QuantizedConv2d: first_layer={is_first_layer}, first_quantized_layer={is_first_quantized_layer}, last_layer={is_last_layer}, last_quantized_layer={is_last_quantized_layer}")

        self.weight = nn.Parameter(conv_layer.weight.clone(), True)
        if self.bias is not None:
            self.bias = nn.Parameter(conv_layer.bias.clone(), True)

        # optional BN submodule (kept as attribute)
        self.bn_layer = bn_layer
        if self.bn_layer is not None:
            with torch.no_grad():
                # ensure same device/dtype
                device = self.bn_layer.weight.device
                dtype = self.bn_layer.weight.dtype

                conv_bias = self.bias.detach().to(device=device, dtype=dtype)
                gamma = self.bn_layer.weight.detach().to(device=device, dtype=dtype)
                running_var = self.bn_layer.running_var.to(device=device, dtype=dtype)
                eps = self.bn_layer.eps

                root = torch.sqrt(running_var + eps)  # shape [C_out]
                # new beta = beta + bias * gamma / sqrt(running_var + eps)
                new_beta = (self.bn_layer.bias.detach().to(device=device, dtype=dtype)
                            + conv_bias * (gamma / root))
                # inplace update bn bias
                self.bn_layer.bias.copy_(new_beta)
            # remove conv bias from parameters (bias is folded)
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

    def forward(self, activation: Tensor) -> Tensor:
        if self._activation_quantizer is not None:
            activation = self._activation_quantizer(activation, *self._quant_activations_params.values())

        if self.bn_layer is None:
            # No batch normalization - quantize weights and bias directly like in QuantizedLinear
            if self._weight_quantizer is not None:
                weight = self._weight_quantizer(self.weight, *self._quant_weights_params.values())
            else:
                weight = self.weight

            if self._bias_quantizer is not None and self.bias is not None:
                bias = self._bias_quantizer(self.bias, *self._quant_biases_params.values())
            else:
                bias = self.bias

            out = F.conv2d(activation, weight, bias, self.stride, self.padding, self.dilation, self.groups)

            if self._output_quantizer is not None:
                out = self._output_quantizer(out, *self._quant_output_params.values())

            return out

        # --- compute detached BN constants used for algebraic fold/unfold ---
        sigma = torch.sqrt(self.bn_layer.running_var + self.bn_layer.eps)  # shape [C_out]
        gamma_over_sigma = (self.bn_layer.weight / sigma).view(-1, 1, 1, 1)  # [C_out,1,1,1]

        # detach the constants used for algebraic transforms so fold/unfold make no grad edges into BN params
        gamma_over_sigma_det = gamma_over_sigma.detach()
        running_mean_det = self.bn_layer.running_mean.detach()
        beta_det = self.bn_layer.bias.detach()

        # --- fold using detached constants (pure algebra w.r.t conv weights) ---
        w_fold = self.weight * gamma_over_sigma_det
        b_fold = ((-running_mean_det.view(-1)) * (self.bn_layer.weight / sigma).detach()) + beta_det
        # (make sure shapes are correct; b_fold is [C_out])

        # --- quantize folded (LSQ returns float-quantized w_q with STE grads) ---
        w_q = self._weight_quantizer(w_fold, *self._quant_weights_params.values()) if self._weight_quantizer else w_fold
        b_q = self._bias_quantizer(b_fold, *self._quant_biases_params.values()) if (
            self._bias_quantizer and b_fold is not None) else b_fold

        w_unfold_q = w_q / gamma_over_sigma_det  # division uses detached constants (no grads into BN params)
        # invert bias: b = ((b_fold - beta) / (gamma/sigma)) + running_mean
        b_unfold_q = (b_q - beta_det) * (sigma / self.bn_layer.weight).detach() + running_mean_det
        b_unfold_q = b_unfold_q.view(-1)  # conv bias shape

        # 1) forward conv (folded) used as STE forward
        conv_forward = F.conv2d(activation, w_q, b_q, self.stride, self.padding, self.dilation, self.groups)

        # 2) bn_input: the tensor BatchNorm would see for the surrogate (unfolded conv)
        bn_input = F.conv2d(activation, w_unfold_q, b_unfold_q, self.stride, self.padding, self.dilation, self.groups)
        # bn_input shape [B, C, H, W]

        # 1) compute batch stats ONCE on the chosen tensor (here: bn_input)
        batch_mean = bn_input.mean(dim=(0, 2, 3))  # shape [C]
        batch_var = bn_input.var(dim=(0, 2, 3), unbiased=False)  # shape [C]
        eps = self.bn_layer.eps
        gamma = self.bn_layer.weight.view(1, -1, 1, 1)
        beta = self.bn_layer.bias.view(1, -1, 1, 1)

        # 2) compute bn_out using those batch stats (this is the forward that autograd will differentiate)
        denom = torch.sqrt(batch_var + eps).view(1, -1, 1, 1)
        mean = batch_mean.view(1, -1, 1, 1)
        x_norm = (bn_input - mean) / denom
        bn_out = x_norm * gamma + beta

        # 3) update running buffers deterministically from the SAME stats (no grad)
        if self.training:
            with torch.no_grad():
                momentum = self.bn_layer.momentum if self.bn_layer.momentum is not None else 0.1
                bm = batch_mean.to(self.bn_layer.running_mean.device, dtype=self.bn_layer.running_mean.dtype)
                bv = batch_var.to(self.bn_layer.running_var.device, dtype=self.bn_layer.running_var.dtype)
                self.bn_layer.running_mean.mul_(1.0 - momentum).add_(momentum * bm)
                self.bn_layer.running_var.mul_(1.0 - momentum).add_(momentum * bv.clamp(min=1e-6))

        # 6) STE combine: forward value from conv_forward, backward from bn_out
        out = conv_forward.detach() + (bn_out - bn_out.detach())

        # ---- Optional output quantization ----
        if self._output_quantizer is not None:
            out = self._output_quantizer(out, *self._quant_output_params.values())

        return out
