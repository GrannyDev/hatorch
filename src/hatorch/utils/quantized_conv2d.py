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

        self.weight = nn.Parameter(conv_layer.weight.clone(), True)
        if self.bias is not None:
            self.bias = nn.Parameter(conv_layer.bias.clone(), True)

        # optional BN submodule (kept as attribute)
        self.bn_layer = bn_layer
        if self.bn_layer is not None and self.bias is None:
            self.bias = nn.Parameter(torch.zeros(self.out_channels, dtype=self.weight.dtype, device=self.weight.device), True)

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

    def _fuse_batchnorm_forward(self, weight: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
        """
        WARNING: this does not detach
        """
        if self.bn_layer is None:
            return weight, bias

        sigma = torch.sqrt(self.bn_layer.running_var + self.bn_layer.eps)  # shape [C_out]
        gamma_over_sigma = (self.bn_layer.weight / sigma).view(-1, 1, 1, 1)  # [C_out,1,1,1]

        w_fold = weight * gamma_over_sigma
        # folded bias: gamma * (b_conv - running_mean)/sigma + beta
        b_fold = ( (bias - self.bn_layer.running_mean) * (self.bn_layer.weight / sigma) ) + self.bn_layer.bias

        return w_fold, b_fold

    def forward(self, activation: Tensor) -> Tensor:
        """
        Forward does:
          - fold BN into weights/bias (w_fold, b_fold) using running stats (inference-style)
          - apply weight/bias quantizer -> w_q (float, LSQ-style), b_q
          - compute conv_forward = conv(activation, w_q, b_q)   <-- this is the forward value we want
          - build bn_surrogate = bn(pre_act_surrogate) where pre_act_surrogate is chosen from:
                'orig'  -> conv(activation, self.weight, self.bias)
                'quant' -> conv(activation, w_q, b_q)
                'acc'   -> dequantized integer accumulator if you computed it
          - return: conv_forward.detach() + (bn_surrogate - bn_surrogate.detach())
        """

        # (1) activation quant (if used and you want it in integer-forward; if warmup, you may skip)
        if self._activation_quantizer is not None:
            activation = self._activation_quantizer(activation, *self._quant_activations_params.values())

        # (2) fold BN into weights/bias using running stats (no detach here)
        w_fold, b_fold = self._fuse_batchnorm_forward(self.weight, self.bias)

        # (3) quantize folded weights & bias (LSQ returns float-quantized values with STE grads)
        if self._weight_quantizer is not None:
            w_q = self._weight_quantizer(w_fold, *self._quant_weights_params.values())
        else:
            w_q = w_fold

        if self._bias_quantizer is not None and b_fold is not None:
            b_q = self._bias_quantizer(b_fold, *self._quant_biases_params.values())
        else:
            b_q = b_fold

        # (4) conv forward value that we *want* to use at inference (post-fold, post-quant)
        # Use the same activation tensor as used in your inference path (activation_q above)
        conv_forward = F.conv2d(
            activation, w_q, b_q, self.stride, self.padding, self.dilation, self.groups
        )

        # If there's no BN, just use conv_forward (no surrogate needed)
        if self.bn_layer is None:
            out = conv_forward
        else:
            # ---- Build bn surrogate for backward using the quantized pre-activation ----
            # Use the conv_forward (non-detached) as input to BN so gradient flows into w_q/w_fold
            bn_out = self.bn_layer(F.conv2d(
            activation, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        ))

            # ---- STE: forward value = conv_forward, backward flows through bn_out ----
            out = conv_forward.detach() + (bn_out - bn_out.detach())

        # ---- Optional output quantization ----
        if self._output_quantizer is not None:
            out = self._output_quantizer(out, *self._quant_output_params.values())

        return out
