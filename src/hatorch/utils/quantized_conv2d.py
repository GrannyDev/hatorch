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

        # Store reference to quantizer config objects for calibration
        self._activation_quantizer_config = quantizers_config.activation
        self._weight_quantizer_config = quantizers_config.weight
        self._bias_quantizer_config = quantizers_config.bias
        self._output_quantizer_config = quantizers_config.output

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

        # Store the activation quantizer config reference for calibration
        self._activation_quantizer_config = quantizers_config.activation
        self._weight_quantizer_config = quantizers_config.weight
        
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
        """
        Expose the preceding layer's weight quantizer scale parameter.

        Returns:
            Tensor | None: The preceding layer's weight quantizer scale parameter if a preceding
                         layer exists and has a weight quantizer with a 'scale' parameter,
                         None otherwise (including when this is the first layer).

        Note:
            This property provides access to the scale parameter from the preceding quantized layer.
            For the first layer of the model, this will return None since there's no preceding layer.
            The scale is typically initialized during the first forward pass of the preceding layer.
        """
        if self._is_first_layer or self._preceding_layer is None:
            return None

        if (self._preceding_layer._weight_quantizer is not None and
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
            there's no preceding layer. The scale is typically initialized during the first forward
            pass of the preceding layer.
        """
        if self._is_first_layer or self._preceding_layer is None:
            return None

        if (self._preceding_layer._activation_quantizer is not None and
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
        Expose this layer's activation quantizer scale parameter.

        Returns:
            Tensor | None: This layer's activation quantizer scale parameter if an activation
                          quantizer is configured and has a 'scale' parameter, None otherwise.

        Note:
            This property provides direct access to the scale parameter used by LSQ-based
            activation quantizers of the current layer. The scale is typically initialized
            during the first forward pass and can be modified for testing quantization behavior.
        """
        if self._weight_quantizer is not None and "scale" in self._quant_weights_params:
            return self._quant_weights_params["scale"]
        return None

    def register_hooks(self):
        if self._activation_quantizer is not None and "scale" in self._quant_activations_params and "g" in self._quant_activations_params:
            self._quant_activations_params["scale"].register_hook(
                lambda grad: grad * self._quant_activations_params["g"])
        if self._weight_quantizer is not None and "scale" in self._quant_weights_params and "g" in self._quant_weights_params:
            self._quant_weights_params["scale"].register_hook(lambda grad: grad * self._quant_weights_params["g"])

    def forward(self, activation: Tensor) -> Tensor:
        if self.bn_layer is None:
            scale = 1.0

            if self._activation_quantizer is not None:
                # Filter out layer_id from params (it's metadata, not a quantizer param)
                activation_params = {k: v for k, v in self._quant_activations_params.items() if k != 'layer_id'}
                activation = self._activation_quantizer(activation, *activation_params.values())
                scale *= self.activation_quantizer_scale

            # No batch normalization - quantize weights and bias directly like in QuantizedLinear
            if self._weight_quantizer is not None:
                # Filter out layer_id from params (it's metadata, not a quantizer param)
                weight_params = {k: v for k, v in self._quant_weights_params.items() if k != 'layer_id'}
                weight = self._weight_quantizer(self.weight, *weight_params.values())
                scale *= self.weight_quantizer_scale
            else:
                weight = self.weight

            if self._bias_quantizer is not None and self.bias is not None:
                bias = self._bias_quantizer(self.bias, scale, *self._quant_biases_params.values())
            else:
                bias = self.bias

            out = F.conv2d(activation, weight, bias, self.stride, self.padding, self.dilation, self.groups)
            out *= scale

            if self._output_quantizer is not None:
                out = self._output_quantizer(out, *self._quant_output_params.values())

            return out

        m_scale = 1.0
        if not self._is_first_quantized_layer:
            # dequantize input activation using preceding layer's quantizer scale
            m_scale = self.preceding_activation_quantizer_scale * self.preceding_weight_quantizer_scale
        if self._activation_quantizer is not None:
            # Filter out layer_id from params (it's metadata, not a quantizer param)
            activation_params = {k: v for k, v in self._quant_activations_params.items() if k != 'layer_id'}
            activation = self._activation_quantizer(activation * m_scale, *activation_params.values())

        # compute detached batch norm constants for folding
        sigma = torch.sqrt(self.bn_layer.running_var + self.bn_layer.eps)  # shape [C_out]
        gamma_over_sigma = (self.bn_layer.weight / sigma).view(-1, 1, 1, 1)  # [C_out,1,1,1]

        # detach the constants used for algebraic transforms so fold/unfold make no grad edges into BN params
        gamma_over_sigma_det = gamma_over_sigma.detach()
        running_mean_det = self.bn_layer.running_mean.detach()
        beta_det = self.bn_layer.bias.detach()

        # fold batch norm into weights and bias (note: bias is None if BN is present)
        w_fold = self.weight * gamma_over_sigma_det
        b_fold = ((-running_mean_det.view(-1)) * (self.bn_layer.weight / sigma).detach()) + beta_det

        # quantize the folded weights and bias
        # Filter out layer_id from params (it's metadata, not a quantizer param)
        weight_params = {k: v for k, v in self._quant_weights_params.items() if k != 'layer_id'}
        w_q = self._weight_quantizer(w_fold, *weight_params.values()) if self._weight_quantizer else w_fold
        bias_quantizer_scale = self.activation_quantizer_scale * self.weight_quantizer_scale
        b_q = self._bias_quantizer(b_fold, bias_quantizer_scale, *self._quant_biases_params.values()) if (
            self._bias_quantizer and b_fold is not None) else b_fold

        # unfold weights and bias for surrogate backward, also detached
        w_unfold_q = w_q / gamma_over_sigma_det
        b_unfold_q = (b_q * bias_quantizer_scale.detach() - beta_det) * (sigma / self.bn_layer.weight).detach() + running_mean_det
        b_unfold_q = (b_unfold_q / bias_quantizer_scale.detach()).view(-1)

        # integer forward
        conv_forward = F.conv2d(activation, w_q, b_q, self.stride, self.padding, self.dilation, self.groups)

        # surrogate input to the batch norm layer for backward
        # folding unfolding allows the forward and backward to output the same value
        # it allows to compute batch norm stats on the conv input
        bn_input = F.conv2d(activation, w_unfold_q, b_unfold_q, self.stride, self.padding, self.dilation, self.groups)
        # bn_input_with_bias shape [B, C, H, W] - in integer domain

        # Dequantize for BN computation to get correct statistics (detach scale to not propagate grads through it)
        scale_factor = (self.activation_quantizer_scale * self.weight_quantizer_scale).detach()
        bn_input_scaled = bn_input * scale_factor

        # Compute batch stats on scaled (floating-point) values
        batch_mean = bn_input_scaled.mean(dim=(0, 2, 3))  # shape [C]
        batch_var = bn_input_scaled.var(dim=(0, 2, 3), unbiased=False)  # shape [C]
        eps = self.bn_layer.eps
        gamma = self.bn_layer.weight.view(1, -1, 1, 1)
        beta = self.bn_layer.bias.view(1, -1, 1, 1)

        # Compute batch norm output using batch stats
        denom = torch.sqrt(batch_var + eps).view(1, -1, 1, 1)
        mean = batch_mean.view(1, -1, 1, 1)
        x_norm = (bn_input_scaled - mean) / denom
        bn_out_float = x_norm * gamma + beta

        # Requantize back to integer domain (detach scale to not propagate grads through it)
        bn_out = bn_out_float / scale_factor

        # update running stats
        if self.training:
            with torch.no_grad():
                momentum = self.bn_layer.momentum if self.bn_layer.momentum is not None else 0.1
                self.bn_layer.running_mean.mul_(1.0 - momentum).add_(momentum * batch_mean)
                self.bn_layer.running_var.mul_(1.0 - momentum).add_(momentum * batch_var.clamp(min=1e-6))

        # forward value from conv_forward, backward from bn_out
        out = conv_forward.detach() + (bn_out - bn_out.detach())

        # DEBUG: Compare forward conv with surrogate (scale both to same domain for comparison)
        # if self.training:
        #     with torch.no_grad():
        #         scale_factor = self.activation_quantizer_scale * self.weight_quantizer_scale
        #         conv_forward_scaled = conv_forward * scale_factor
        #         bn_out_scaled = bn_out * scale_factor
        #         diff = (conv_forward_scaled - bn_out_scaled).abs()
        #         max_diff = diff.max().item()
        #         mean_diff = diff.mean().item()
        #
        #         # Also check if it's mainly due to batch vs running stats (expected)
        #         # Compute what folded conv would give with unfolded weights (isolates BN stats difference)
        #         test_conv = F.conv2d(activation, w_unfold_q, b_unfold_q, self.stride, self.padding, self.dilation, self.groups)
        #         test_diff = (test_conv * scale_factor - bn_out_scaled).abs()
        #         test_max = test_diff.max().item()
        #
        #         if max_diff > 1e-3:  # Only print if difference is significant
        #             print(f"[DEBUG] Conv/Surrogate diff - max: {max_diff:.6f}, mean: {mean_diff:.6f} | Unfold test: {test_max:.6f}")


        # Only dequantize if this is the last quantized layer (before final output/classifier)
        if self._is_last_quantized_layer:
            out *= self.activation_quantizer_scale * self.weight_quantizer_scale

        if self._output_quantizer is not None:
            out = self._output_quantizer(out, *self._quant_output_params.values())

        return out
