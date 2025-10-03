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
        is_last_layer: bool = False,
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
        self._is_last_layer = is_last_layer
        self._preceding_layer = preceding_layer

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

    @property
    def is_last_layer(self) -> bool:
        """
        Check if this is the last quantized layer in the model.

        Returns:
            bool: True if this is the last quantized layer (conv or linear), False otherwise.

        Note:
            This property can be used to apply different quantization strategies or 
            post-processing operations specifically for the final quantized layer.
        """
        return self._is_last_layer

    def register_hooks(self):
        if self._activation_quantizer is not None and "scale" in self._quant_activations_params and "g" in self._quant_activations_params:
            self._quant_activations_params["scale"].register_hook(lambda grad: grad * self._quant_activations_params["g"])
        if self._weight_quantizer is not None and "scale" in self._quant_weights_params and "g" in self._quant_weights_params:
            self._quant_weights_params["scale"].register_hook(lambda grad: grad * self._quant_weights_params["g"])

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

            out = F.conv2d(activation, weight, None, self.stride, self.padding, self.dilation, self.groups)
            out *= self.activation_quantizer_scale * self.weight_quantizer_scale
            if bias is not None:
                out += bias.view(1, -1, 1, 1)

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
        b_fold = ((self.bias - running_mean_det.view(-1)) * (self.bn_layer.weight / sigma).detach()) + beta_det.view(-1)
        # (make sure shapes are correct; b_fold is [C_out])

        # --- quantize folded (LSQ returns float-quantized w_q with STE grads) ---
        w_q = self._weight_quantizer(w_fold, *self._quant_weights_params.values()) if self._weight_quantizer else w_fold
        b_q = self._bias_quantizer(b_fold, *self._quant_biases_params.values()) if (
                self._bias_quantizer and b_fold is not None) else b_fold

        # --- inference-sim forward conv (this is the value you want to use in forward) ---
        conv_forward = F.conv2d(activation, w_q, None, self.stride, self.padding, self.dilation, self.groups)
        conv_forward *= self.activation_quantizer_scale * self.weight_quantizer_scale
        conv_forward += b_q.view(1, -1, 1, 1)  # add bias if present

        # --- build BN surrogate for backward: invert fold on the quantized folded tensors ---
        w_unfold_q = w_q / gamma_over_sigma_det  # division uses detached constants (no grads into BN params)
        # invert bias: b = ((b_fold - beta) / (gamma/sigma)) + running_mean
        b_unfold_q = ((b_q - beta_det.view(-1)) / gamma_over_sigma_det.view(-1)) + running_mean_det
        b_unfold_q = b_unfold_q.view(-1)  # conv bias shape

        # --- compute bn_out using running stats (BN eval) so it's algebraically consistent
        # Use functional batch_norm with training=False so BN uses running stats but still produces grads to weight/bias.
        conv_out = F.conv2d(activation, w_unfold_q, None, self.stride, self.padding, self.dilation, self.groups)
        conv_out *= self.activation_quantizer_scale * self.weight_quantizer_scale
        conv_out += b_unfold_q.view(1, -1, 1, 1)  # add bias if present
        bn_out = self.bn_layer(conv_out)

        # STE-style: forward uses conv_forward, backward from bn_out
        out = conv_forward.detach() + (bn_out - bn_out.detach())

        # ---- Optional output quantization ----
        if self._output_quantizer is not None:
            out = self._output_quantizer(out, *self._quant_output_params.values())

        return out
