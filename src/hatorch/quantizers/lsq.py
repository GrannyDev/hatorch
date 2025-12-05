"""
LSQ (Learned Step Size Quantization) quantizer implementation.

This module provides a clean nn.Module wrapper around the LsqUniformQuantizer
autograd function with proper parameter management and observer-based initialization.
"""
import math
from bdb import effective
from typing import Optional, Dict, Any, Union
from enum import Enum
import torch
import torch.nn as nn
from torch import Tensor
from typing_extensions import override

from hatorch.quantizers.base import BaseQuantizer
from hatorch.quantizers.autograd.lsq_uniform_quantizer import LsqUniformQuantizer as LsqUniformQuantizerFunction
from hatorch.layers.quantized_tensor import QuantTensor
from hatorch.quantizers.autograd.lsq_step_driven_quantizer import LsqStepDrivenQuantizer


class ScaleApproximation(Enum):
    """Scale approximation methods for hardware-efficient quantization."""
    NONE = "none"  # No approximation, use exact floating-point scale
    POWER_OF_TWO = "power_of_two"  # Round to nearest power of 2 (bit shift)
    FIXED_POINT = "fixed_point"  # Fixed-point approximation (multiply + shift)


class PowerOfTwoRound(torch.autograd.Function):
    """Round to nearest power of 2 in forward, pass through gradients in backward."""
    
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        # Round to nearest power of 2: 2^round(log2(|x|))
        # Clamp to avoid log2(0) or negative values
        x_safe = torch.clamp(torch.abs(x), min=1e-8)
        return torch.pow(2.0, torch.round(torch.log2(x_safe)))
    
    @staticmethod
    def backward(ctx, grad_output):
        # Straight-through estimator: pass gradients unchanged
        return grad_output


class FixedPointRound(torch.autograd.Function):
    """Fixed-point approximation: multiply by 2^n, round, divide by 2^n in forward."""
    
    @staticmethod
    def forward(ctx, x: Tensor, n_bits: int) -> Tensor:
        # Approximate scale as: round(scale * 2^n) / 2^n
        # This allows hardware implementation as: (input * M) >> n
        # where M = round(scale * 2^n) is a fixed integer
        multiplier = 2.0 ** n_bits
        # Clamp to prevent zero after rounding (which would cause division by zero)
        rounded = torch.round(x * multiplier)
        # Ensure at least 1 after rounding (prevents zero scales)
        rounded = torch.clamp(rounded, min=1.0)
        return rounded / multiplier
    
    @staticmethod
    def backward(ctx, grad_output):
        # Straight-through estimator: pass gradients unchanged
        return grad_output, None


class LsqQuantizer(BaseQuantizer):
    """
    Learned Step Size Quantization (LSQ) quantizer.
    
    LSQ learns the quantization step size (scale) during training through gradient descent.
    The quantization formula is: q(x) = scale * round(clip((x - zero_point)/scale, qn, qp)) + zero_point
    
    Supports both per-tensor and per-channel quantization.
    Zero point is learnable for activations but fixed to 0 for weights.
    
    Args:
        bit_width: Number of bits for quantization (e.g., 8 for int8)
        signed: Whether to use signed quantization (default: True)
        symmetric: Whether to use symmetric quantization around zero (default: True)
        per_channel: Whether to use per-channel quantization (default: False)
        num_channels: Number of channels for per-channel quantization (required if per_channel=True)
        enabled: Whether quantization is enabled (default: True)
        g: Gradient scale factor for LSQ (default: None, auto-computed if auto_compute_g=True)
        auto_compute_g: Whether to auto-compute g from tensor size (default: True)
        is_activation: Whether this quantizer is for activations vs weights (default: False)
                       Used for g computation: activations use num_channels, weights use num_elements
                       Also determines if zero_point is learnable (True) or fixed at 0 (False)
    """
    
    def __init__(
        self,
        is_activation: bool = False,
        symmetric: bool = True,
        per_channel: bool = False,
        num_channels: Optional[int] = None,
        bit_width: int | Tensor = 8,
        signed: bool = True,
        enabled: bool = True,
        g: Optional[float] = None,
        auto_compute_g: bool = True,
        scale_approximation: ScaleApproximation = ScaleApproximation.NONE,
        fixed_point_bits: int = 8,
    ):
        super().__init__(
            is_activation=is_activation,
            symmetric=symmetric,
            per_channel=per_channel,
            num_channels=num_channels,
            enabled=enabled
        )

        self.bit_width = bit_width
        self.signed = signed
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.num_channels = num_channels
        self.auto_compute_g = auto_compute_g
        self.is_activation = is_activation
        self.scale_approximation = scale_approximation
        self.fixed_point_bits = fixed_point_bits

        if is_activation and per_channel:
            raise ValueError("Per-channel quantization is not supported for activations in LSQ.")

        # g will be computed automatically if auto_compute_g=True and g=None
        if g is not None:
            self.g = g
            self._g_computed = True
        elif not auto_compute_g:
            self.g = 1.0
            self._g_computed = True
        else:
            self.g = 1.0  # Temporary, will be computed on first forward
            self._g_computed = False
        
        # Validate per-channel configuration
        if per_channel and num_channels is None:
            raise ValueError("num_channels must be specified when per_channel=True")
        
        # Calculate quantization range [qn, qp]
        self.is_non_uniform_bitwidth = isinstance(bit_width, Tensor)
        if self.is_non_uniform_bitwidth:
            self.qn = bit_width.min()
            self.qp = bit_width.max()
        else:
            if signed:
                self.qn = -(2 ** (bit_width - 1))
                self.qp = 2 ** (bit_width - 1) - 1
            else:
                self.qn = 0
                self.qp = 2 ** bit_width - 1
        
        # Learnable scale parameter(s)
        if per_channel:
            self.scale = nn.Parameter(torch.ones(num_channels))
        else:
            self.scale = nn.Parameter(torch.tensor(1.0))
        
        # Zero point: learnable for activations, fixed at 0 for weights
        if not symmetric:
            # Learnable zero point for activations
            if per_channel:
                self.zero_point = nn.Parameter(torch.zeros(num_channels))
            else:
                self.zero_point = nn.Parameter(torch.tensor(0.0))
        else:
            # Fixed zero point for weights (no gradients)
            if per_channel:
                self.register_buffer('zero_point', torch.zeros(num_channels))
            else:
                self.register_buffer('zero_point', torch.tensor(0.0))
        
        # Register buffer to track initialization
        self.register_buffer('_scale_initialized', torch.tensor(False, dtype=torch.bool))

    @override
    def calibration_mode_(self, mode: bool = True) -> 'LsqQuantizer':
        """
        Set calibration mode.
        
        For activation quantizers in calibration mode:
        - Unfreezes scale and zero_point to allow learning (minimize ||x_r - x||_F^2)
        
        When exiting calibration mode:
        - Refreezes scale and zero_point for activation quantizers
        
        Note: Assumes all parameters are frozen before entering calibration mode.
        Weight quantizers remain frozen throughout.
        
        Args:
            mode: Whether to enable calibration mode
            
        Returns:
            Self for method chaining
        """
        # Call parent class method to set the flag
        super().calibration_mode_(mode)
        
        # Only unfreeze/refreeze activation quantizer parameters
        if self.is_activation:
            if mode:
                # Entering calibration: unfreeze to allow learning
                self.scale.requires_grad_(True)
                if isinstance(self.zero_point, nn.Parameter):
                    self.zero_point.requires_grad_(True)
            else:
                # Exiting calibration: freeze again
                self.scale.requires_grad_(False)
                if isinstance(self.zero_point, nn.Parameter):
                    self.zero_point.requires_grad_(False)
        return self
    
    def _compute_g_from_tensor(self, x: Tensor) -> float:
        """
        Compute gradient scale factor g according to LSQ paper.
        
        For weights: g = 1.0 / sqrt(num_elements * Qp)
        For activations: g = 1.0 / sqrt(num_channels * Qp)
        
        Args:
            x: Input tensor
            
        Returns:
            Computed g value
        """
        import math
        
        if self.is_activation:
            # Activation quantization - use number of channels
            # For activations with shape [B, C, H, W], use C
            # NOTE: Activation quantizer sees INPUT to layer, so this is the
            # number of input channels to the layer being quantized
            if x.ndim == 4:  # [B, C, H, W]
                n = x.shape[1]  # Channel dimension
            elif x.ndim == 2:  # [B, features] for linear layers
                n = x.shape[1]  # Feature dimension
            else:
                n = x.numel()  # Fallback
        else:
            # Weight quantization - use total number of elements
            n = x.numel()
        
        g = 1.0 / math.sqrt(n * self.qp)
        return g

    def scale_zp_initializer(self, mean_v: Tensor, std_v: Tensor, max_v: Tensor, min_v: Tensor):
        with torch.no_grad():
            if not self.is_activation:
                init_scale = torch.max(abs(mean_v - 3 * std_v), abs(mean_v + 3 * std_v)) / (
                        2 ** ((math.floor(math.log2(self.qp - self.qn + 1))) - 1))
                init_scale = torch.max(init_scale, torch.tensor(1e-8))  # Ensure not too small
            else:
                if self.per_channel:
                    init_scale = torch.full((self.num_channels, ), (max_v - min_v) / (self.qp - self.qn))
                    if not self.symmetric:
                        init_zp = torch.full((self.num_channels, ), (min_v - self.qn * init_scale))
                        self.zero_point.copy_(init_zp.to(self.zero_point.device))
                else:
                    init_scale = (max_v - min_v) / (self.qp - self.qn)
                    if not self.symmetric:
                        init_zp = (min_v - self.qn * init_scale)
                        self.zero_point.copy_(init_zp.to(self.zero_point.device))
            self.scale.data.copy_(init_scale.to(self.scale.device))
            self._scale_initialized.fill_(True)

            # add back hooks for gradients normalization
            # only useful is the dequantization is not done in the quantizer
            # a bit hacky but works
            did_scale_required_grad = self.scale.requires_grad
            self.scale.requires_grad_(True)
            self.scale.register_hook(lambda grad: grad * self.g)
            self.scale.requires_grad_(did_scale_required_grad)
            if not self.symmetric and self.is_activation:
                did_zero_point_required_grad = self.zero_point.requires_grad
                self.zero_point.requires_grad_(True)
                self.zero_point.register_hook(lambda grad: grad * self.g)
                self.zero_point.requires_grad_(did_zero_point_required_grad)

    def forward(self, x: Tensor, in_scale: Optional[Tensor] = None) -> QuantTensor:
        """
        Apply LSQ quantization to input tensor.
        
        Args:
            x: Input tensor or QuantTensor to quantize
            in_scale: Optional input scale for quantization
            
        Returns:
            QuantTensor with quantized value and scale information
        """
        if not self.enabled:
            # Return as QuantTensor with identity quantization
            return QuantTensor(
                value=x,
                scale=torch.tensor(1.0, device=x.device, dtype=x.dtype),
                zero_point=self.zero_point.detach().clone() if self.per_channel else self.zero_point.detach(),
                bit_width=None,
                signed=self.signed,
            )

        effective_scale = self.scale
        effective_zero_point = self.zero_point
        fused_scales = False
        if in_scale is not None:
            if self._scale_initialized:
                fused_scales = True
                # Scale fusion: divide scales (keep 1D for proper gradient flow)
                effective_scale = self.scale / in_scale.view(-1)
                if not self.symmetric:
                    # Adjust zero point accordingly to avoid wrong scale in the quantizer
                    effective_zero_point = (self.zero_point / self.scale.view(-1)).detach()
            else:
                # Pre-scale input before quantization (reshape for broadcasting)
                if in_scale.numel() > 1:
                    if x.ndim == 4:  # Conv: [B, C, H, W]
                        in_scale = in_scale.view(1, -1, 1, 1)
                    elif x.ndim == 2:  # Linear: [B, features]
                        in_scale = in_scale.view(1, -1)
                x = x * in_scale
        
        # Apply scale approximation if enabled (only after scale initialization)
        if self._scale_initialized and self.scale_approximation != ScaleApproximation.NONE:
            if self.scale_approximation == ScaleApproximation.POWER_OF_TWO:
                effective_scale = PowerOfTwoRound.apply(effective_scale)
            elif self.scale_approximation == ScaleApproximation.FIXED_POINT:
                effective_scale = FixedPointRound.apply(effective_scale, self.fixed_point_bits)

        # Auto-compute g on first forward pass if needed
        if not self._g_computed and self.auto_compute_g:
            self.g = self._compute_g_from_tensor(x)
            self._g_computed = True
            # Log the computed g value
            # print(f"Auto-computed g={self.g:.6e} for tensor shape {x.shape}")
        
        # Initialize scale and zero point on first forward pass if no observer (LSQ+ weights initialization)
        if not self._scale_initialized:
            if self.per_channel:
                # Compute stats per channel (assumes channel dim=0)
                mean_v = x.mean(dim=list(range(1, x.ndim)), keepdim=False)
                std_v = x.std(dim=list(range(1, x.ndim)), keepdim=False)
                max_v = x.amax(dim=list(range(1, x.ndim)), keepdim=False)
                min_v = x.amin(dim=list(range(1, x.ndim)), keepdim=False)
            else:
                mean_v = x.mean()
                std_v = x.std()
                max_v = x.max()
                min_v = x.min()
            self.scale_zp_initializer(mean_v, std_v, max_v, min_v)

        # Apply quantization (works for both calibration and normal training/inference)
        # In calibration mode, activation quantizers have requires_grad=True on scale/zero_point
        # so gradients flow to minimize ||x_r - x||_F^2, while weight quantizers remain frozen
        if self.is_non_uniform_bitwidth:
            quant_value = LsqStepDrivenQuantizer.apply(x, effective_scale, effective_zero_point, self.bit_width, self.qn, self.qp)
        else:
            quant_value = LsqUniformQuantizerFunction.apply(
                x,
                effective_scale,
                effective_zero_point,
                self.qn,
                self.qp,
                fused_scales,
                self.fixed_point_bits if self.scale_approximation == ScaleApproximation.FIXED_POINT and fused_scales and in_scale.numel() > 1 else None
            )
        # Return as QuantTensor with scale information
        return QuantTensor(
            value=quant_value,
            scale=self.scale,
            zero_point=self.zero_point,
            bit_width=None,
            signed=self.signed,
        )

    
    def _initialize_from_qparams(self, qparams: Dict[str, Any]) -> NotImplementedError:
        """
        Initialize scale and zero_point from observer statistics.
        
        The scale is initialized based on the range [min_val, max_val] to utilize
        the full quantization range. For asymmetric quantization, zero_point is 
        initialized to the mean value.
        
        Args:
            qparams: Dictionary containing 'min_val', 'max_val', and optionally 'mean'
        """
        return NotImplementedError("LSQ+ doesn't use observer-based initialization.")

    def extra_repr(self) -> str:
        """Return string representation of quantizer parameters."""
        s = (f"bit_width={self.bit_width}, signed={self.signed}, "
             f"symmetric={self.symmetric}, per_channel={self.per_channel}")
        
        if self.per_channel:
            s += f", num_channels={self.num_channels}"
        
        s += f", qn={self.qn}, qp={self.qp}"
        
        if self.per_channel:
            # Show scale statistics for per-channel
            if self.scale.numel() > 1:
                s += f", scale=[min={self.scale.min().item():.6f}, max={self.scale.max().item():.6f}, mean={self.scale.mean().item():.6f}]"
            else:
                s += f", scale={self.scale.item():.6f}"
        else:
            s += f", scale={self.scale.item():.6f}"
        
        # Show zero_point information
        if self.per_channel:
            if self.zero_point.numel() > 1:
                s += f", zero_point=[min={self.zero_point.min().item():.6f}, max={self.zero_point.max().item():.6f}]"
            else:
                s += f", zero_point={self.zero_point.item():.6f}"
        else:
            s += f", zero_point={self.zero_point.item():.6f}"
        
        s += f", g={self.g}, learnable_zp={not self.symmetric}, enabled={self.enabled}"
        
        return s

