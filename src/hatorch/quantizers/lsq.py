"""
LSQ (Learned Step Size Quantization) quantizer implementation.

This module provides a clean nn.Module wrapper around the LsqUniformQuantizer
autograd function with proper parameter management and observer-based initialization.
"""
import math
from typing import Optional, Dict, Any, Union
import torch
import torch.nn as nn
from torch import Tensor

from hatorch.quantizers.base import BaseQuantizer
from hatorch.quantizers.autograd.lsq_uniform_quantizer import LsqUniformQuantizer as LsqUniformQuantizerFunction
from hatorch.observers.observers import Observer
from hatorch.layers.quantized_tensor import QuantTensor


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
        observer: Observer for automatic scale initialization (default: None)
        enabled: Whether quantization is enabled (default: True)
        g: Gradient scale factor for LSQ (default: None, auto-computed if auto_compute_g=True)
        auto_compute_g: Whether to auto-compute g from tensor size (default: True)
        is_activation: Whether this quantizer is for activations vs weights (default: False)
                       Used for g computation: activations use num_channels, weights use num_elements
                       Also determines if zero_point is learnable (True) or fixed at 0 (False)
    """
    
    def __init__(
        self,
        bit_width: int = 8,
        signed: bool = True,
        symmetric: bool = True,
        per_channel: bool = False,
        num_channels: Optional[int] = None,
        observer: Optional[Observer] = None,
        enabled: bool = True,
        g: Optional[float] = None,
        auto_compute_g: bool = True,
        is_activation: bool = False,
    ):
        super().__init__(observer=observer, enabled=enabled)

        self.bit_width = bit_width
        self.signed = signed
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.num_channels = num_channels
        self.auto_compute_g = auto_compute_g
        self.is_activation = is_activation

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
    
    def forward(self, x: Union[Tensor, QuantTensor]) -> QuantTensor:
        """
        Apply LSQ quantization to input tensor.
        
        Args:
            x: Input tensor or QuantTensor to quantize
            
        Returns:
            QuantTensor with quantized value and scale information
        """
        # Extract tensor if QuantTensor input
        if isinstance(x, QuantTensor):
            x = x.value
        
        # Auto-compute g on first forward pass if needed
        if not self._g_computed and self.auto_compute_g:
            self.g = self._compute_g_from_tensor(x)
            self._g_computed = True
            # Log the computed g value
            # print(f"Auto-computed g={self.g:.6e} for tensor shape {x.shape}")
        
        # Initialize scale and zero point on first forward pass if no observer (LSQ+ weights initialization)
        if not self._scale_initialized and self.observer is None and not self.calibration_mode:
            with torch.no_grad():
                # LSQ+ initialization: mean ± 3*std
                mean = x.mean()
                std = x.std()
                init_scale = max(abs(mean - 3 * std), abs(mean + 3 * std)) / (2 ** ((math.floor(math.log2(self.qp - self.qn + 1))) - 1))
                init_scale = max(init_scale, 1e-8)  # Ensure not too small
                self.scale.data.fill_(float(init_scale))
                self._scale_initialized.fill_(True)

                # if not self.symmetric:
                #     # Initialize zero point to mean for asymmetric quantization
                #     self.zero_point.data.fill_(float(mean))

        if not self.enabled:
            # Return as QuantTensor with identity quantization
            return QuantTensor(
                value=x,
                scale=torch.tensor(1.0, device=x.device, dtype=x.dtype),
                zero_point=self.zero_point.detach().clone() if self.per_channel else self.zero_point.detach(),
                bit_width=None,
                signed=self.signed,
            )
        
        # In calibration mode, observe statistics instead of quantizing
        if self.calibration_mode:
            self.observe_tensor(x)
            return QuantTensor(
                value=x,
                scale=torch.tensor(1.0, device=x.device, dtype=x.dtype),
                zero_point=self.zero_point.detach().clone() if self.per_channel else self.zero_point.detach(),
                bit_width=self.bit_width,
                signed=self.signed,
            )
        
        # Apply quantization
        if self.per_channel:
            quant_value = self._forward_per_channel(x)
        else:
            quant_value = self._forward_per_tensor(x)
        
        # Return as QuantTensor with scale information
        return QuantTensor(
            value=quant_value,
            scale=self.scale.detach().clone() if self.per_channel else self.scale.detach(),
            zero_point=self.zero_point.detach().clone() if self.per_channel else self.zero_point.detach(),
            bit_width=self.bit_width,
            signed=self.signed,
        )
    
    def _forward_per_tensor(self, x: Tensor) -> Tensor:
        """Apply per-tensor quantization using the autograd function."""
        return LsqUniformQuantizerFunction.apply(
            x, self.scale, self.zero_point, self.qn, self.qp, self.g
        )
    
    def _forward_per_channel(self, x: Tensor) -> Tensor:
        """
        Apply per-channel quantization.
        
        Assumes first dimension is the channel dimension.
        """
        raise NotImplementedError
    
    def _initialize_from_qparams(self, qparams: Dict[str, Any]) -> None:
        """
        Initialize scale and zero_point from observer statistics.
        
        The scale is initialized based on the range [min_val, max_val] to utilize
        the full quantization range. For asymmetric quantization, zero_point is 
        initialized to the mean value.
        
        Args:
            qparams: Dictionary containing 'min_val', 'max_val', and optionally 'mean'
        """
        with torch.no_grad():
            min_val = qparams['min_val']
            max_val = qparams['max_val']
            
            if self.symmetric:
                # Symmetric: use max absolute value
                scale = max(abs(min_val), abs(max_val)) / max(abs(self.qp), abs(self.qn))
            else:
                # Asymmetric: use full range
                scale = (max_val - min_val) / (self.qp - self.qn)

            # Ensure scale is not too small
            if isinstance(scale, Tensor):
                scale = torch.clamp(scale, min=1e-8)
            else:
                scale = max(scale, 1e-8)
            
            # Handle per-channel vs per-tensor
            if self.per_channel:
                if isinstance(scale, Tensor) and scale.numel() == self.num_channels:
                    self.scale.data.copy_(scale.to(self.scale.device))
                else:
                    # Broadcast scalar to all channels
                    self.scale.data.fill_(float(scale))
            else:
                self.scale.data.copy_(scale.detach().clone().to(dtype=self.scale.dtype, device=self.scale.device))

            # Initialize zero_point for asymmetric quantization
            if not self.symmetric:
                mean_val = qparams['mean']

                if self.per_channel:
                    if isinstance(mean_val, Tensor) and mean_val.numel() == self.num_channels:
                        self.zero_point.data.copy_(mean_val.to(self.zero_point.device))
                    else:
                        self.zero_point.data.fill_(float(mean_val))
                else:
                    if isinstance(mean_val, Tensor):
                        self.zero_point.data.copy_(mean_val.detach().clone().to(dtype=self.zero_point.dtype, device=self.zero_point.device))
                    else:
                        self.zero_point.data.fill_(float(mean_val))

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

