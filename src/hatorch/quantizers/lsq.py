"""
LSQ (Learned Step Size Quantization) quantizer implementation.

This module provides a clean nn.Module wrapper around the LsqUniformQuantizer
autograd function with proper parameter management and observer-based initialization.
"""
import math
from typing import Optional, Dict, Any
import torch
import torch.nn as nn
from torch import Tensor
from typing_extensions import override

from hatorch.quantizers.base import BaseQuantizer
from hatorch.quantizers.autograd.lsq_uniform_quantizer import LsqUniformQuantizer
from hatorch.quantizers.scale_approximation import ScaleApproximation
from hatorch.layers.quantized_tensor import QuantTensor
from hatorch.quantizers.autograd.lsq_step_driven_quantizer import LsqStepDrivenQuantizer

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
        auto_determine_weights: Optional[int] = None,
        auto_determine_weights_min: Optional[int] = None,
        auto_determine_weights_max: Optional[int] = None,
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
        self.auto_determine_weights = auto_determine_weights
        self.auto_determine_weights_min = auto_determine_weights_min
        self.auto_determine_weights_max = auto_determine_weights_max

        if is_activation and per_channel:
            raise ValueError("Per-channel quantization is not supported for activations in LSQ.")
        if self.auto_determine_weights is not None:
            if self.is_activation:
                raise ValueError("auto_determine_weights is only supported for weight quantizers.")
            if not isinstance(self.auto_determine_weights, int) or self.auto_determine_weights < 1:
                raise ValueError("auto_determine_weights must be a positive integer.")
            if (self.auto_determine_weights_min is None) != (self.auto_determine_weights_max is None):
                raise ValueError(
                    "auto_determine_weights_min and auto_determine_weights_max must be both set or both None."
                )
            if (
                self.auto_determine_weights_min is not None
                and self.auto_determine_weights_max is not None
                and self.auto_determine_weights_min >= self.auto_determine_weights_max
            ):
                raise ValueError("auto_determine_weights_min must be smaller than auto_determine_weights_max.")

        # g will be computed automatically if auto_compute_g=True and g=None
        if g is not None:
            g_value = float(g)
            g_computed = True
        elif not auto_compute_g:
            g_value = 1.0
            g_computed = True
        else:
            g_value = 1.0  # Temporary, will be computed on first forward
            g_computed = False
        self.register_buffer("g", torch.tensor(g_value, dtype=torch.float32))
        self.register_buffer("_g_computed", torch.tensor(g_computed, dtype=torch.bool))
        
        # Validate per-channel configuration
        if per_channel and num_channels is None:
            raise ValueError("num_channels must be specified when per_channel=True")
        
        # Calculate quantization range [qn, qp]
        self.is_non_uniform_bitwidth = isinstance(bit_width, Tensor)
        if self.is_non_uniform_bitwidth:
            if self.auto_determine_weights is not None:
                raise ValueError("Cannot use tensor bit_width together with auto_determine_weights.")
            self.qn = float(bit_width.min().item())
            self.qp = float(bit_width.max().item())
        else:
            if self.auto_determine_weights is not None:
                if self.auto_determine_weights_min is not None and self.auto_determine_weights_max is not None:
                    self.qn = float(self.auto_determine_weights_min)
                    self.qp = float(self.auto_determine_weights_max)
                elif signed:
                    self.qn = float(-(2 ** (self.auto_determine_weights - 1)))
                    self.qp = float(2 ** (self.auto_determine_weights - 1) - 1)
                else:
                    self.qn = 0.0
                    self.qp = float(2 ** self.auto_determine_weights - 1)
            elif signed:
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

    @staticmethod
    def _fit_kmeans_1d(values: Tensor, num_levels: int, max_iters: int = 25) -> Tensor:
        flat = values.reshape(-1)
        flat = flat[torch.isfinite(flat)]
        if flat.numel() == 0:
            return torch.zeros(num_levels, dtype=values.dtype, device=values.device)

        if flat.numel() < num_levels:
            sorted_vals = torch.sort(flat).values
            idx = torch.linspace(
                0,
                sorted_vals.numel() - 1,
                steps=num_levels,
                dtype=torch.float32,
                device=sorted_vals.device,
            ).round().long()
            return sorted_vals[idx]

        probs = torch.linspace(0, 1, steps=num_levels, dtype=flat.dtype, device=flat.device)
        centers = torch.quantile(flat, probs)
        for _ in range(max_iters):
            distances = torch.abs(flat.unsqueeze(1) - centers.unsqueeze(0))
            assignments = torch.argmin(distances, dim=1)
            new_centers = centers.clone()
            for level in range(num_levels):
                mask = assignments == level
                if mask.any():
                    new_centers[level] = flat[mask].mean()
            if torch.allclose(new_centers, centers, rtol=1e-4, atol=1e-6):
                centers = new_centers
                break
            centers = new_centers
        return centers

    def _auto_target_bounds(self) -> tuple[int, int]:
        if self.auto_determine_weights_min is not None and self.auto_determine_weights_max is not None:
            qn, qp = int(self.auto_determine_weights_min), int(self.auto_determine_weights_max)
        elif self.signed:
            qn, qp = -(2 ** (self.auto_determine_weights - 1)), 2 ** (self.auto_determine_weights - 1) - 1
        else:
            qn, qp = 0, 2 ** self.auto_determine_weights - 1
        if not (qn <= 0 <= qp):
            raise ValueError("Auto target range must include 0.")
        return qn, qp

    @staticmethod
    def _rescale_centroids_to_range(centers: Tensor, qn: int, qp: int) -> Tensor:
        if centers.numel() == 0:
            return centers
        pos_ratio = torch.tensor(0.0, dtype=centers.dtype, device=centers.device)
        if qp > 0:
            pos_ratio = centers.max() / float(qp)
        neg_ratio = torch.tensor(0.0, dtype=centers.dtype, device=centers.device)
        if qn < 0:
            neg_ratio = (-centers.min()) / float(-qn)
        scale = torch.maximum(pos_ratio, neg_ratio).clamp_min(1e-8)
        return centers / scale

    @staticmethod
    def _round_to_unique_integer_centroids(centers: Tensor, qn: int, qp: int) -> Tensor:
        num_levels = centers.numel()
        if num_levels > (qp - qn + 1):
            raise ValueError(
                f"Cannot make {num_levels} unique integer centroids in range [{qn}, {qp}]."
            )

        centers_sorted = torch.sort(centers).values
        centers_cpu = centers_sorted.detach().cpu().tolist()
        available = list(range(qn, qp + 1))
        chosen: list[int] = []
        for center in centers_cpu:
            best = min(available, key=lambda v: abs(v - center))
            chosen.append(best)
            available.remove(best)

        if 0 not in chosen:
            replace_idx = min(range(len(centers_cpu)), key=lambda i: abs(centers_cpu[i]))
            available.append(chosen[replace_idx])
            if 0 in available:
                chosen[replace_idx] = 0
                available.remove(0)

        chosen_t = torch.tensor(sorted(chosen), dtype=centers.dtype, device=centers.device)
        if torch.unique(chosen_t).numel() != num_levels:
            raise RuntimeError("Failed to produce unique integer centroids.")
        return chosen_t

    def _determine_auto_weight_targets(self, x: Tensor, init_scale: Tensor) -> Tensor:
        num_levels = 1 << self.auto_determine_weights
        qn_base, qp_base = self._auto_target_bounds()

        if self.per_channel:
            scale = init_scale.view(-1, *([1] * (x.ndim - 1)))
            scaled = (x / scale).view(x.shape[0], -1)
            targets = []
            for channel_idx in range(scaled.shape[0]):
                centers = self._fit_kmeans_1d(scaled[channel_idx], num_levels)
                centers = self._rescale_centroids_to_range(centers, qn_base, qp_base)
                centers = self._round_to_unique_integer_centroids(centers, qn_base, qp_base)
                targets.append(torch.sort(centers).values)
            return torch.stack(targets, dim=0)

        scaled = x / init_scale
        centers = self._fit_kmeans_1d(scaled, num_levels)
        centers = self._rescale_centroids_to_range(centers, qn_base, qp_base)
        centers = self._round_to_unique_integer_centroids(centers, qn_base, qp_base)
        return torch.sort(centers).values

    def _initialize_auto_weight_targets(self, x: Tensor, mean_v: Tensor, std_v: Tensor, max_v: Tensor, min_v: Tensor):
        with torch.no_grad():
            base_level_count = max(abs(self.qp), abs(self.qn))
            init_scale = torch.max(abs(mean_v - 3 * std_v), abs(mean_v + 3 * std_v)) / base_level_count
            init_scale = init_scale.clamp_min(1e-8)

            targets = self._determine_auto_weight_targets(x, init_scale).to(self.scale.device).detach()
            self.bit_width = targets
            self.is_non_uniform_bitwidth = True
            self.qn = float(targets.min().item())
            self.qp = float(targets.max().item())

            # Re-initialize LSQ scale with updated effective levels from learned targets.
            self.scale_zp_initializer(mean_v, std_v, max_v, min_v)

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

    def _effective_level_count(self) -> Tensor | int:
        if self.is_non_uniform_bitwidth:
            # Shared non-uniform targets.
            if self.bit_width.ndim <= 1:
                return max(abs(self.qp), abs(self.qn))
            # Per-channel non-uniform targets: [channels, levels].
            qn_c = self.bit_width.min(dim=1).values
            qp_c = self.bit_width.max(dim=1).values
            return torch.maximum(qn_c.abs(), qp_c.abs())
        return 2 ** (self.bit_width - 1)

    def scale_zp_initializer(self, mean_v: Tensor, std_v: Tensor, max_v: Tensor, min_v: Tensor):
        with torch.no_grad():
            if not self.is_activation:
                init_scale = torch.max(abs(mean_v - 3 * std_v), abs(mean_v + 3 * std_v)) / self._effective_level_count()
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
            self._ensure_gradient_hooks()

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

        # Auto-compute g on first forward pass if needed
        if not bool(self._g_computed) and self.auto_compute_g:
            g_value = torch.tensor(
                self._compute_g_from_tensor(x),
                device=self.scale.device,
                dtype=torch.float32,
            )
            self.g.copy_(g_value)
            self._g_computed.fill_(True)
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
            if self.auto_determine_weights is not None and not self.is_non_uniform_bitwidth:
                self._initialize_auto_weight_targets(x, mean_v, std_v, max_v, min_v)
            else:
                self.scale_zp_initializer(mean_v, std_v, max_v, min_v)

        # Apply quantization (works for both calibration and normal training/inference)
        # In calibration mode, activation quantizers have requires_grad=True on scale/zero_point
        # so gradients flow to minimize ||x_r - x||_F^2, while weight quantizers remain frozen
        if self.is_non_uniform_bitwidth:
            targets = self.bit_width.to(x.device) if isinstance(self.bit_width, Tensor) else self.bit_width
            quant_value = LsqStepDrivenQuantizer.apply(
                x,
                effective_scale,
                effective_zero_point,
                targets,
                self.qn,
                self.qp,
            )
        else:
            quant_value = LsqUniformQuantizer.apply(
                x,
                effective_scale,
                effective_zero_point,
                self.qn,
                self.qp,
                fused_scales,
                self.scale_approximation,
                self.fixed_point_bits if self.scale_approximation == ScaleApproximation.FIXED_POINT else None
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

    def _register_grad_hook(self, param: nn.Parameter):
        if param is None:
            return
        existing_hooks = getattr(param, "_backward_hooks", None)
        if existing_hooks:
            return
        requires_grad = param.requires_grad
        param.requires_grad_(True)
        param.register_hook(lambda grad: grad * self.g)
        param.requires_grad_(requires_grad)

    def _ensure_gradient_hooks(self):
        self._register_grad_hook(self.scale)
        if not self.symmetric and self.is_activation and isinstance(self.zero_point, nn.Parameter):
            self._register_grad_hook(self.zero_point)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        g_key = prefix + "g"
        g_computed_key = prefix + "_g_computed"
        g_missing = g_key not in state_dict
        g_computed_missing = g_computed_key not in state_dict

        if g_missing:
            # Old checkpoints: recompute g on next forward
            state_dict[g_key] = torch.tensor(1.0, dtype=torch.float32)
        if g_computed_missing:
            state_dict[g_computed_key] = torch.tensor(not self.auto_compute_g, dtype=torch.bool)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

        if g_missing and self.auto_compute_g:
            self._g_computed.fill_(False)
        self._ensure_gradient_hooks()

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
