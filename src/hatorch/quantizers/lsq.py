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
from hatorch.quantizers.autograd.lsq_learnable_codebook_quantizer import LsqLearnableCodebookQuantizer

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
        auto_determine_weights_learnable_codebook: bool = False,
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
        self.auto_determine_weights_learnable_codebook = auto_determine_weights_learnable_codebook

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
        elif self.auto_determine_weights_learnable_codebook:
            raise ValueError(
                "auto_determine_weights_learnable_codebook requires auto_determine_weights to be set."
            )

        if not isinstance(self.auto_determine_weights_learnable_codebook, bool):
            raise ValueError("auto_determine_weights_learnable_codebook must be a bool.")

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
            self.qn = bit_width.min().item()
            self.qp = bit_width.max().item()
        else:
            if self.auto_determine_weights is not None:
                self.qn = self.auto_determine_weights_min
                self.qp = self.auto_determine_weights_max
            elif signed:
                self.qn = -(2 ** (bit_width - 1))
                self.qp = 2 ** (bit_width - 1) - 1
            else:
                self.qn = 0
                self.qp = 2 ** bit_width - 1

        if self.auto_determine_weights is not None and self.auto_determine_weights_learnable_codebook:
            num_levels = 1 << self.auto_determine_weights
            if self.auto_determine_weights_min is not None and self.auto_determine_weights_max is not None:
                base_targets = torch.linspace(
                    float(self.auto_determine_weights_min),
                    float(self.auto_determine_weights_max),
                    steps=num_levels,
                )
                # Keep initial learnable codebook consistent with runtime auto-targets:
                # unique integer centroids in the configured range.
                base_targets = self._round_to_unique_integer_centroids(
                    base_targets,
                    int(self.auto_determine_weights_min),
                    int(self.auto_determine_weights_max),
                )
                base_targets = torch.sort(base_targets).values
            else:
                base_targets = torch.linspace(-1.0, 1.0, steps=num_levels)

            if self.per_channel:
                init_targets = base_targets.unsqueeze(0).expand(self.num_channels, -1).clone()
            else:
                init_targets = base_targets
            self.bit_width = nn.Parameter(init_targets)
        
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
        # Optional codebook monitoring buffers (for TensorBoard callbacks/debugging).
        self.register_buffer("_monitor_codebook_stats", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("codebook_usage", torch.empty(0, dtype=torch.float32))
        self.register_buffer("codebook_prev_targets", torch.empty(0, dtype=torch.float32))
        self.register_buffer("codebook_drift_l1", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("codebook_drift_linf", torch.tensor(0.0, dtype=torch.float32))

    @staticmethod
    def _fit_kmeans_1d(values: Tensor, num_levels: int, max_iters: int = 100) -> Tensor:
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

    def _determine_auto_weight_targets(self, x: Tensor) -> Tensor:
        num_levels = 1 << self.auto_determine_weights
        if self.per_channel:
            scale = self.scale.view(-1, *([1] * (x.ndim - 1)))
            zero_point = self.zero_point.view(-1, *([1] * (x.ndim - 1)))
            flat = x.view(x.shape[0], -1)
            targets = []
            for channel_idx in range(flat.shape[0]):
                centers = self._fit_kmeans_1d(flat[channel_idx], num_levels)
                centers = (centers - zero_point[channel_idx].view(-1)) / scale[channel_idx].view(-1)
                centers = centers.clamp(
                    min=self.auto_determine_weights_min,
                    max=self.auto_determine_weights_max,
                )
                centers = self._round_to_unique_integer_centroids(
                    centers,
                    self.auto_determine_weights_min,
                    self.auto_determine_weights_max,
                )
                targets.append(torch.sort(centers).values)
            return torch.stack(targets, dim=0)

        centers = self._fit_kmeans_1d(x, num_levels)
        centers = (centers - self.zero_point) / self.scale
        centers = centers.clamp(
            min=self.auto_determine_weights_min,
            max=self.auto_determine_weights_max,
        )
        centers = self._round_to_unique_integer_centroids(
            centers,
            self.auto_determine_weights_min,
            self.auto_determine_weights_max,
        )
        return torch.sort(centers).values

    def _initialize_auto_weight_targets(self, x: Tensor, mean_v: Tensor, std_v: Tensor, max_v: Tensor, min_v: Tensor):
        # reuse LSQ+ scale initialization to avoid mismatched scales between auto-determined targets and quantizer scale
        for _ in range(2):  # Try twice to handle potential outliers affecting scale initialization
            self.scale_zp_initializer(mean_v, std_v, max_v, min_v)

            with torch.no_grad():
                targets = self._determine_auto_weight_targets(x).to(self.scale.device).detach()
                if self.auto_determine_weights_learnable_codebook:
                    if not isinstance(self.bit_width, nn.Parameter):
                        raise RuntimeError("Expected bit_width to be an nn.Parameter for learnable codebook mode.")
                    self.bit_width.copy_(targets.to(self.bit_width.device, dtype=self.bit_width.dtype))
                else:
                    self.bit_width = targets
                self.qn = float(targets.min().item())
                self.qp = float(targets.max().item())

    def _current_auto_weight_targets(self) -> Tensor:
        if not isinstance(self.bit_width, Tensor):
            raise RuntimeError("auto_determine_weights expects Tensor targets.")

        targets = self.bit_width
        if self.auto_determine_weights_learnable_codebook:
            # Forward quantization rounds selected codebook entries to integers.
            targets = torch.round(targets)
        return targets

    def _refresh_dynamic_quant_range(self) -> None:
        if self.auto_determine_weights is None:
            return

        targets = self._current_auto_weight_targets().detach()
        self.qn = float(targets.min().item())
        self.qp = float(targets.max().item())

    def _projection_bounds(self) -> tuple[int, int]:
        if (
            self.auto_determine_weights_min is not None
            and self.auto_determine_weights_max is not None
        ):
            return int(self.auto_determine_weights_min), int(self.auto_determine_weights_max)
        return int(math.floor(float(self.qn))), int(math.ceil(float(self.qp)))

    def project_learnable_codebook_(self) -> bool:
        """
        Project learnable codebook values to unique integers in [qn, qp].

        Returns:
            True when projection was applied, False otherwise.
        """
        if not self.auto_determine_weights_learnable_codebook:
            return False
        if not isinstance(self.bit_width, nn.Parameter):
            return False

        qn, qp = self._projection_bounds()
        with torch.no_grad():
            current = self.bit_width.detach()
            if current.ndim == 1:
                projected = self._round_to_unique_integer_centroids(current, qn, qp)
            elif current.ndim == 2:
                projected = torch.stack(
                    [
                        self._round_to_unique_integer_centroids(channel_targets, qn, qp)
                        for channel_targets in current
                    ],
                    dim=0,
                )
            else:
                raise ValueError(
                    "Learnable codebook projection expects 1D or 2D codebooks."
                )

            self.bit_width.copy_(
                projected.to(device=self.bit_width.device, dtype=self.bit_width.dtype)
            )
        return True

    def enable_codebook_monitoring(self, mode: bool = True) -> None:
        """Enable/disable runtime collection of codebook usage and drift stats."""
        self._monitor_codebook_stats.fill_(bool(mode))

    def _update_codebook_monitoring(self, x: Tensor, scale: Tensor, zero_point: Tensor) -> None:
        if not bool(self._monitor_codebook_stats):
            return
        if not (self.is_non_uniform_bitwidth or self.auto_determine_weights is not None):
            return
        if not isinstance(self.bit_width, Tensor):
            return

        channel_dim = 0
        local_scale = scale
        local_zero_point = zero_point
        if local_scale.numel() > 1:
            if local_scale.numel() != local_zero_point.numel():
                new_shape = [1] + [local_scale.numel()] + [1] * (x.ndim - 2)
                channel_dim = 1
            else:
                new_shape = [local_scale.numel()] + [1] * (x.ndim - 1)
                local_zero_point = local_zero_point.view(new_shape)
            local_scale = local_scale.view(new_shape)
        scaled = (x - local_zero_point) / local_scale
        scaled_c_first = torch.movedim(scaled, channel_dim, 0)
        channels = scaled_c_first.shape[0]

        targets_fp = self.bit_width.detach()
        if self.auto_determine_weights is not None and self.auto_determine_weights_learnable_codebook:
            targets_for_matching = torch.round(targets_fp)
        else:
            targets_for_matching = targets_fp

        if targets_for_matching.ndim == 1:
            targets_per_channel = targets_for_matching.unsqueeze(0).expand(channels, -1)
        else:
            targets_per_channel = targets_for_matching

        num_levels = targets_per_channel.shape[1]
        target_shape = [channels] + [1] * (scaled_c_first.ndim - 1) + [num_levels]
        targets_expanded = targets_per_channel.view(*target_shape)

        if self.auto_determine_weights_learnable_codebook:
            target_min = targets_per_channel.min(dim=1, keepdim=True).values
            target_max = targets_per_channel.max(dim=1, keepdim=True).values
            bound_shape = [channels] + [1] * (scaled_c_first.ndim - 1)
            scaled_c_first = torch.clamp(
                scaled_c_first,
                min=target_min.view(*bound_shape),
                max=target_max.view(*bound_shape),
            )
        else:
            scaled_c_first = torch.clamp(scaled_c_first, min=self.qn, max=self.qp)

        differences = torch.abs(scaled_c_first.unsqueeze(-1) - targets_expanded)
        indices = torch.argmin(differences, dim=-1, keepdim=False)

        flat_indices = indices.reshape(channels, -1).long()
        usage_per_channel = torch.zeros(
            (channels, num_levels),
            device=flat_indices.device,
            dtype=torch.float32,
        )
        usage_per_channel.scatter_add_(
            dim=1,
            index=flat_indices,
            src=torch.ones_like(flat_indices, dtype=torch.float32),
        )
        if targets_for_matching.ndim == 1:
            usage = usage_per_channel.sum(dim=0)
        else:
            usage = usage_per_channel
        self.codebook_usage = usage.detach().clone().to(self.codebook_usage.device)

        if self.codebook_prev_targets.shape == targets_fp.shape and self.codebook_prev_targets.numel() > 0:
            delta = targets_fp - self.codebook_prev_targets.to(targets_fp.device)
            self.codebook_drift_l1 = delta.abs().mean().detach().to(self.codebook_drift_l1.device)
            self.codebook_drift_linf = delta.abs().max().detach().to(self.codebook_drift_linf.device)
        else:
            zero = torch.tensor(0.0, dtype=torch.float32, device=self.codebook_drift_l1.device)
            self.codebook_drift_l1 = zero
            self.codebook_drift_linf = zero
        self.codebook_prev_targets = targets_fp.detach().clone().to(self.codebook_prev_targets.device)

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
    
    def _compute_g_from_tensor(self, x: Tensor) -> float | Tensor:
        """
        Compute gradient scale factor g according to LSQ paper.
        
        For weights: g = 1.0 / sqrt(num_elements * Qp)
        For activations: g = 1.0 / sqrt(num_channels * Qp)
        
        Args:
            x: Input tensor
            
        Returns:
            Computed g value
        """
        if not self.is_activation and self.per_channel and self.auto_determine_weights is not None:
            targets = self._current_auto_weight_targets().to(x.device)
            abs_targets = targets.abs()
            if abs_targets.ndim == 1:
                qmax = abs_targets.max().unsqueeze(0)
            else:
                qmax = abs_targets.amax(dim=1)
            qmax = qmax.clamp_min(1.0)
            n = x.numel()
            n_t = torch.tensor(float(n), dtype=qmax.dtype, device=qmax.device)
            return 1.0 / torch.sqrt(n_t * qmax)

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
        qmax = max(abs(self.qn), abs(self.qp))
        qmax = max(qmax, 1.0)
        g = 1.0 / math.sqrt(n * qmax)
        return g

    def _effective_level_count(self) -> Tensor | int:
        if self.is_non_uniform_bitwidth or self.auto_determine_weights is not None:
            return max(abs(self.qp), abs(self.qn))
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
            if self.auto_determine_weights is not None and not self.is_activation:
                self._initialize_auto_weight_targets(x, mean_v, std_v, max_v, min_v)
            else:
                self.scale_zp_initializer(mean_v, std_v, max_v, min_v)

        # Keep q-range synced with dynamic auto-weight codebooks.
        self._refresh_dynamic_quant_range()
        self._update_codebook_monitoring(x, effective_scale, effective_zero_point)

        # Auto-compute g. For auto-weight modes we refresh every forward so g follows q-range changes.
        recompute_g = self.auto_compute_g and (
            not bool(self._g_computed) or self.auto_determine_weights is not None
        )
        if recompute_g:
            computed_g = self._compute_g_from_tensor(x)
            if isinstance(computed_g, Tensor):
                g_value = computed_g.to(device=self.scale.device, dtype=torch.float32)
            else:
                g_value = torch.tensor(computed_g, device=self.scale.device, dtype=torch.float32)

            if self.g.shape != g_value.shape:
                self.g = g_value.detach().clone()
            else:
                self.g.copy_(g_value)
            self._g_computed.fill_(True)
            # Log the computed g value
            # print(f"Auto-computed g={self.g:.6e} for tensor shape {x.shape}")

        # Apply quantization (works for both calibration and normal training/inference)
        # In calibration mode, activation quantizers have requires_grad=True on scale/zero_point
        # so gradients flow to minimize ||x_r - x||_F^2, while weight quantizers remain frozen
        if self.is_non_uniform_bitwidth or self.auto_determine_weights is not None:
            if self.auto_determine_weights_learnable_codebook:
                quant_value = LsqLearnableCodebookQuantizer.apply(
                    x,
                    effective_scale,
                    effective_zero_point,
                    self.bit_width,
                    self.qn,
                    self.qp,
                )
            else:
                quant_value = LsqStepDrivenQuantizer.apply(
                    x,
                    effective_scale,
                    effective_zero_point,
                    self.bit_width,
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
        bit_width_repr: object = self.bit_width
        if self.auto_determine_weights is not None and self.auto_determine_weights_learnable_codebook:
            bit_width_repr = "learnable_codebook"

        s = (f"bit_width={bit_width_repr}, signed={self.signed}, "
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

        if self.auto_determine_weights is not None:
            s += f", learnable_codebook={self.auto_determine_weights_learnable_codebook}"
            if self.auto_determine_weights_learnable_codebook and isinstance(self.bit_width, Tensor):
                codebook_fp = self.bit_width.detach()
                codebook_rounded = torch.round(codebook_fp)
                s += f", codebook_fp={codebook_fp}"
                s += f", codebook_rounded={codebook_rounded}"
        
        s += f", g={self.g}, learnable_zp={not self.symmetric}, enabled={self.enabled}"
        
        return s
