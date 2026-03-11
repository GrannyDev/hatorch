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
        auto_determine_weights_initializer: str = "gaussian_quantile",
        auto_determine_weights_target_utilization: float | None = None,
    ):
        super().__init__(
            is_activation=is_activation,
            symmetric=symmetric,
            per_channel=per_channel,
            num_channels=num_channels,
            enabled=enabled
        )

        if isinstance(bit_width, Tensor):
            # Keep non-uniform codebooks device-synced with module.to(...).
            self.register_buffer("bit_width", bit_width.detach().clone())
        elif auto_determine_weights is None:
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
        self.auto_determine_weights_initializer = auto_determine_weights_initializer
        self.auto_determine_weights_target_utilization = auto_determine_weights_target_utilization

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
            if self.auto_determine_weights_learnable_codebook and (
                self.auto_determine_weights_min is None or self.auto_determine_weights_max is None
            ):
                raise ValueError(
                    "Learnable auto codebook requires auto_determine_weights_min and auto_determine_weights_max."
                )
        elif self.auto_determine_weights_learnable_codebook:
            raise ValueError(
                "auto_determine_weights_learnable_codebook requires auto_determine_weights to be set."
            )

        if not isinstance(self.auto_determine_weights_learnable_codebook, bool):
            raise ValueError("auto_determine_weights_learnable_codebook must be a bool.")
        if self.auto_determine_weights_initializer not in {"gaussian_quantile", "lloyd_max"}:
            raise ValueError(
                "auto_determine_weights_initializer must be one of "
                "{'gaussian_quantile', 'lloyd_max'}."
            )
        if self.auto_determine_weights_target_utilization is not None:
            if self.auto_determine_weights is None:
                raise ValueError(
                    "auto_determine_weights_target_utilization requires auto_determine_weights to be set."
                )
            target_util = float(self.auto_determine_weights_target_utilization)
            if not (0.0 < target_util <= 1.0):
                raise ValueError("auto_determine_weights_target_utilization must be in (0, 1].")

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

        if self.auto_determine_weights is not None:
            num_levels = 1 << self.auto_determine_weights
            if self.auto_determine_weights_min is not None and self.auto_determine_weights_max is not None:
                base_targets = torch.linspace(
                    float(self.auto_determine_weights_min),
                    float(self.auto_determine_weights_max),
                    steps=num_levels,
                )
                # Keep initial learnable codebook consistent with runtime auto-targets:
                # unique integer centroids in the configured range, forcing zero present.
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
            if self.auto_determine_weights_learnable_codebook:
                self.bit_width = nn.Parameter(init_targets)
            else:
                self.register_buffer("bit_width", init_targets.detach().clone())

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
    def _round_to_unique_integer_centroids(centers: Tensor, qn: int, qp: int) -> Tensor:
        num_levels = centers.numel()
        if num_levels > (qp - qn + 1):
            raise ValueError(
                f"Cannot make {num_levels} unique integer centroids in range [{qn}, {qp}]."
            )
        if qn > 0 or qp < 0:
            raise ValueError(
                f"Range [{qn}, {qp}] must include 0 to force zero codebook entry."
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
        if 0 not in chosen:
            raise RuntimeError("Failed to include zero centroid.")
        if torch.unique(chosen_t).numel() != num_levels:
            raise RuntimeError("Failed to produce unique integer centroids.")
        return chosen_t

    def _fit_projected_integer_lloyd_max_1d(
        self,
        projected_values: Tensor,
        num_levels: int,
        max_iters: int = 100,
        trim_quantile: float = 1e-3,
    ) -> Tensor:
        # Lloyd-Max in projected domain with integer-constrained reconstruction levels.
        qn = int(self.auto_determine_weights_min)
        qp = int(self.auto_determine_weights_max)
        values = projected_values.reshape(-1)
        values = values[torch.isfinite(values)]
        if values.numel() == 0:
            base = torch.linspace(
                float(qn),
                float(qp),
                steps=num_levels,
                dtype=torch.float32,
                device=projected_values.device,
            )
            return self._round_to_unique_integer_centroids(base, qn, qp)

        values = values.clamp(min=float(qn), max=float(qp))
        # Light winsorization makes the initialization/updates less sensitive to tails.
        fit_values = values
        if trim_quantile > 0.0 and values.numel() > 16:
            q_lo, q_hi = torch.quantile(
                values,
                torch.tensor(
                    [trim_quantile, 1.0 - trim_quantile],
                    device=values.device,
                    dtype=values.dtype,
                ),
            )
            mask = (values >= q_lo) & (values <= q_hi)
            if mask.any():
                fit_values = values[mask]

        probs = torch.linspace(0, 1, steps=num_levels, dtype=fit_values.dtype, device=fit_values.device)
        levels = torch.quantile(fit_values, probs)
        levels = levels.clamp(min=float(qn), max=float(qp))
        levels = self._round_to_unique_integer_centroids(levels, qn, qp)
        levels = torch.sort(levels).values

        for _ in range(max_iters):
            thresholds = 0.5 * (levels[:-1] + levels[1:])
            assignments = torch.bucketize(fit_values, thresholds)

            new_levels = levels.clone()
            for level in range(num_levels):
                mask = assignments == level
                if mask.any():
                    # Lloyd-Max centroid update (empirical conditional mean).
                    new_levels[level] = fit_values[mask].mean()
                else:
                    # Empty interval: move level to interval center.
                    left = torch.tensor(float(qn), dtype=levels.dtype, device=levels.device) if level == 0 else thresholds[level - 1]
                    right = torch.tensor(float(qp), dtype=levels.dtype, device=levels.device) if level == num_levels - 1 else thresholds[level]
                    new_levels[level] = 0.5 * (left + right)

            new_levels = new_levels.clamp(min=float(qn), max=float(qp))
            new_levels = self._round_to_unique_integer_centroids(new_levels, qn, qp)
            new_levels = torch.sort(new_levels).values

            if torch.equal(new_levels, levels):
                levels = new_levels
                break
            levels = new_levels

        return levels

    def _fit_projected_gaussian_quantile_integer_1d(
        self,
        projected_values: Tensor,
        num_levels: int,
        trim_quantile: float = 1e-3,
    ) -> Tensor:
        # Match a Gaussian-like projected weight distribution by placing code levels
        # at normal quantiles, then project to unique integer centroids.
        qn = int(self.auto_determine_weights_min)
        qp = int(self.auto_determine_weights_max)
        values = projected_values.reshape(-1)
        values = values[torch.isfinite(values)]
        if values.numel() == 0:
            base = torch.linspace(
                float(qn),
                float(qp),
                steps=num_levels,
                dtype=torch.float32,
                device=projected_values.device,
            )
            return self._round_to_unique_integer_centroids(base, qn, qp)

        values = values.clamp(min=float(qn), max=float(qp))
        fit_values = values
        if trim_quantile > 0.0 and values.numel() > 16:
            q_lo, q_hi = torch.quantile(
                values,
                torch.tensor([trim_quantile, 1.0 - trim_quantile], device=values.device, dtype=values.dtype),
            )
            mask = (values >= q_lo) & (values <= q_hi)
            if mask.any():
                fit_values = values[mask]

        mu = fit_values.mean()
        sigma = fit_values.std(unbiased=False)
        if not torch.isfinite(sigma) or sigma.item() < 1e-8:
            base = torch.linspace(
                float(qn),
                float(qp),
                steps=num_levels,
                dtype=values.dtype,
                device=values.device,
            )
            return self._round_to_unique_integer_centroids(base, qn, qp)

        probs = (torch.arange(num_levels, device=values.device, dtype=values.dtype) + 0.5) / float(num_levels)
        eps = torch.finfo(values.dtype).eps
        probs = probs.clamp(min=eps, max=1.0 - eps)
        normal_quantiles = math.sqrt(2.0) * torch.erfinv((2.0 * probs) - 1.0)

        levels = mu + sigma * normal_quantiles
        levels = levels.clamp(min=float(qn), max=float(qp))
        levels = self._round_to_unique_integer_centroids(levels, qn, qp)
        return torch.sort(levels).values

    def _determine_auto_weight_targets(self, x: Tensor) -> Tensor:
        num_levels = 1 << self.auto_determine_weights
        if self.auto_determine_weights_initializer == "gaussian_quantile":
            fitter = self._fit_projected_gaussian_quantile_integer_1d
        elif self.auto_determine_weights_initializer == "lloyd_max":
            fitter = self._fit_projected_integer_lloyd_max_1d
        else:
            raise ValueError(
                f"Unsupported auto_determine_weights_initializer: {self.auto_determine_weights_initializer}"
            )

        if self.per_channel:
            scale = self.scale.view(-1, *([1] * (x.ndim - 1)))
            zero_point = self.zero_point.view(-1, *([1] * (x.ndim - 1)))
            projected = (x - zero_point) / scale
            flat = projected.view(projected.shape[0], -1)
            targets = []
            for channel_idx in range(flat.shape[0]):
                centers = fitter(flat[channel_idx], num_levels)
                targets.append(torch.sort(centers).values)
            return torch.stack(targets, dim=0)

        projected = (x - self.zero_point) / self.scale
        centers = fitter(projected, num_levels)
        return torch.sort(centers).values

    def _initialize_auto_weight_targets(
        self,
        x: Tensor,
        mean_v: Tensor,
        std_v: Tensor,
        max_v: Tensor,
        min_v: Tensor,
    ):
        # Single pass: keep LSQ scale initialized with current qn/qp, then fit codebook once.
        self.scale_zp_initializer(mean_v, std_v, max_v, min_v)
        with torch.no_grad():
            targets = self._determine_auto_weight_targets(x).to(self.scale.device).detach()
            if (
                self.auto_determine_weights_target_utilization is not None
                and self.auto_determine_weights_min is not None
                and self.auto_determine_weights_max is not None
            ):
                total_span = float(self.auto_determine_weights_max - self.auto_determine_weights_min)
                desired_span = max(
                    1.0,
                    float(self.auto_determine_weights_target_utilization) * total_span,
                )
                min_shrink = 0.05
                if self.per_channel and targets.ndim == 2 and self.scale.numel() > 1:
                    selected_span = (targets.max(dim=1).values - targets.min(dim=1).values).to(
                        device=self.scale.device,
                        dtype=self.scale.dtype,
                    )
                    shrink = (selected_span / desired_span).clamp(min=min_shrink, max=1.0)
                    self.scale.mul_(shrink)
                else:
                    selected_span = float((targets.max() - targets.min()).item())
                    shrink = max(min_shrink, min(1.0, selected_span / desired_span))
                    self.scale.mul_(shrink)
                # Recompute targets after scale shrink.
                targets = self._determine_auto_weight_targets(x).to(self.scale.device).detach()
            if self.auto_determine_weights_learnable_codebook:
                if not isinstance(self.bit_width, nn.Parameter):
                    raise RuntimeError("Expected bit_width to be an nn.Parameter for learnable codebook mode.")
                self.bit_width.copy_(targets.to(self.bit_width.device, dtype=self.bit_width.dtype))
                # Learnable codebook keeps original configured qn/qp.
            else:
                if not isinstance(self.bit_width, Tensor):
                    raise RuntimeError("Expected bit_width to be a Tensor for non-learnable auto codebook mode.")
                self.bit_width.copy_(targets.to(self.bit_width.device, dtype=self.bit_width.dtype))
                # Non-learnable auto codebook uses selected codebook range.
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

    def _current_codebook_targets(self) -> Tensor | None:
        if self.auto_determine_weights is not None:
            return self._current_auto_weight_targets()
        if self.is_non_uniform_bitwidth and isinstance(self.bit_width, Tensor):
            return self.bit_width
        return None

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

        # Auto-compute g.
        if not bool(self._g_computed):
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

        g_scale = self.g.to(device=effective_scale.device, dtype=effective_scale.dtype)
        if (not self.symmetric) and self.is_activation and isinstance(self.zero_point, nn.Parameter):
            g_zp = self.g.to(device=effective_scale.device, dtype=effective_scale.dtype)
        else:
            g_zp = torch.tensor(1.0, device=effective_scale.device, dtype=effective_scale.dtype)

        # Apply quantization (works for both calibration and normal training/inference)
        # In calibration mode, activation quantizers have requires_grad=True on scale/zero_point
        # so gradients flow to minimize ||x_r - x||_F^2, while weight quantizers remain frozen
        if self.is_non_uniform_bitwidth or self.auto_determine_weights is not None:
            if self.auto_determine_weights_learnable_codebook:
                quant_value, export_scale, export_zero_point = LsqLearnableCodebookQuantizer.apply(
                    x,
                    effective_scale,
                    effective_zero_point,
                    self.bit_width,
                    self.qn,
                    self.qp,
                    g_scale,
                    g_zp,
                    fused_scales,
                    in_scale,
                    self.symmetric,
                    True,
                )
            else:
                quant_value, export_scale, export_zero_point = LsqStepDrivenQuantizer.apply(
                    x,
                    effective_scale,
                    effective_zero_point,
                    self.bit_width,
                    self.qn,
                    self.qp,
                    g_scale,
                    g_zp,
                    fused_scales,
                    in_scale,
                    self.symmetric,
                    True,
                )
        else:
            quant_value, export_scale, export_zero_point = LsqUniformQuantizer.apply(
                x,
                effective_scale,
                effective_zero_point,
                self.qn,
                self.qp,
                g_scale,
                g_zp,
                fused_scales,
                self.scale_approximation,
                self.fixed_point_bits if self.scale_approximation == ScaleApproximation.FIXED_POINT else None,
                in_scale,
                self.symmetric,
                True,
            )

        # Return as QuantTensor with scale information
        return QuantTensor(
            value=quant_value,
            scale=export_scale,
            zero_point=export_zero_point,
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
            s += f", codebook_init={self.auto_determine_weights_initializer}"
            if self.auto_determine_weights_target_utilization is not None:
                s += f", target_util={self.auto_determine_weights_target_utilization}"
            if self.auto_determine_weights_learnable_codebook and isinstance(self.bit_width, Tensor):
                codebook_fp = self.bit_width.detach()
                codebook_rounded = torch.round(codebook_fp)
                s += f", codebook_fp={codebook_fp}"
                s += f", codebook_rounded={codebook_rounded}"
        
        s += f", g={self.g}, learnable_zp={not self.symmetric}, enabled={self.enabled}"
        
        return s
