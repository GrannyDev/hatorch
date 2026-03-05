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
        auto_determine_weights_symmetric_codebook: bool = False,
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
        self.auto_determine_weights_symmetric_codebook = auto_determine_weights_symmetric_codebook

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
        if not isinstance(self.auto_determine_weights_symmetric_codebook, bool):
            raise ValueError("auto_determine_weights_symmetric_codebook must be a bool.")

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
                if self.auto_determine_weights_symmetric_codebook:
                    qn = int(self.auto_determine_weights_min)
                    qp = int(self.auto_determine_weights_max)
                    sym_bound = min(abs(qn), abs(qp))
                    pair_count = (num_levels - 1) // 2
                    has_extra = (num_levels % 2) == 0
                    positive_count = pair_count + (1 if has_extra else 0)
                    if positive_count > 0:
                        pos = torch.linspace(1.0, float(sym_bound), steps=positive_count)
                        pos = self._round_to_unique_integer_centroids(pos, 1, sym_bound)
                        pos = torch.sort(pos).values
                        pair_pos = pos[:pair_count]
                        neg = -torch.flip(pair_pos, dims=[0])
                        zero = torch.zeros(1, dtype=pos.dtype, device=pos.device)
                        if has_extra:
                            # Even level count + mandatory zero: keep mirrored pairs and put one extra on + side.
                            extra = pos[-1:].clone()
                            base_targets = torch.cat([neg, zero, pair_pos, extra], dim=0)
                        else:
                            base_targets = torch.cat([neg, zero, pair_pos], dim=0)
                    else:
                        base_targets = torch.zeros(num_levels)
                else:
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
            self._setup_zero_code_freeze_mask()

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

    def _setup_zero_code_freeze_mask(self):
        if not (self.auto_determine_weights is not None and self.auto_determine_weights_learnable_codebook):
            return
        if not isinstance(self.bit_width, nn.Parameter):
            return

        if not hasattr(self, "_bit_width_grad_mask"):
            self.register_buffer("_bit_width_grad_mask", torch.ones_like(self.bit_width.data))

        with torch.no_grad():
            self._bit_width_grad_mask.copy_(torch.ones_like(self.bit_width.data))
            if self.bit_width.ndim == 1:
                zero_idx = int(torch.argmin(self.bit_width.detach().abs()).item())
                self.bit_width.data[zero_idx] = 0.0
                self._bit_width_grad_mask[zero_idx] = 0.0
            else:
                zero_idx = torch.argmin(self.bit_width.detach().abs(), dim=1)
                rows = torch.arange(self.bit_width.shape[0], device=self.bit_width.device)
                self.bit_width.data[rows, zero_idx] = 0.0
                self._bit_width_grad_mask[rows, zero_idx] = 0.0

        if not getattr(self.bit_width, "_zero_code_hook_registered", False):
            self.bit_width.register_hook(lambda grad: grad * self._bit_width_grad_mask.to(grad.device))
            self.bit_width._zero_code_hook_registered = True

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

    def _fit_projected_symmetric_integer_lloyd_max_1d(self, projected_values: Tensor, num_levels: int) -> Tensor:
        qn = int(self.auto_determine_weights_min)
        qp = int(self.auto_determine_weights_max)
        sym_bound = min(abs(qn), abs(qp))
        if sym_bound < 1:
            # Degenerate range: fallback to generic fitter.
            return self._fit_projected_integer_lloyd_max_1d(projected_values, num_levels)

        pair_count = (num_levels - 1) // 2
        has_extra = (num_levels % 2) == 0
        positive_count = pair_count + (1 if has_extra else 0)
        if positive_count == 0:
            return torch.zeros(num_levels, device=projected_values.device, dtype=projected_values.dtype)

        abs_values = projected_values.abs()
        pos_levels = self._fit_projected_integer_lloyd_max_1d(
            abs_values,
            positive_count,
            max_iters=100,
            trim_quantile=1e-3,
        )
        pos_levels = pos_levels.abs().round().clamp(min=1, max=sym_bound)
        # Ensure unique positive integer levels in [1, sym_bound].
        pos_levels = self._round_to_unique_integer_centroids(pos_levels, 1, sym_bound)
        pos_levels = torch.sort(pos_levels).values

        pair_pos = pos_levels[:pair_count]
        zero = torch.zeros(1, device=projected_values.device, dtype=projected_values.dtype)
        if has_extra:
            # Even level count + mandatory zero:
            # 1) mirror the side with fewer samples
            # 2) add non-mirrored code(s) from denser side that minimize quantization error
            values = projected_values.reshape(-1)
            values = values[torch.isfinite(values)]
            values = values.clamp(min=float(qn), max=float(qp))

            pos_values = values[values > 0]
            neg_values = (-values[values < 0]).abs()
            mirror_positive = pos_values.numel() <= neg_values.numel()
            low_side_values = pos_values if mirror_positive else neg_values
            high_side_values = neg_values if mirror_positive else pos_values

            # Refit mirrored side from its own distribution.
            if low_side_values.numel() == 0:
                base_mags = torch.linspace(
                    1.0,
                    float(sym_bound),
                    steps=pair_count,
                    device=values.device,
                    dtype=values.dtype,
                ) if pair_count > 0 else torch.empty(0, device=values.device, dtype=values.dtype)
            else:
                base_mags = self._fit_projected_integer_lloyd_max_1d(
                    low_side_values,
                    max(pair_count, 1),
                    max_iters=100,
                    trim_quantile=1e-3,
                )
                if pair_count > 0:
                    base_mags = base_mags[:pair_count]
                else:
                    base_mags = torch.empty(0, device=values.device, dtype=values.dtype)
            if pair_count > 0:
                base_mags = base_mags.abs().round().clamp(min=1, max=sym_bound)
                base_mags = self._round_to_unique_integer_centroids(base_mags, 1, sym_bound)
                base_mags = torch.sort(base_mags).values

            neg_levels = -torch.flip(base_mags, dims=[0])
            pos_levels_base = base_mags
            base_levels = torch.cat([neg_levels, zero, pos_levels_base], dim=0)
            extras_needed = num_levels - int(base_levels.numel())

            def _build_levels(extra_mags: Tensor) -> Tensor:
                if extra_mags.numel() == 0:
                    return base_levels
                if mirror_positive:
                    # mirrored side is positive => extras go to negative side
                    extras = -torch.sort(extra_mags).values
                    return torch.cat([extras, base_levels], dim=0)
                extras = torch.sort(extra_mags).values
                return torch.cat([base_levels, extras], dim=0)

            def _quant_error(candidate_levels: Tensor) -> Tensor:
                c = torch.sort(candidate_levels).values
                diffs = torch.abs(values.unsqueeze(1) - c.unsqueeze(0))
                nearest = torch.argmin(diffs, dim=1)
                q_vals = c[nearest]
                return torch.mean((values - q_vals) ** 2)

            selected_extras = torch.empty(0, device=values.device, dtype=values.dtype)
            if extras_needed > 0:
                # Candidates from denser side that are not already mirrored by abs value.
                if high_side_values.numel() > 0:
                    candidate_mags = torch.unique(
                        torch.round(high_side_values).clamp(min=1, max=sym_bound)
                    ).sort().values
                else:
                    candidate_mags = torch.empty(0, device=values.device, dtype=values.dtype)

                if pair_count > 0:
                    keep = torch.ones(candidate_mags.numel(), dtype=torch.bool, device=values.device)
                    for i, c in enumerate(candidate_mags):
                        keep[i] = not torch.any(torch.isclose(base_mags, c, atol=1e-6, rtol=0.0))
                    candidate_mags = candidate_mags[keep]

                if candidate_mags.numel() < extras_needed:
                    all_mags = torch.arange(
                        1,
                        sym_bound + 1,
                        device=values.device,
                        dtype=values.dtype,
                    )
                    if pair_count > 0:
                        keep = torch.ones(all_mags.numel(), dtype=torch.bool, device=values.device)
                        for i, c in enumerate(all_mags):
                            keep[i] = not torch.any(torch.isclose(base_mags, c, atol=1e-6, rtol=0.0))
                        all_mags = all_mags[keep]
                    candidate_mags = torch.unique(torch.cat([candidate_mags, all_mags], dim=0)).sort().values

                for _ in range(extras_needed):
                    if candidate_mags.numel() == 0:
                        break
                    best_idx = 0
                    best_err = None
                    for idx in range(candidate_mags.numel()):
                        trial_extra = torch.cat([selected_extras, candidate_mags[idx:idx + 1]], dim=0)
                        trial_levels = _build_levels(trial_extra)
                        err = _quant_error(trial_levels)
                        if best_err is None or err < best_err:
                            best_err = err
                            best_idx = idx
                    selected_extras = torch.cat([selected_extras, candidate_mags[best_idx:best_idx + 1]], dim=0)
                    candidate_mags = torch.cat([candidate_mags[:best_idx], candidate_mags[best_idx + 1:]], dim=0)

            levels = _build_levels(selected_extras)
        else:
            neg_levels = -torch.flip(pair_pos, dims=[0])
            levels = torch.cat([neg_levels, zero, pair_pos], dim=0)
        return torch.sort(levels).values

    def _determine_auto_weight_targets(self, x: Tensor) -> Tensor:
        num_levels = 1 << self.auto_determine_weights
        if self.per_channel:
            scale = self.scale.view(-1, *([1] * (x.ndim - 1)))
            zero_point = self.zero_point.view(-1, *([1] * (x.ndim - 1)))
            projected = (x - zero_point) / scale
            flat = projected.view(projected.shape[0], -1)
            targets = []
            for channel_idx in range(flat.shape[0]):
                if self.auto_determine_weights_symmetric_codebook:
                    centers = self._fit_projected_symmetric_integer_lloyd_max_1d(flat[channel_idx], num_levels)
                else:
                    centers = self._fit_projected_integer_lloyd_max_1d(flat[channel_idx], num_levels)
                targets.append(torch.sort(centers).values)
            return torch.stack(targets, dim=0)

        projected = (x - self.zero_point) / self.scale
        if self.auto_determine_weights_symmetric_codebook:
            centers = self._fit_projected_symmetric_integer_lloyd_max_1d(projected, num_levels)
        else:
            centers = self._fit_projected_integer_lloyd_max_1d(projected, num_levels)
        return torch.sort(centers).values

    def _initialize_auto_weight_targets(
        self,
        x: Tensor,
        mean_v: Tensor,
        std_v: Tensor,
        max_v: Tensor,
        min_v: Tensor,
    ):
        # Pass 1: LSQ init with configured bounds, then fit best projected integer codebook.
        self.scale_zp_initializer(mean_v, std_v, max_v, min_v)
        with torch.no_grad():
            first_targets = self._determine_auto_weight_targets(x).to(self.scale.device).detach()
        self.qn = float(first_targets.min().item())
        self.qp = float(first_targets.max().item())

        # Pass 2: recompute LSQ init scale using codebook bounds via _effective_level_count, then refit.
        self.scale_zp_initializer(mean_v, std_v, max_v, min_v)
        with torch.no_grad():
            targets = self._determine_auto_weight_targets(x).to(self.scale.device).detach()
            if self.auto_determine_weights_learnable_codebook:
                if not isinstance(self.bit_width, nn.Parameter):
                    raise RuntimeError("Expected bit_width to be an nn.Parameter for learnable codebook mode.")
                self.bit_width.copy_(targets.to(self.bit_width.device, dtype=self.bit_width.dtype))
                self._setup_zero_code_freeze_mask()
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

        # Auto-compute g. For auto-weight modes we refresh every forward so g follows q-range changes.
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
            s += f", symmetric_codebook={self.auto_determine_weights_symmetric_codebook}"
            if self.auto_determine_weights_learnable_codebook and isinstance(self.bit_width, Tensor):
                codebook_fp = self.bit_width.detach()
                codebook_rounded = torch.round(codebook_fp)
                s += f", codebook_fp={codebook_fp}"
                s += f", codebook_rounded={codebook_rounded}"
        
        s += f", g={self.g}, learnable_zp={not self.symmetric}, enabled={self.enabled}"
        
        return s
