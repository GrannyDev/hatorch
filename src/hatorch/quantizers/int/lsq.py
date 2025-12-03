"""
LSQ (Learned Step Size Quantization) quantizer implementation for integer tensors.
"""

import math
from typing import Optional, Dict, Any, Union

import torch
import torch.nn as nn
from torch import Tensor
from typing_extensions import override

from hatorch.quantizers.base import BaseQuantizer
from hatorch.quantizers.autograd.lsq_uniform_quantizer import (
    LsqUniformQuantizer as LsqUniformQuantizerFunction,
)
from hatorch.tensors import IntTensor, QuantizedTensor


class IntLsqQuantizer(BaseQuantizer[IntTensor]):
    """
    Learned Step Size Quantization (LSQ) quantizer.

    LSQ learns the quantization step size (scale) during training through gradient descent.
    The quantization formula is: q(x) = scale * round(clip((x - zero_point)/scale, qn, qp)) + zero_point

    Supports both per-tensor and per-channel quantization.
    Zero point is learnable for activations but fixed to 0 for weights.
    """

    def __init__(
        self,
        is_activation: bool = False,
        symmetric: bool = True,
        per_channel: bool = False,
        num_channels: Optional[int] = None,
        bit_width: int = 8,
        signed: bool = True,
        enabled: bool = True,
        g: Optional[float] = None,
        auto_compute_g: bool = True,
    ):
        super().__init__(
            is_activation=is_activation,
            symmetric=symmetric,
            per_channel=per_channel,
            num_channels=num_channels,
            enabled=enabled,
        )

        self.bit_width = bit_width
        self.signed = signed
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.num_channels = num_channels
        self.auto_compute_g = auto_compute_g
        self.is_activation = is_activation

        if is_activation and per_channel:
            raise ValueError(
                "Per-channel quantization is not supported for activations in LSQ."
            )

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
            self.qp = 2**bit_width - 1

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
                self.register_buffer("zero_point", torch.zeros(num_channels))
            else:
                self.register_buffer("zero_point", torch.tensor(0.0))

        # Register buffer to track initialization
        self.register_buffer(
            "_scale_initialized", torch.tensor(False, dtype=torch.bool)
        )

    @override
    def calibration_mode_(self, mode: bool = True) -> "IntLsqQuantizer":
        """
        Set calibration mode.

        For activation quantizers in calibration mode:
        - Unfreezes scale and zero_point to allow learning (minimize ||x_r - x||_F^2)

        When exiting calibration mode:
        - Refreezes scale and zero_point for activation quantizers

        Note: Assumes all parameters are frozen before entering calibration mode.
        Weight quantizers remain frozen throughout.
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
        """
        if self.is_activation:
            if x.ndim == 4:  # [B, C, H, W]
                n = x.shape[1]
            elif x.ndim == 2:  # [B, features]
                n = x.shape[1]
            else:
                n = x.numel()
        else:
            n = x.numel()

        g = 1.0 / math.sqrt(n * self.qp)
        return g

    def scale_zp_initializer(
        self, mean_v: Tensor, std_v: Tensor, max_v: Tensor, min_v: Tensor
    ):
        with torch.no_grad():
            if not self.is_activation:
                init_scale = torch.max(
                    abs(mean_v - 3 * std_v), abs(mean_v + 3 * std_v)
                ) / (2 ** ((math.floor(math.log2(self.qp - self.qn + 1))) - 1))
                init_scale = torch.max(
                    init_scale, torch.tensor(1e-8)
                )  # Ensure not too small
            else:
                if self.per_channel:
                    init_scale = torch.full(
                        (self.num_channels,), (max_v - min_v) / (self.qp - self.qn)
                    )
                    if not self.symmetric:
                        init_zp = torch.full(
                            (self.num_channels,), (min_v - self.qn * init_scale)
                        )
                        self.zero_point.copy_(init_zp.to(self.zero_point.device))
                else:
                    init_scale = (max_v - min_v) / (self.qp - self.qn)
                    if not self.symmetric:
                        init_zp = min_v - self.qn * init_scale
                        self.zero_point.copy_(init_zp.to(self.zero_point.device))
            self.scale.data.copy_(init_scale.to(self.scale.device))
            self._scale_initialized.fill_(True)

    def forward(self, x: Union[Tensor, QuantizedTensor]) -> IntTensor:
        # Extract tensor if QuantizedTensor input
        if isinstance(x, QuantizedTensor):
            x = x.value
        # Auto-compute g on first forward pass if needed
        if not self._g_computed and self.auto_compute_g:
            self.g = self._compute_g_from_tensor(x)
            self._g_computed = True

        # Initialize scale and zero point on first forward pass if no observer (LSQ+ weights initialization)
        if not self._scale_initialized:
            if self.per_channel:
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

        if not self.enabled:
            # Return as IntTensor with identity quantization
            return IntTensor(
                value=x,
                scale=torch.tensor(1.0, device=x.device, dtype=x.dtype),
                zero_point=(
                    self.zero_point.detach().clone()
                    if self.per_channel
                    else self.zero_point.detach()
                ),
                bit_width=None,
                signed=self.signed,
            )

        quant_value = LsqUniformQuantizerFunction.apply(
            x, self.scale, self.zero_point, self.qn, self.qp, self.g
        )
        return IntTensor(
            value=quant_value,
            scale=(
                self.scale.detach().clone() if self.per_channel else self.scale.detach()
            ),
            zero_point=(
                self.zero_point.detach().clone()
                if self.per_channel
                else self.zero_point.detach()
            ),
            bit_width=self.bit_width,
            signed=self.signed,
        )

    def _initialize_from_qparams(self, qparams: Dict[str, Any]) -> NotImplementedError:
        return NotImplementedError("LSQ+ doesn't use observer-based initialization.")

    def extra_repr(self) -> str:
        s = (
            f"bit_width={self.bit_width}, signed={self.signed}, "
            f"symmetric={self.symmetric}, per_channel={self.per_channel}"
        )

        if self.per_channel:
            s += f", num_channels={self.num_channels}"

        s += f", qn={self.qn}, qp={self.qp}"

        if self.per_channel:
            if self.scale.numel() > 1:
                s += f", scale=[min={self.scale.min().item():.6f}, max={self.scale.max().item():.6f}, mean={self.scale.mean().item():.6f}]"
            else:
                s += f", scale={self.scale.item():.6f}"
        else:
            s += f", scale={self.scale.item():.6f}"

        if self.per_channel:
            if self.zero_point.numel() > 1:
                s += f", zero_point=[min={self.zero_point.min().item():.6f}, max={self.zero_point.max().item():.6f}]"
            else:
                s += f", zero_point={self.zero_point.item():.6f}"
        else:
            s += f", zero_point={self.zero_point.item():.6f}"

        s += f", g={self.g}, learnable_zp={not self.symmetric}, enabled={self.enabled}"

        return s
