"""
Shared utilities for quantized tensors.

This module defines an abstract base class that stores common quantization
metadata (value/scale/zero_point). To obtain the represented real value of a
quantized tensor, compute ``value * scale + zero_point``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Union, Self

import torch
from torch import Tensor


class QuantizedTensor(ABC):
    """
    Abstract quantized tensor carrying its affine dequantization metadata.

    Attributes:
        value (Tensor): Quantized values.
        scale (Tensor): Affine scale applied for dequantization.
        zero_point (Tensor): Affine zero-point applied for dequantization.
        bit_width (int | Tensor | None): Bit width of the quantized representation.
    """

    def __init__(
        self, value: Tensor, scale: Tensor, zero_point: Optional[Tensor] = None
    ):
        self.value = value
        self.scale = scale
        self.zero_point = (
            zero_point if zero_point is not None else torch.zeros_like(scale)
        )

    @property
    @abstractmethod
    def bit_width(self):
        """Bit width of the quantized representation."""
        raise NotImplementedError

    def _detach_common(self) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """Detach common quantization tensors."""
        return (
            self.value.detach(),
            self.scale.detach(),
            self.zero_point.detach() if self.zero_point is not None else None,
        )

    def _clone_common(self) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """Clone common quantization tensors."""
        return (
            self.value.clone(),
            self.scale.clone(),
            self.zero_point.clone() if self.zero_point is not None else None,
        )

    def _to_common(self, *args, **kwargs) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """Move/cast common quantization tensors."""
        return (
            self.value.to(*args, **kwargs),
            self.scale.to(*args, **kwargs),
            (
                self.zero_point.to(*args, **kwargs)
                if self.zero_point is not None
                else None
            ),
        )

    def detach(self) -> Self:
        """Detach value/scale/zero_point."""
        value, scale, zero_point = self._detach_common()
        return self.__class__(value=value, scale=scale, zero_point=zero_point)

    def clone(self) -> Self:
        """Clone value/scale/zero_point."""
        value, scale, zero_point = self._clone_common()
        return self.__class__(value=value, scale=scale, zero_point=zero_point)

    def to(self, *args, **kwargs) -> Self:
        """Move/cast value/scale/zero_point."""
        value, scale, zero_point = self._to_common(*args, **kwargs)
        return self.__class__(value=value, scale=scale, zero_point=zero_point)

    def cpu(self) -> Self:
        """Move all tensors to CPU."""
        return self.to("cpu")

    def cuda(self, device: Optional[Union[int, str]] = None) -> Self:
        """Move all tensors to CUDA."""
        return self.to("cuda" if device is None else f"cuda:{device}")

    @property
    def device(self) -> torch.device:
        """Return the device of the value tensor."""
        return self.value.device

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype of the value tensor."""
        return self.value.dtype

    @property
    def shape(self) -> torch.Size:
        """Return the shape of the value tensor."""
        return self.value.shape

    @property
    def requires_grad(self) -> bool:
        """Check if any tensor requires gradients."""
        return (
            self.value.requires_grad
            or self.scale.requires_grad
            or (self.zero_point is not None and self.zero_point.requires_grad)
        )

    def __repr__(self) -> str:
        """Return a string representation of the QuantizedTensor."""
        return (
            f"{self.__class__.__name__}(value={self.value.shape}, "
            f"scale={self.scale.shape}, "
            f"zero_point={self.zero_point.shape if self.zero_point is not None else None}, "
            f"bit_width={self.bit_width}, "
            f"device={self.device})"
        )

    def __str__(self) -> str:
        """Return a string representation of the QuantizedTensor."""
        return self.__repr__()
