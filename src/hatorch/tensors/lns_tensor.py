"""
LNSTensor implementation.

This module defines a tensor wrapper for Log-Number-System values that also
stores affine dequantization metadata (scale/zero_point) for improved accuracy
when interfacing with standard neural network layers.
"""

from typing import Optional

from torch import Tensor

from hatorch.tensors.quantized_tensor import QuantizedTensor


class LNSTensor(QuantizedTensor):
    """
    Log-Number-System tensor carrying its affine dequantization metadata.

    Attributes:
        value (Tensor): LNS-quantized values (log-domain representation).
        scale (Tensor): Affine scale applied for dequantization.
        zero_point (Tensor): Affine zero-point applied for dequantization.
        log_base (float): Base of the logarithm (e.g., 2.0).
        exponent_msb (int): Most significant bit position of the exponent.
        exponent_lsb (int): Least significant bit position of the exponent.
        signed_exponent (bool): Whether the exponent is signed.
    """

    def __init__(
        self,
        value: Tensor,
        scale: Tensor,
        zero_point: Optional[Tensor] = None,
        log_base: float = 2.0,
        exponent_msb: int = -1,
        exponent_lsb: int = -3,
        signed_exponent: bool = False,
    ):
        """
        Initialize an LNSTensor.

        Args:
            value: The log-domain quantized tensor values.
            scale: Affine scaling factor for dequantization.
            zero_point: Affine zero-point for dequantization (default: zeros).
            log_base: Base of the logarithm used (default: 2.0).
            exponent_msb: Most significant bit position of the exponent.
            exponent_lsb: Least significant bit position of the exponent.
            signed_exponent: Whether the exponent field is signed.
        """
        if exponent_msb < exponent_lsb:
            raise ValueError("exponent_msb must be >= exponent_lsb")

        super().__init__(value=value, scale=scale, zero_point=zero_point)
        self.log_base = float(log_base)
        self.exponent_msb = int(exponent_msb)
        self.exponent_lsb = int(exponent_lsb)
        self.signed_exponent = signed_exponent

    def detach(self) -> "LNSTensor":
        """
        Detach all tensors from the computation graph.

        Returns:
            A new LNSTensor with detached tensors.
        """
        value, scale, zero_point = self._detach_common()
        return LNSTensor(
            value=value,
            scale=scale,
            zero_point=zero_point,
            log_base=self.log_base,
            exponent_msb=self.exponent_msb,
            exponent_lsb=self.exponent_lsb,
            signed_exponent=self.signed_exponent,
        )

    def clone(self) -> "LNSTensor":
        """Create a deep copy of this LNSTensor."""
        value, scale, zero_point = self._clone_common()
        return LNSTensor(
            value=value,
            scale=scale,
            zero_point=zero_point,
            log_base=self.log_base,
            exponent_msb=self.exponent_msb,
            exponent_lsb=self.exponent_lsb,
            signed_exponent=self.signed_exponent,
        )

    def to(self, *args, **kwargs) -> "LNSTensor":
        """
        Move and/or cast tensors to a specified device or dtype.

        Returns:
            A new LNSTensor with converted tensors.
        """
        value, scale, zero_point = self._to_common(*args, **kwargs)
        return LNSTensor(
            value=value,
            scale=scale,
            zero_point=zero_point,
            log_base=self.log_base,
            exponent_msb=self.exponent_msb,
            exponent_lsb=self.exponent_lsb,
            signed_exponent=self.signed_exponent,
        )

    @property
    def bit_width(self) -> int:
        """Return total bit width derived from exponent bounds."""
        return self.exponent_msb - self.exponent_lsb + 2

    def __repr__(self) -> str:
        """Return a string representation of the LNSTensor."""
        return (
            f"LNSTensor(value={self.value.shape}, "
            f"scale={self.scale.shape}, "
            f"zero_point={self.zero_point.shape if self.zero_point is not None else None}, "
            f"bit_width={self.bit_width}, "
            f"log_base={self.log_base}, "
            f"exp_msb={self.exponent_msb}, "
            f"exp_lsb={self.exponent_lsb}, "
            f"signed_exponent={self.signed_exponent}, "
            f"device={self.device})"
        )

    def __str__(self) -> str:
        """Return a string representation of the LNSTensor."""
        return self.__repr__()
