from typing import Optional

from torch import Tensor

from hatorch.tensors.quantized_tensor import QuantizedTensor


class IntTensor(QuantizedTensor):
    """
    A Brevitas-style quantized tensor that holds the quantized values along with
    scale and zero-point quantization parameters.

    Attributes:
        value (Tensor): The quantized tensor values (integer representation).
        scale (Tensor): The scaling factor(s) for dequantization.
        zero_point (Tensor): The zero-point offset(s) for dequantization.
        bit_width (Optional[Tensor]): The bit width used for quantization.
        signed (bool): Whether the quantized values are signed.
    """

    def __init__(
        self,
        value: Tensor,
        scale: Tensor,
        zero_point: Optional[Tensor] = None,
        bit_width: Optional[Tensor] = None,
        signed: bool = True,
    ):
        """
        Initialize a IntTensor.

        Args:
            value: The quantized tensor values.
            scale: The scaling factor for dequantization.
            zero_point: The zero-point offset (default: None, treated as 0).
            bit_width: The bit width used for quantization (default: None).
            signed: Whether the quantization is signed (default: True).
        """
        super().__init__(value=value, scale=scale, zero_point=zero_point)
        self._bit_width = bit_width
        self.signed = signed

    @property
    def bit_width(self) -> Optional[Tensor]:
        """Bit width used for quantization."""
        return self._bit_width

    def detach(self) -> "IntTensor":
        """
        Detach all tensors from the computation graph.

        Returns:
            A new IntTensor with detached tensors.
        """
        value, scale, zero_point = self._detach_common()
        bit_width = self.bit_width.detach() if self.bit_width is not None else None
        return IntTensor(
            value=value,
            scale=scale,
            zero_point=zero_point,
            bit_width=bit_width,
            signed=self.signed,
        )

    def clone(self) -> "IntTensor":
        """
        Create a deep copy of this IntTensor.

        Returns:
            A new IntTensor with cloned tensors.
        """
        value, scale, zero_point = self._clone_common()
        bit_width = self.bit_width.clone() if self.bit_width is not None else None
        return IntTensor(
            value=value,
            scale=scale,
            zero_point=zero_point,
            bit_width=bit_width,
            signed=self.signed,
        )

    def to(self, *args, **kwargs) -> "IntTensor":
        """
        Move and/or cast the tensors to a specified device or dtype.

        Returns:
            A new IntTensor with converted tensors.
        """
        value, scale, zero_point = self._to_common(*args, **kwargs)
        bit_width = (
            self.bit_width.to(*args, **kwargs) if self.bit_width is not None else None
        )
        return IntTensor(
            value=value,
            scale=scale,
            zero_point=zero_point,
            bit_width=bit_width,
            signed=self.signed,
        )

    def __repr__(self) -> str:
        """Return a string representation of the IntTensor."""
        return (
            f"IntTensor(value={self.value.shape}, "
            f"scale={self.scale.shape}, "
            f"zero_point={self.zero_point.shape if self.zero_point is not None else None}, "
            f"bit_width={self.bit_width.item() if self.bit_width is not None and self.bit_width.numel() == 1 else self.bit_width}, "
            f"signed={self.signed}, "
            f"device={self.device})"
        )

    def __str__(self) -> str:
        """Return a string representation of the IntTensor."""
        return self.__repr__()
