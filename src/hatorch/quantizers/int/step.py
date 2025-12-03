from typing import Optional, Union

import torch
from torch import Tensor

from hatorch.quantizers.base import BaseQuantizer
from hatorch.quantizers.step import resolve_step_fn
from hatorch.quantizers.utils import _validate_lbd
from hatorch.tensors import IntTensor, QuantizedTensor


class IntStepQuantizer(BaseQuantizer[IntTensor]):
    """
    Step quantizer for integer levels with selectable backward estimator (STE/PWL/MAD).

    The quantization levels are uniformly spaced between ``qn``/``qp`` and scaled by
    ``step_size`` with an optional ``zero_point`` shift.
    """

    def __init__(
        self,
        bit_width: int = 8,
        signed: bool = True,
        step_size: float = 1.0,
        zero_point: float = 0.0,
        backward: str = "STE",
        is_activation: bool = False,
        enabled: bool = True,
        per_channel: bool = False,
        num_channels: Optional[int] = None,
    ):
        if per_channel:
            raise NotImplementedError("Per-channel step quantization is not supported yet.")

        super().__init__(
            is_activation=is_activation,
            symmetric=True,
            per_channel=per_channel,
            num_channels=num_channels,
            enabled=enabled,
        )

        self.bit_width = bit_width
        self.signed = signed
        self.qn, self.qp = self._compute_qrange(bit_width, signed)
        self.fn = resolve_step_fn(backward)

        # Base levels/boundaries in integer domain
        base_levels = torch.arange(self.qn, self.qp + 1, dtype=torch.float32)
        base_boundaries = (base_levels[1:] + base_levels[:-1]) / 2.0
        directions = torch.ones_like(base_boundaries)  # tie-break right
        _validate_lbd(base_levels, base_boundaries, directions)

        # Store as buffers so they follow the module device/dtype
        self.register_buffer("_base_levels", base_levels)
        self.register_buffer("_base_boundaries", base_boundaries)
        self.register_buffer("_directions", directions)
        self.register_buffer("step_size", torch.tensor(float(step_size)))
        self.register_buffer("zero_point", torch.tensor(float(zero_point)))

    def _compute_qrange(self, bit_width: int, signed: bool) -> tuple[int, int]:
        if signed:
            qn = -(2 ** (bit_width - 1))
            qp = 2 ** (bit_width - 1) - 1
        else:
            qn = 0
            qp = 2**bit_width - 1
        return qn, qp

    def _scaled_levels(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        levels = self._base_levels * self.step_size + self.zero_point
        boundaries = self._base_boundaries * self.step_size + self.zero_point
        directions = self._directions
        # match input device/dtype for autograd ops
        return (
            levels.to(device=x.device, dtype=x.dtype),
            boundaries.to(device=x.device, dtype=x.dtype),
            directions.to(device=x.device, dtype=x.dtype),
        )

    def forward(self, x: Union[Tensor, QuantizedTensor]) -> IntTensor:
        if isinstance(x, QuantizedTensor):
            x = x.value

        if not self.enabled:
            return IntTensor(
                value=x,
                scale=torch.tensor(1.0, device=x.device, dtype=x.dtype),
                zero_point=torch.tensor(0.0, device=x.device, dtype=x.dtype),
                bit_width=None,
                signed=self.signed,
            )

        levels, boundaries, directions = self._scaled_levels(x)
        quant_value = self.fn.apply(x, levels, boundaries, directions)
        return IntTensor(
            value=quant_value,
            scale=self.step_size.to(device=x.device, dtype=x.dtype),
            zero_point=self.zero_point.to(device=x.device, dtype=x.dtype),
            bit_width=self.bit_width,
            signed=self.signed,
        )

    def extra_repr(self) -> str:
        return (
            f"bit_width={self.bit_width}, signed={self.signed}, "
            f"step_size={self.step_size.item()}, qn={self.qn}, qp={self.qp}, enabled={self.enabled}"
        )

    def _initialize_from_qparams(self, qparams):
        raise NotImplementedError("Observer-based init not implemented for IntStepQuantizer.")
