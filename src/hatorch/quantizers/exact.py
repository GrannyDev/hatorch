import torch
from torch import Tensor

from typing import Dict, Any, Optional, Union

from .autograd import StepPWL, StepSTE, StepMAD

from .utils import _validate_lbd, _ensure_directions01
from .base import BaseQuantizer
from hatorch.tensors import QuantizedTensor, LNSTensor

_BACKWARD = {
    "STE": StepSTE,
    "PWL": StepPWL,
    "MAD": StepMAD,
}


class StepExactQuantizer(BaseQuantizer):
    """
    Fixed-step quantizer: levels/boundaries/directions are buffers (non-learnable).
    Backward rule is selectable among: 'STE' | 'PWL' | 'MAD'.
    """

    def __init__(
        self,
        levels: Tensor,
        boundaries: Tensor,
        directions: Tensor,
        backward: str = "STE",
        *,
        is_activation: bool = False,
        symmetric: bool = True,
        per_channel: bool = False,
        num_channels: Optional[int] = None,
        signed: bool = True,
        zero_point: Union[Tensor, float, int] = 0.0,
        enabled: bool = True,
    ):
        super().__init__(
            is_activation=is_activation,
            symmetric=symmetric,
            per_channel=per_channel,
            num_channels=num_channels,
            enabled=enabled,
        )

        if backward not in _BACKWARD:
            raise ValueError(f"backward must be one of {list(_BACKWARD.keys())}")
        _validate_lbd(levels, boundaries, directions)
        _ensure_directions01(directions)

        # Store as given; the caller will decide parameters vs buffers.
        # For numerical stability, align directions dtype with levels.
        self.register_buffer("levels", levels)
        self.register_buffer("boundaries", boundaries)
        self.register_buffer("directions", directions.to(levels.dtype))

        self.fn = _BACKWARD[backward]
        self.signed = signed

        if isinstance(zero_point, Tensor):
            zp_value = zero_point.to(dtype=levels.dtype, device=levels.device)
        else:
            if per_channel and num_channels is not None:
                zp_value = torch.full(
                    (num_channels,),
                    float(zero_point),
                    dtype=levels.dtype,
                    device=levels.device,
                )
            else:
                zp_value = torch.tensor(
                    float(zero_point), dtype=levels.dtype, device=levels.device
                )
        self.register_buffer("zero_point", zp_value)

    def forward(self, x: Union[Tensor, QuantizedTensor]) -> QuantizedTensor:
        """Quantize input to the provided levels and wrap as QuantizedTensor."""
        input_tensor = x.value if isinstance(x, QuantizedTensor) else x

        if not self.enabled:
            return QuantizedTensor(
                value=input_tensor,
                scale=torch.tensor(1.0, device=input_tensor.device, dtype=input_tensor.dtype),
                zero_point=(
                    self.zero_point.detach().clone()
                    if self.per_channel
                    else self.zero_point.detach()
                ),
            )

        q = self.fn.apply(input_tensor, self.levels, self.boundaries, self.directions)
        return QuantizedTensor(
            value=q,
            scale=torch.tensor(1.0, device=input_tensor.device, dtype=input_tensor.dtype),
            zero_point=self.zero_point.detach(),
        )

    def extra_repr(self) -> str:
        # TODO
        return ""

    def _initialize_from_qparams(self, qparams: Dict[str, Any]) -> None:
        """No parameters to initialize."""
        pass


class ExactLNSQuantizer(StepExactQuantizer):
    """
    Exact step quantizer that returns LNSTensor outputs.

    The caller provides LNS levels and boundaries. The quantized value is wrapped
    into an LNSTensor with identity affine parameters (scale=1, zero_point=0).
    """

    def __init__(
        self,
        log_base: float = 2.0,
        exponent_msb: int = -1,
        exponent_lsb: int = -3,
        signed_exponent: bool = False,
        backward: str = "STE",
        enabled: bool = True,
    ):
        super().__init__(
            levels=levels,
            boundaries=boundaries,
            directions=directions,
            backward=backward,
            enabled=enabled,
        )
        if exponent_msb < exponent_lsb:
            raise ValueError("exponent_msb must be >= exponent_lsb")
        self.log_base = float(log_base)
        self.exponent_msb = int(exponent_msb)
        self.exponent_lsb = int(exponent_lsb)
        self.signed_exponent = signed_exponent

    def forward(self, x: Union[Tensor, LNSTensor]) -> LNSTensor:
        input_tensor = x.value if isinstance(x, LNSTensor) else x

        if not self.enabled:
            return LNSTensor(
                value=input_tensor,
                scale=torch.tensor(1.0, device=input_tensor.device, dtype=input_tensor.dtype),
                zero_point=None,
                log_base=self.log_base,
                exponent_msb=self.exponent_msb,
                exponent_lsb=self.exponent_lsb,
                signed_exponent=self.signed_exponent,
            )

        q = self.fn.apply(input_tensor, self.levels, self.boundaries, self.directions)
        return LNSTensor(
            value=q,
            scale=torch.tensor(1.0, device=input_tensor.device, dtype=input_tensor.dtype),
            zero_point=None,
            log_base=self.log_base,
            exponent_msb=self.exponent_msb,
            exponent_lsb=self.exponent_lsb,
            signed_exponent=self.signed_exponent,
        )
