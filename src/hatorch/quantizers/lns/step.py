from typing import Optional, Union

import torch
from torch import Tensor

from hatorch.quantizers.base import BaseQuantizer
from hatorch.quantizers.step import resolve_step_fn
from hatorch.quantizers.utils import _validate_lbd
from hatorch.tensors import LNSTensor, QuantizedTensor


class LNSStepQuantizer(BaseQuantizer[LNSTensor]):
    """
    Step quantizer for Log-Number-System levels with configurable backward pass.
    """

    def __init__(
        self,
        log_base: float = 2.0,
        exponent_msb: int = -1,
        exponent_lsb: int = -3,
        signed_exponent: bool = False,
        backward: str = "STE",
        is_activation: bool = False,
        symmetric: bool = True,
        per_channel: bool = False,
        num_channels: Optional[int] = None,
        enabled: bool = True,
    ):
        super().__init__(
            is_activation=is_activation,
            symmetric=symmetric,
            per_channel=per_channel,
            num_channels=num_channels,
            enabled=enabled,
        )

        self.log_base = log_base
        self.exponent_msb = exponent_msb
        self.exponent_lsb = exponent_lsb
        self.signed_exponent = signed_exponent
        self.fn = resolve_step_fn(backward)

        levels = self._init_buckets(log_base, exponent_msb, exponent_lsb, signed_exponent)
        boundaries = (levels[1:] + levels[:-1]) / 2.0
        directions = torch.ones_like(boundaries)
        _validate_lbd(levels, boundaries, directions)

        self.register_buffer("levels", levels)
        self.register_buffer("boundaries", boundaries)
        self.register_buffer("directions", directions)

    def _init_buckets(self, log_base, exponent_msb, exponent_lsb, signed_exponent):
        n = exponent_msb - exponent_lsb + 1
        ulp = float(2**exponent_lsb)

        if signed_exponent:
            fix_exp = torch.arange(-(2 ** (n - 1)), 2 ** (n - 1)) * ulp
            lns_levels = torch.pow(log_base, fix_exp)
        else:
            fix_exp = -torch.arange(0, 2**n) * ulp
            lns_levels = torch.flip(torch.pow(log_base, fix_exp), dims=[0])

        negative_lns = torch.flip(-lns_levels, dims=[0])
        return torch.concat((negative_lns, lns_levels))

    def _level_meta(self, x: Tensor):
        return (
            self.levels.to(device=x.device, dtype=x.dtype),
            self.boundaries.to(device=x.device, dtype=x.dtype),
            self.directions.to(device=x.device, dtype=x.dtype),
        )

    def forward(self, x: Union[Tensor, LNSTensor, QuantizedTensor]) -> LNSTensor:  # type: ignore
        if isinstance(x, QuantizedTensor):
            x = x.value

        if not self.enabled:
            return LNSTensor(
                value=x,
                scale=torch.tensor([1.0], device=x.device, dtype=x.dtype),
                zero_point=None,
                log_base=self.log_base,
                exponent_msb=self.exponent_msb,
                exponent_lsb=self.exponent_lsb,
                signed_exponent=self.signed_exponent,
            )

        levels, boundaries, directions = self._level_meta(x)
        x_quant = self.fn.apply(x, levels, boundaries, directions)
        return LNSTensor(
            value=x_quant,
            scale=torch.tensor([1.0], device=x.device, dtype=x.dtype),
            zero_point=None,
            log_base=self.log_base,
            exponent_msb=self.exponent_msb,
            exponent_lsb=self.exponent_lsb,
            signed_exponent=self.signed_exponent,
        )

    def extra_repr(self) -> str:
        return (
            f"log_base={self.log_base}, exp_msb={self.exponent_msb}, exp_lsb={self.exponent_lsb}, "
            f"signed_exponent={self.signed_exponent}, enabled={self.enabled}"
        )

    def _initialize_from_qparams(self, qparams):
        raise NotImplementedError("Observer-based init not implemented for LNSStepQuantizer.")
