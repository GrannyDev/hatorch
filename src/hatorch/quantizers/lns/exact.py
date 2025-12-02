from typing import Optional, Union

import torch
from torch import Tensor

from hatorch.quantizers.autograd import StepSTE, StepMAD, StepPWL
from hatorch.quantizers import BaseQuantizer
from hatorch.tensors import LNSTensor

_BACKWARD = {
    "STE": StepSTE,
    "PWL": StepPWL,
    "MAD": StepMAD,
}


class LNSQuantizer(BaseQuantizer):
    def __init__(
        self,
        log_base: float = 2.0,
        exponent_msb: int = -1,
        exponent_lsb: int = -3,
        signed_exponent: bool = False,
        is_activation: bool = False,
        symmetric: bool = True,
        per_channel: bool = False,
        num_channels: Optional[int] = None,
        enabled: bool = True,
        backward: "str" = "STE",
    ):
        if backward not in _BACKWARD:
            raise ValueError(f"backward must be one of {list(_BACKWARD.keys())}")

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
        self.fn = _BACKWARD[backward]
        self.lns_levels = self._init_buckets(
            log_base, exponent_msb, exponent_lsb, signed_exponent
        )
        self.boundaries = (self.lns_levels[1:] + self.lns_levels[:-1]) / 2.0
        self.directions = torch.ones_like(self.boundaries)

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

    def forward(self, x: Union[Tensor, LNSTensor]) -> LNSTensor:  # type: ignore
        if isinstance(x, LNSTensor):
            # TODO: Implement logic for faster conversion
            x = x.value

        if not self.enabled:
            # Return as QuantTensor with identity quantization
            return LNSTensor(
                value=x,
                scale=torch.tensor([1.0]),
                zero_point=None,
                log_base=self.log_base,
                exponent_msb=self.exponent_msb,
                exponent_lsb=self.exponent_lsb,
                signed_exponent=self.signed_exponent,
            )

        x_quant = self.fn.apply(x, self.lns_levels, self.boundaries, self.directions)
        return LNSTensor(
            value=x_quant,
            scale=torch.tensor([1.0]),
            zero_point=None,
            log_base=self.log_base,
            exponent_msb=self.exponent_msb,
            exponent_lsb=self.exponent_lsb,
            signed_exponent=self.signed_exponent,
        )
