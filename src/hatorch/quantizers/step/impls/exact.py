import torch
from torch import Tensor

from hatorch.quantizers import BaseQuantizer
from hatorch.quantizers.step.autograd import StepPWL, StepSTE, StepMAD
from hatorch.quantizers.step.utils import _validate_lbd, _ensure_directions01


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
    ):
        if backward not in _BACKWARD:
            raise ValueError(f"backward must be one of {list(_BACKWARD.keys())}")
        _validate_lbd(levels, boundaries, directions)
        _ensure_directions01(directions)

        # Store as given; the caller will decide parameters vs buffers.
        # For numerical stability, align directions dtype with levels.
        self.levels = levels
        self.boundaries = boundaries
        self.directions = directions.to(levels.dtype)

        self.fn = _BACKWARD[backward]

    @property
    def quantizer(self) -> torch.autograd.Function:
        # Return the autograd.Function class; caller will use .apply(...)
        return self.fn

    def initialize_params(
        self,
        weights: Tensor,
        biases: Tensor,
        channels: int,
        is_first_layer: bool,
    ) -> dict:
        # Nothing adaptive here; just hand back the metadata tensors
        return {
            "levels": self.levels,
            "boundaries": self.boundaries,
            "directions": self.directions,
        }

    def learnable_params(self) -> dict:
        # All fixed for StepExact
        return {"levels": False, "boundaries": False, "directions": False}
