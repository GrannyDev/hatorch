"""Shared utilities for step quantizers."""

from typing import Dict, Type

from torch.autograd import Function

from hatorch.quantizers.autograd import StepMAD, StepPWL, StepSTE

# Mapping from human-friendly backward choice to autograd Function.
STEP_BACKWARD: Dict[str, Type[Function]] = {
    "STE": StepSTE,
    "PWL": StepPWL,
    "MAD": StepMAD,
}


def resolve_step_fn(name: str) -> Type[Function]:
    """
    Return the autograd Function implementing the selected backward.

    Args:
        name: Backward name (case-insensitive): ``STE``, ``PWL`` or ``MAD``.

    Raises:
        ValueError: If an unknown name is provided.
    """
    try:
        return STEP_BACKWARD[name.upper()]
    except KeyError as err:
        raise ValueError(f"backward must be one of {list(STEP_BACKWARD.keys())}") from err
