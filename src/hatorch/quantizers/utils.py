import torch
from torch import Tensor

__all__ = [
    "TIE_BREAK_LEFT",
    "TIE_BREAK_RIGHT",
]

TIE_BREAK_LEFT: bool = False
TIE_BREAK_RIGHT: bool = True


def _validate_lbd(levels: Tensor, boundaries: Tensor, directions: Tensor) -> None:
    """Validate 1-D shapes and ordering for step quantizer metadata."""
    if levels.dim() != 1:
        raise ValueError("levels must be 1-D")
    if boundaries.dim() != 1:
        raise ValueError("boundaries must be 1-D")
    if boundaries.numel() != levels.numel() - 1:
        raise ValueError("len(boundaries) must be len(levels)-1")
    if directions.dim() != 1:
        raise ValueError("directions must be 1-D")
    if directions.shape != boundaries.shape:
        raise ValueError("directions must match boundaries shape")
    if not torch.all(torch.diff(boundaries) > 0):
        raise ValueError("boundaries must be strictly increasing")


def _forward_bucketize_tie(
    x: Tensor, levels: Tensor, boundaries: Tensor, directions: Tensor
) -> Tensor:
    """
    Core step-quantizer: bucketize + tie-break + index into levels.

    - bucket index i ∈ [0, K-1] via torch.bucketize over K-1 boundaries
    - tie-break: for x == boundary_j, shift index by directions[j] ∈ {TIE_BREAK_LEFT, TIE_BREAK_RIGHT}
    """
    idx = torch.bucketize(x, boundaries, right=False)  # same as searchsorted
    ties = x.unsqueeze(-1) == boundaries  # [..., K-1] boolean
    # directions should be numeric 0/1, same dtype as levels for safe math
    idx_shift = (ties * directions).sum(dim=-1).to(dtype=idx.dtype)
    return levels[idx + idx_shift]


def _ensure_directions01(directions: Tensor) -> None:
    """
    Assert that 'directions' only contains TIE_BREAK_LEFT/TIE_BREAK_RIGHT values (any dtype).
    Raises ValueError otherwise.
    """
    unique = torch.unique(directions)
    if unique.numel() > 2 or not torch.all(
        (unique == TIE_BREAK_LEFT) | (unique == TIE_BREAK_RIGHT)
    ):
        raise ValueError(
            "directions must contain only {TIE_BREAK_LEFT, TIE_BREAK_RIGHT}"
        )
