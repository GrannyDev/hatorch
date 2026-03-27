"""Helpers for building logarithmic number system (LNS) level sets."""

from typing import Literal

import torch
from torch import Tensor

LnsSignMode = Literal["both", "negative", "positive"]
ExponentSignMode = Literal["int", "uint"]


def lns_levels(
    base: float,
    msb: int,
    lsb: int,
    lns_sign_mode: LnsSignMode = "both",
    exponent_sign_mode: ExponentSignMode = "uint",
    include_zero: bool = False,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """
    Build an LNS codebook as a sorted tensor of representable levels.

    Non-zero values follow:
        (-1)^s * base^(k * 2^lsb)

    where the integer ``k`` is encoded on ``msb - lsb + 1`` bits.

    Args:
        base: LNS base. Must satisfy ``base > 1``.
        msb: Position of the most significant exponent bit.
        lsb: Position of the least significant exponent bit.
        lns_sign_mode: Whether to generate positive, negative or both signs.
        exponent_sign_mode:
            - ``"int"``: ``k`` is a signed integer.
            - ``"uint"``: ``k`` is an unsigned integer and the exponent is ``-k * 2^lsb``.
        include_zero: Whether to insert ``0`` as a dedicated level.
        dtype: Output floating dtype.
        device: Optional output device.

    Returns:
        Sorted 1D tensor containing all representable LNS levels.
    """
    if base <= 1.0:
        raise ValueError("base must be strictly greater than 1.")
    if isinstance(msb, bool) or not isinstance(msb, int):
        raise TypeError("msb must be an integer.")
    if isinstance(lsb, bool) or not isinstance(lsb, int):
        raise TypeError("lsb must be an integer.")
    if msb < lsb:
        raise ValueError("msb must be greater than or equal to lsb.")
    if lns_sign_mode not in {"both", "negative", "positive"}:
        raise ValueError("lns_sign_mode must be one of: 'both', 'negative', 'positive'.")
    if exponent_sign_mode not in {"int", "uint"}:
        raise ValueError("exponent_sign_mode must be one of: 'int', 'uint'.")
    if not torch.empty((), dtype=dtype).is_floating_point():
        raise TypeError("dtype must be a floating-point torch dtype.")

    exponent_bits = msb - lsb + 1
    exponent_step = 2.0 ** lsb

    if exponent_sign_mode == "int":
        k_min = -(2 ** (exponent_bits - 1))
        k_max = 2 ** (exponent_bits - 1) - 1
    else:
        k_min = 0
        k_max = 2**exponent_bits - 1

    k_values = torch.arange(k_min, k_max + 1, dtype=torch.int64, device=device)
    exponents = k_values.to(dtype=dtype)
    if exponent_sign_mode == "uint":
        exponents = -exponents
    exponents = exponents * exponent_step

    base_tensor = torch.as_tensor(base, dtype=dtype, device=device)
    magnitudes = torch.pow(base_tensor, exponents)

    levels: list[Tensor] = []
    if lns_sign_mode in {"both", "negative"}:
        levels.append(-magnitudes)
    if include_zero:
        levels.append(torch.zeros(1, dtype=dtype, device=device))
    if lns_sign_mode in {"both", "positive"}:
        levels.append(magnitudes)

    if not levels:
        raise RuntimeError("No LNS levels were generated.")

    return torch.unique(torch.cat(levels), sorted=True)
