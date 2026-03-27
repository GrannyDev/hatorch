import math

import pytest
import torch

from hatorch.utils import lns_levels


def test_lns_levels_uint_both_without_zero():
    levels = lns_levels(
        base=2.0,
        msb=1,
        lsb=0,
        lns_sign_mode="both",
        exponent_sign_mode="uint",
    )

    expected = torch.tensor([-1.0, -0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 1.0])
    assert torch.equal(levels, expected)


def test_lns_levels_uint_both_with_zero():
    levels = lns_levels(
        base=2.0,
        msb=1,
        lsb=0,
        lns_sign_mode="both",
        exponent_sign_mode="uint",
        include_zero=True,
    )

    expected = torch.tensor([-1.0, -0.5, -0.25, -0.125, 0.0, 0.125, 0.25, 0.5, 1.0])
    assert torch.equal(levels, expected)


def test_lns_levels_int_positive_with_fractional_exponents():
    levels = lns_levels(
        base=2.0,
        msb=0,
        lsb=-1,
        lns_sign_mode="positive",
        exponent_sign_mode="int",
    )

    expected = torch.tensor([0.5, 1.0 / math.sqrt(2.0), 1.0, math.sqrt(2.0)], dtype=torch.float32)
    assert torch.allclose(levels, expected)


def test_lns_levels_negative_only():
    levels = lns_levels(
        base=2.0,
        msb=1,
        lsb=0,
        lns_sign_mode="negative",
        exponent_sign_mode="uint",
    )

    expected = torch.tensor([-1.0, -0.5, -0.25, -0.125])
    assert torch.equal(levels, expected)


def test_lns_levels_validation():
    with pytest.raises(ValueError, match="strictly greater than 1"):
        lns_levels(base=1.0, msb=1, lsb=0)

    with pytest.raises(ValueError, match="greater than or equal to lsb"):
        lns_levels(base=2.0, msb=-1, lsb=0)

    with pytest.raises(ValueError, match="lns_sign_mode"):
        lns_levels(base=2.0, msb=1, lsb=0, lns_sign_mode="invalid")

    with pytest.raises(ValueError, match="exponent_sign_mode"):
        lns_levels(base=2.0, msb=1, lsb=0, exponent_sign_mode="invalid")

    with pytest.raises(TypeError, match="floating-point"):
        lns_levels(base=2.0, msb=1, lsb=0, dtype=torch.int64)
