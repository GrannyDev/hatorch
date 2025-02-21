import pytest
import torch

from HATorch.quantizer import ScaledInt, ScaledIntQuantizer


def test_scaled_int_init():
    with pytest.raises(AssertionError):
        ScaledInt(-1.0, 3)

    with pytest.raises(AssertionError):
        ScaledInt(0.0, 3)

    with pytest.raises(AssertionError):
        ScaledInt(1.0, -3)

    with pytest.raises(AssertionError):
        ScaledInt(1.0, 0)


def test_scaled_int_bits():
    s_int = ScaledInt(1.0, 4)
    assert s_int.bits() == 4

    s_int = ScaledInt(2.0, 8)
    assert s_int.bits() == 8


def test_scaled_int_quantizer_clip():
    s_int = ScaledInt(1.0, 4)  # [-8, 7]
    x = torch.tensor([-(10**3), -9.0, -8.0, 7.0, 8.0, 10**3])
    q_x = ScaledIntQuantizer.apply(x, *s_int.parameters())
    q_x_expected = torch.tensor([-8.0, -8.0, -8.0, 7.0, 7.0, 7.0])
    assert torch.equal(q_x, q_x_expected)

    s_int = ScaledInt(0.5, 4)  # [-4, 3.5]
    x = torch.tensor([-(10**3), -9.0, -8.0, -4.0, 3.5, 7.0, 8.0, 10**3])
    q_x = ScaledIntQuantizer.apply(x, *s_int.parameters())
    q_x_expected = torch.tensor([-4.0, -4.0, -4.0, -4.0, 3.5, 3.5, 3.5, 3.5])
    assert torch.equal(q_x, q_x_expected)


def test_lns_quantizer():
    s_int = ScaledInt(1.0, 4)  # [-8, 7]
    x = torch.tensor(
        [
            -9.0,
            -8.0,
            -6.5,  # middle
            0.0,
            0.4999,
            0.5,  # middle
            0.5001,
            7.0,
            8.0,
        ]
    )
    q_x = ScaledIntQuantizer.apply(x, *s_int.parameters())
    q_x_expected = torch.tensor(
        [
            -8.0,
            -8.0,
            -6.0,
            0.0,
            0.0,
            1.0,
            1.0,
            7.0,
            7.0,
        ]
    )
    assert torch.equal(q_x, q_x_expected)

    s_int = ScaledInt(0.5, 3)  # [-2.0, 1.5]
    x = torch.tensor(
        [
            -4.0,
            -2.0,
            0.0,
            0.2499,
            0.25,  # middle
            0.25001,
            1.5,
            2.0,
        ]
    )
    q_x = ScaledIntQuantizer.apply(x, *s_int.parameters())
    q_x_expected = torch.tensor(
        [
            -2.0,
            -2.0,
            0.0,
            0.0,
            0.5,
            0.5,
            1.5,
            1.5,
        ]
    )
    assert torch.equal(q_x, q_x_expected)
