import pytest
import torch

from HATorch.quantizer import SFix, SFixQuantizer


def test_sfix_init():
    with pytest.raises(AssertionError):
        SFix(2, 3)

    with pytest.raises(AssertionError):
        SFix(0, 0)


def test_sfix_bits():
    sfix = SFix(4, 0)
    assert sfix.bits() == 5

    sfix = SFix(1, -6)
    assert sfix.bits() == 8


def test_sfix_quantizer():
    sfix = SFix(2, -2)  # [-4, 3.75]
    x = torch.tensor(
        [
            -4.1,
            -4.0,
            -3.9,
            -3.875,  # middle
            -3.75,
            -3.5,
            -0.125,  # middle
            0,
            0.125,  # middle
            3.625,  # middle
            3.75,
            3.8,
        ]
    )
    q_x = SFixQuantizer.apply(x, *sfix.parameters())
    q_x_expected = torch.tensor(
        [-4.0, -4.0, -4.0, -3.75, -3.75, -3.5, 0, 0, 0.25, 3.75, 3.75, 3.75]
    )
    assert torch.equal(q_x, q_x_expected)


def test_sfix_quantizer_clip():
    sfix = SFix(2, -2)  # [-4, 3.75]
    x = torch.tensor([-(10**3), -10, -4.125, -4.0, 3.75, 3.875, 4.0, 10**3])
    q_x = SFixQuantizer.apply(x, *sfix.parameters())
    q_x_expected = torch.tensor([-4.0, -4.0, -4.0, -4.0, 3.75, 3.75, 3.75, 3.75])
    assert torch.equal(q_x, q_x_expected)

    sfix = SFix(-1, -2)  # [-0.5, 0.25]
    x = torch.tensor([-(10**3), -0.51, -0.5, 0.25, 0.26, 10**3])
    q_x = SFixQuantizer.apply(x, *sfix.parameters())
    q_x_expected = torch.tensor([-0.5, -0.5, -0.5, 0.25, 0.25, 0.25])
    assert torch.equal(q_x, q_x_expected)
