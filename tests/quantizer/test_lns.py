import pytest
import torch

from HATorch.quantizer import LNS, LNSQuantizer


def test_sfix_init():
    with pytest.raises(AssertionError):
        LNS(2.0, 2, 3)

    with pytest.raises(AssertionError):
        LNS(2.0, 0, 0)

    with pytest.raises(AssertionError):
        LNS(-1.0, 2, -2)

    with pytest.raises(AssertionError):
        LNS(0.0, 2, -2)


def test_sfix_bits():
    lns = LNS(2.0, 4, 0)
    assert lns.bits() == 6

    lns = LNS(2.0, 1, -6)
    assert lns.bits() == 9


def test_lns_quantizer():
    lns = LNS(2.0, 2, 0)  # [-8, -2^(-4)] U [2^(-4), 8]
    x = torch.tensor(
        [
            -(10**3),
            -9.0,
            -8.0,
            -6.0,  # middle
            -4.0,
            -(2.0 ** (-4.0)),
            0.0,
            2.0 ** (-4.0),
            4.0,
            6.0,  # middle
            8.0,
        ]
    )
    q_x = LNSQuantizer.apply(x, *lns.parameters())
    q_x_expected = torch.tensor(
        [
            -8.0,
            -8.0,
            -8.0,
            -8.0,
            -4.0,
            -(2.0 ** (-4.0)),
            2.0 ** (-4.0),
            2.0 ** (-4.0),
            4.0,
            8.0,
            8.0,
        ]
    )
    assert torch.equal(q_x, q_x_expected)
