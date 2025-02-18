import pytest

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