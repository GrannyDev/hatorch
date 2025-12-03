import pytest
import torch

from hatorch.quantizers.int import IntStepQuantizer
from hatorch.quantizers.lns import LNSStepQuantizer
from hatorch.quantizers.step import resolve_step_fn
from hatorch.tensors import IntTensor, LNSTensor


def test_resolve_step_fn_rejects_unknown_backward() -> None:
    with pytest.raises(ValueError, match="backward must be one of"):
        resolve_step_fn("does-not-exist")


def test_int_step_quantizer_quantizes_uniform_levels() -> None:
    quantizer = IntStepQuantizer(
        bit_width=2, signed=True, step_size=0.5, zero_point=0.0
    )
    x = torch.tensor([-1.0, -0.8, -0.75, -0.2, 0.0, 0.24, 0.26, 1.0])

    y = quantizer(x)

    expected = torch.tensor([-1.0, -1.0, -0.5, 0.0, 0.0, 0.0, 0.5, 0.5])
    assert isinstance(y, IntTensor)
    assert torch.allclose(y.value, expected)
    assert torch.allclose(y.scale, torch.tensor(0.5, device=x.device, dtype=x.dtype))
    assert torch.allclose(
        y.zero_point, torch.tensor(0.0, device=x.device, dtype=x.dtype)
    )
    assert y.bit_width == 2
    assert y.signed is True


def test_int_step_quantizer_disabled_passthrough() -> None:
    quantizer = IntStepQuantizer(enabled=False, signed=False)
    x = torch.tensor([1.25, -0.5, 3.0])

    y = quantizer(x)

    assert isinstance(y, IntTensor)
    assert torch.allclose(y.value, x)
    assert torch.allclose(y.scale, torch.tensor(1.0, device=x.device, dtype=x.dtype))
    assert torch.allclose(
        y.zero_point, torch.tensor(0.0, device=x.device, dtype=x.dtype)
    )
    assert y.bit_width is None
    assert y.signed is False


def test_lns_step_quantizer_quantizes_expected_levels() -> None:
    quantizer = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    x = torch.tensor([-3.0, -1.0, -0.4, -0.1, 0.0, 0.3, 0.8, 1.7])

    y = quantizer(x)

    expected = torch.tensor([-1.0, -1.0, -0.5, -0.1250, 0.1250, 0.25, 1.0, 1.0])
    assert isinstance(y, LNSTensor)
    assert torch.allclose(y.value, expected)
    assert torch.allclose(y.scale, torch.tensor([1.0], device=x.device, dtype=x.dtype))
    assert torch.allclose(
        y.zero_point, torch.tensor([0.0], device=x.device, dtype=x.dtype)
    )
    assert y.log_base == 2.0
    assert y.exponent_msb == 1
    assert y.exponent_lsb == 0
    assert y.signed_exponent is False


def test_lns_step_quantizer_signed_exponent_quantizes_levels() -> None:
    quantizer = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=True
    )
    x = torch.tensor([-3.0, -1.6, -1.0, -0.4, -0.1, 0.0, 0.3, 0.8, 1.7, 3.0])

    y = quantizer(x)

    expected = torch.tensor([-2.0, -2.0, -1.0, -0.5, -0.25, 0.25, 0.25, 1.0, 2.0, 2.0])
    assert isinstance(y, LNSTensor)
    assert torch.allclose(y.value, expected)
    assert torch.allclose(y.scale, torch.tensor([1.0], device=x.device, dtype=x.dtype))
    assert torch.allclose(
        y.zero_point, torch.tensor([0.0], device=x.device, dtype=x.dtype)
    )
    assert y.log_base == 2.0
    assert y.exponent_msb == 1
    assert y.exponent_lsb == 0
    assert y.signed_exponent is True


def test_lns_step_quantizer_disabled_preserves_metadata() -> None:
    quantizer = LNSStepQuantizer(
        log_base=3.0,
        exponent_msb=2,
        exponent_lsb=-1,
        signed_exponent=False,
        enabled=False,
    )
    x = torch.tensor([0.2, -0.3])

    y = quantizer(x)

    assert isinstance(y, LNSTensor)
    assert torch.allclose(y.value, x)
    assert torch.allclose(y.scale, torch.tensor([1.0], device=x.device, dtype=x.dtype))
    assert torch.allclose(
        y.zero_point, torch.tensor([0.0], device=x.device, dtype=x.dtype)
    )
    assert y.log_base == 3.0
    assert y.exponent_msb == 2
    assert y.exponent_lsb == -1
    assert y.signed_exponent is False
