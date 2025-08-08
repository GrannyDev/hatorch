import pytest
import torch
from hatorch.quantizers import StepQuantizerSTE, StepQuantizerPW, Step
from hatorch.quantizers.step import TIE_BREAK_LEFT, TIE_BREAK_RIGHT

test_device = "cpu"


def test_value_error_init_step():
    # levels not 1-D
    with pytest.raises(ValueError) as ex:
        Step(
            levels=torch.tensor([[0], [1], [2]]),
            boundaries=torch.tensor([0.5, 1.5]),
            directions=torch.tensor([TIE_BREAK_RIGHT, TIE_BREAK_LEFT]),
        )
    assert "Expected levels to be 1-D" in str(ex.value)

    # boundaries not 1-D
    with pytest.raises(ValueError) as ex:
        Step(
            levels=torch.tensor([0, 1, 2]),
            boundaries=torch.tensor([[0.5, 1.5]]),
            directions=torch.tensor([TIE_BREAK_RIGHT, TIE_BREAK_LEFT]),
        )
    assert "Expected boundaries to be 1-D" in str(ex.value)

    # directions not 1-D
    with pytest.raises(ValueError) as ex:
        Step(
            levels=torch.tensor([0, 1, 2]),
            boundaries=torch.tensor([0.5, 1.5]),
            directions=torch.tensor([[TIE_BREAK_RIGHT, TIE_BREAK_LEFT]]),
        )
    assert "Expected directions to be 1-D" in str(ex.value)

    # boundaries length mismatch
    with pytest.raises(ValueError) as ex:
        Step(
            levels=torch.tensor([0, 1, 2]),
            boundaries=torch.tensor([0.5]),
            directions=torch.tensor([TIE_BREAK_RIGHT]),
        )
    assert "boundaries length must be levels length minus one" in str(ex.value)

    # directions shape mismatch (!= boundaries.shape)
    with pytest.raises(ValueError) as ex:
        Step(
            levels=torch.tensor([0, 1, 2]),
            boundaries=torch.tensor([0.5, 1.5]),
            directions=torch.tensor(
                [TIE_BREAK_RIGHT, TIE_BREAK_LEFT, TIE_BREAK_RIGHT]
            ),  # 3 vs 2
        )
    assert "directions shape must match boundaries shape" in str(ex.value)

    # boundaries not increasing
    with pytest.raises(ValueError) as ex:
        Step(
            levels=torch.tensor([0, 1, 2]),
            boundaries=torch.tensor([1.5, 0.5]),
            directions=torch.tensor([TIE_BREAK_RIGHT, TIE_BREAK_LEFT]),
        )
    assert "Boundaries tensor must be strictly increasing" in str(ex.value)


def test_forward_step_quantizer_1():
    levels = torch.tensor([0.0, 1.0, 2.0], device=test_device)
    boundaries = torch.tensor([0.5, 1.5], device=test_device)
    # directions = [TIE_BREAK_LEFT, TIE_BREAK_RIGHT] means:
    # – at x == 0.5, tie goes left : 0.0
    # – at x == 1.5, tie goes right : 2.0
    directions = torch.tensor([TIE_BREAK_LEFT, TIE_BREAK_RIGHT], device=test_device)

    # Input includes values below, equal to, between, and above boundaries
    x = torch.tensor([-1.0, 0.5, 0.7, 1.5, 1.2, 2.0], device=test_device)
    expected = torch.tensor([0.0, 0.0, 1.0, 2.0, 1.0, 2.0], device=test_device)

    # Run through the Function interface
    out = StepQuantizerSTE.apply(x, levels, boundaries, directions)
    assert torch.allclose(out, expected), f"got {out}, expected {expected}"


def test_forward_step_quantizer_2():
    # Basic forward quantization with two boundaries:
    levels = torch.tensor([-1.0, 0.0, 1.0], device=test_device)
    boundaries = torch.tensor([-0.1, 0.9], device=test_device)
    directions = torch.tensor([TIE_BREAK_RIGHT, TIE_BREAK_LEFT], device=test_device)

    x = torch.tensor([-2.0, -0.5, -0.1, 0.0, 0.5, 0.9, 1.0], device=test_device)
    expected = torch.tensor([-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0], device=test_device)

    out = StepQuantizerSTE.apply(x, levels, boundaries, directions)
    assert torch.allclose(out, expected), f"got {out}, expected {expected}"


def test_backward_ste():
    # STE should pass gradients straight through (grad_input = upstream grad everywhere)
    levels = torch.tensor([0.0, 1.0], device=test_device)
    boundaries = torch.tensor([0.5], device=test_device)
    directions = torch.tensor([TIE_BREAK_RIGHT], device=test_device)

    x = torch.tensor([-1.0, 0.3, 0.5, 0.8, 2.0], device=test_device, requires_grad=True)

    # forward + sum to get scalar loss
    q = StepQuantizerSTE.apply(x, levels, boundaries, directions)
    loss = q.sum()
    loss.backward()

    # all gradients should be 1
    assert torch.allclose(
        x.grad, torch.ones_like(x), atol=0, rtol=0
    ), f"STE grad should be 1 everywhere, got {x.grad}"


def test_backward_pw():
    # PW should zero out gradients for x outside the [boundaries[0], boundaries[-1]] interval
    levels = torch.tensor([0.0, 1.0, 2.0], device=test_device)
    boundaries = torch.tensor([0.5, 1.5], device=test_device)
    directions = torch.tensor([TIE_BREAK_LEFT, TIE_BREAK_RIGHT], device=test_device)

    # test values below, at, between, and above the boundaries
    x = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0], device=test_device, requires_grad=True)

    q = StepQuantizerPW.apply(x, levels, boundaries, directions)
    loss = q.sum()
    loss.backward()

    # build expected mask: gradients only where 0.5 <= x <= 1.5
    in_range = (x >= boundaries[0]) & (x <= boundaries[-1])
    expected_grad = in_range.to(torch.float32)

    assert torch.allclose(
        x.grad, expected_grad, atol=0, rtol=0
    ), f"PW grad should be {expected_grad.tolist()}, got {x.grad.tolist()}"
