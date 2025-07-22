import pytest
import torch
from hatorch.quantizers import StepQuantizer, Step

test_device = "cpu"


def test_init_step():
    with pytest.raises(AssertionError):
        Step(
            levels=torch.tensor([[0], [1], [2]]),
            device=test_device,
        )

    with pytest.raises(AssertionError):
        Step(
            levels=torch.tensor([0, 1, 1]),
            device=test_device,
        )

    with pytest.raises(AssertionError):
        Step(
            levels=torch.tensor([0, 2, 1]),
            device=test_device,
        )


def test_lns_quantizer():
    levels = torch.tensor([-2, -1, 0, 1])
    midpoints = (levels[:-1] + levels[1:]) / 2

    x = torch.tensor(
        [
            -10.0,
            -1.9,
            -1.5,
            -1.4,
            -0.25,
            0.0,
            0.5,
            1.0,
            2.0,
        ]
    )

    q_x = StepQuantizer.apply(x, levels, midpoints)
    q_x_expected = torch.tensor(
        [
            -2.0,
            -2.0,
            -2.0,
            -1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
        ]
    )
    assert torch.equal(q_x, q_x_expected)
