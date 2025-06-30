import pytest
import torch
from hatorch.quantizers import Generic

test_device = "cpu"


def test_init_generic():
    with pytest.raises(AssertionError):
        levels = torch.Tensor([[0], [1], [2], [3]])
        Generic(levels, torch.device(test_device))

    levels = torch.Tensor([0, 1, 2, 3])
    Generic(levels, torch.device(test_device))


def test_generic_quantizer():
    levels = torch.Tensor([-4, -2, -1, -0.5, 0, 0.5, 1, 2])
    generic_nb_fmt = Generic(levels, torch.device(test_device))
    generic_constants = generic_nb_fmt.initialize_params(torch.empty(0), torch.empty(0))
    min_level = generic_constants["min_level"]
    max_level = generic_constants["max_level"]
    levels = generic_constants["levels"]

    x = torch.tensor(
        [
            -5.0,  # below min -> clamp to -4
            -2.6,  # nearest to -2
            -0.8,  # nearest to -1
            -0.26,  # nearest to -0.5
            -0.1,  # nearest to 0
            0.3,  # nearest to 0.5
            1.4,  # nearest to 1
            1.7,  # nearest to 2
            3.0,  # above max -> clamp to 2
        ]
    )

    q_x = generic_nb_fmt.quantizer.apply(x, min_level, max_level, levels)
    q_x_expected = torch.tensor([-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 2.0])
    assert torch.equal(q_x, q_x_expected)
