import torch

from hatorch.quantizers.autograd.lsq_step_driven_quantizer import LsqStepDrivenQuantizer


def test_step_driven_quantizer_uses_explicit_rounding_limits():
    targets = torch.tensor(
        [-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19],
        dtype=torch.float32,
    )
    rounding_limits = torch.tensor(
        [float("-inf"), -17, -10, -7, -5.5, -4, -2.5, -1.5, -0.5, 0.5, 1.5, 3, 4.5, 6, 9, 15, 20, float("inf")],
        dtype=torch.float32,
    )
    x = torch.tensor([-30.0, -16.0, -9.0, -5.25, -2.7, 0.0, 2.9, 10.0, 16.0], dtype=torch.float32)

    quantized = LsqStepDrivenQuantizer.apply(
        x,
        torch.tensor(1.0),
        torch.tensor(0.0),
        targets,
        rounding_limits,
        -20,
        19,
    )

    expected = torch.tensor([-20.0, -13.0, -8.0, -5.0, -3.0, 0.0, 2.0, 12.0, 19.0], dtype=torch.float32)
    assert torch.equal(quantized, expected)


def test_step_driven_quantizer_defaults_to_midpoint_rounding_without_limits():
    targets = torch.tensor([-2.0, 0.0, 5.0], dtype=torch.float32)
    x = torch.tensor([-1.1, 1.9], dtype=torch.float32)

    quantized = LsqStepDrivenQuantizer.apply(
        x,
        torch.tensor(1.0),
        torch.tensor(0.0),
        targets,
        None,
        -2,
        5,
    )

    assert torch.equal(quantized, torch.tensor([-2.0, 0.0], dtype=torch.float32))
