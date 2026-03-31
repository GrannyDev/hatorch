import torch
from unittest.mock import patch

from hatorch.quantizers.lsq import LsqQuantizer
from hatorch.quantizers.autograd.lsq_step_driven_quantizer import LsqStepDrivenQuantizer
from hatorch.quantizers.autograd.lsq_learnable_codebook_quantizer import LsqLearnableCodebookQuantizer


def _build_auto_quantizer(learnable_codebook: bool) -> LsqQuantizer:
    return LsqQuantizer(
        is_activation=False,
        symmetric=True,
        per_channel=False,
        bit_width=4,
        auto_determine_weights=4,
        auto_determine_weights_min=-8,
        auto_determine_weights_max=7,
        auto_determine_weights_learnable_codebook=learnable_codebook,
    )


def test_auto_learnable_codebook_uses_dedicated_autograd_quantizer():
    quantizer = _build_auto_quantizer(learnable_codebook=True)
    x = torch.randn(64)
    bit_width_id_before = id(quantizer.bit_width)

    with patch("hatorch.quantizers.lsq.LsqLearnableCodebookQuantizer.apply", wraps=LsqLearnableCodebookQuantizer.apply) as learnable_apply:
        quantizer(x)

    assert learnable_apply.called
    assert isinstance(quantizer.bit_width, torch.nn.Parameter)
    assert quantizer.bit_width.requires_grad is True
    assert id(quantizer.bit_width) == bit_width_id_before


def test_learnable_codebook_starts_with_integer_codes():
    quantizer = _build_auto_quantizer(learnable_codebook=True)
    assert torch.equal(quantizer.bit_width.detach(), torch.round(quantizer.bit_width.detach()))


def test_auto_non_learnable_codebook_uses_step_driven_quantizer():
    quantizer = _build_auto_quantizer(learnable_codebook=False)
    x = torch.randn(64)

    with patch("hatorch.quantizers.lsq.LsqStepDrivenQuantizer.apply", wraps=LsqStepDrivenQuantizer.apply) as step_apply:
        quantizer(x)

    assert step_apply.called


def test_manual_non_uniform_codebook_forwards_rounding_limits_to_step_quantizer():
    targets = torch.tensor([-3.0, -1.0, 0.0, 2.0], dtype=torch.float32)
    rounding_limits = torch.tensor([float("-inf"), -2.0, -0.5, 0.5, 3.0, float("inf")], dtype=torch.float32)
    quantizer = LsqQuantizer(
        is_activation=False,
        symmetric=True,
        per_channel=False,
        bit_width=targets,
        rounding_limits=rounding_limits,
    )
    x = torch.randn(64)

    with patch("hatorch.quantizers.lsq.LsqStepDrivenQuantizer.apply", wraps=LsqStepDrivenQuantizer.apply) as step_apply:
        quantizer(x)

    assert step_apply.called
    assert torch.equal(step_apply.call_args.args[4], rounding_limits)


def test_extra_repr_displays_fp_and_rounded_codebook_without_duplication():
    quantizer = _build_auto_quantizer(learnable_codebook=True)
    repr_str = quantizer.extra_repr()

    assert "bit_width=learnable_codebook" in repr_str
    assert "codebook_fp=" in repr_str
    assert "codebook_rounded=" in repr_str


def test_learnable_codebook_parameter_updates_with_optimizer_step():
    quantizer = _build_auto_quantizer(learnable_codebook=True)
    optimizer = torch.optim.SGD(quantizer.parameters(), lr=0.01)

    x = torch.tensor([-7.0, -1.5, -0.1, 0.2, 2.0, 6.8], dtype=torch.float32)
    before = quantizer.bit_width.detach().clone()

    y = quantizer(x)
    loss = y.value.sum()
    loss.backward()
    optimizer.step()

    after = quantizer.bit_width.detach()
    assert not torch.equal(before, after)
