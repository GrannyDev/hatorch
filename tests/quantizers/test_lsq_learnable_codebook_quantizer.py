import torch

from hatorch.quantizers.autograd.lsq_learnable_codebook_quantizer import (
    LsqLearnableCodebookQuantizer,
)


def test_forward_rounds_selected_floating_codebook_values():
    x = torch.tensor([-0.9, 0.21, 1.49], dtype=torch.float32)
    scale = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    zp = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([-1.2, 0.2, 1.6], dtype=torch.float32, requires_grad=True)

    y = LsqLearnableCodebookQuantizer.apply(x, scale, zp, targets, -8, 7)

    # nearest targets: [-1.2, 0.2, 1.6] -> rounded output: [-1, 0, 2]
    expected = torch.tensor([-1.0, 0.0, 2.0], dtype=torch.float32)
    assert torch.equal(y, expected)


def test_backward_propagates_gradients_to_selected_codebook_values():
    x = torch.tensor([0.18, 0.22, 0.25], dtype=torch.float32, requires_grad=True)
    scale = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    zp = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([-1.2, 0.2, 1.6], dtype=torch.float32, requires_grad=True)

    y = LsqLearnableCodebookQuantizer.apply(x, scale, zp, targets, -8, 7)
    y.backward(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))

    # all samples select code 0.2 (index 1), so all gradient accumulates there
    expected_targets_grad = torch.tensor([0.0, 6.0, 0.0], dtype=torch.float32)
    assert torch.equal(targets.grad, expected_targets_grad)
