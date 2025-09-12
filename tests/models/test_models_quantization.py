import pytest

import torch
import torch.nn as nn

from hatorch.datasets import DatasetName
from hatorch.models import Model
from hatorch.modules import (
    ModelQuantizer,
    QuantizationConfig,
    QuantizedLinear,
    QuantizedConv2d,
    QuantizationMode,
    ExecutionPhase,
)
from hatorch.quantizers import StepExactQuantizer, TIE_BREAK_LEFT, TIE_BREAK_RIGHT

DATASET_SIZE = 2

TEST_DEVICE = "cpu"
INPUT_SIZE = (2, 2)
NUM_CLASSES = 3

STEP_LEVELS = torch.tensor([-2.0, -1.0, 0.0, 1.0])
STEP_BOUNDARIES = (STEP_LEVELS[:-1] + STEP_LEVELS[1:]) / 2
STEP_DIRECTIONS = torch.tensor([TIE_BREAK_LEFT, TIE_BREAK_LEFT, TIE_BREAK_LEFT])


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=1, bias=False)
        nn.init.constant_(self.conv.weight.data, 1.0)
        self.lin = nn.Linear(4 * 2 * 2, NUM_CLASSES, bias=False)
        nn.init.constant_(self.lin.weight.data, 1.0)

    def forward(self, x):
        x = self.conv(x)
        x = torch.flatten(x, 1)
        return self.lin(x)


class DummyModel(Model):
    name = "DummyModel"
    recommended_input_size = INPUT_SIZE
    compatible_datasets = [DatasetName.MNIST]
    default_dataset = DatasetName.MNIST

    def get_model(self, _pretrained: bool) -> torch.nn.Module:
        return _DummyModel()


def test_layer_replacement():
    model = DummyModel()

    quantizer = ModelQuantizer(
        model,
        last_layer_quantizers=QuantizationConfig(
            weight=StepExactQuantizer(STEP_LEVELS, STEP_BOUNDARIES, STEP_DIRECTIONS),
            bias=StepExactQuantizer(STEP_LEVELS, STEP_BOUNDARIES, STEP_DIRECTIONS),
        ),
        conv_quantizers=QuantizationConfig(
            activation=StepExactQuantizer(
                STEP_LEVELS, STEP_BOUNDARIES, STEP_DIRECTIONS
            ),
            output=StepExactQuantizer(STEP_LEVELS, STEP_BOUNDARIES, STEP_DIRECTIONS),
        ),
    )
    quantizer.quantize_model()

    inner_model = model.model

    # model.conv is now QuantizedConv2d
    assert isinstance(inner_model.conv, QuantizedConv2d)
    assert inner_model.conv._weight_quantizer is None
    assert inner_model.conv._bias_quantizer is None

    # model.lin is now QuantizedLinear
    assert isinstance(inner_model.lin, QuantizedLinear)
    assert inner_model.lin._activation_quantizer is None
    assert inner_model.lin._output_quantizer is None


def test_quantization_mode():
    model = DummyModel()

    quantizer = ModelQuantizer(
        model,
        last_layer_quantizers=QuantizationConfig(
            output=StepExactQuantizer(STEP_LEVELS, STEP_BOUNDARIES, STEP_DIRECTIONS),
        ),
    )
    quantizer.quantize_model()
    model.set_execution_phase(ExecutionPhase.INFERENCE)

    model.set_quantization_mode(QuantizationMode.ENABLED)
    X = torch.ones((DATASET_SIZE, 1, *INPUT_SIZE), dtype=torch.float32)
    Y = model.model(X)
    Y_expected = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    assert torch.equal(Y, Y_expected)

    model.set_quantization_mode(QuantizationMode.DISABLED)
    X = torch.ones((DATASET_SIZE, 1, *INPUT_SIZE), dtype=torch.float32)
    Y = model.model(X)
    Y_expected = torch.tensor([[16.0, 16.0, 16.0], [16.0, 16.0, 16.0]])
    assert torch.equal(Y, Y_expected)
