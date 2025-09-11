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
from hatorch.quantizers import BaseQuantizer

DATASET_SIZE = 2

TEST_DEVICE = "cpu"
INPUT_SIZE = (2, 2)
NUM_CLASSES = 3


class DummyQuantizer(BaseQuantizer):
    def __init__(
        self,
    ):
        self.n = 0
        self.min_activ = float("Inf")

    @property
    def quantizer(self) -> torch.autograd.Function:
        return nn.Identity

    def initialize_params(
        self,
        _weights: torch.Tensor,
        _biases: torch.Tensor,
        _channels: int,
        _is_first_layer: bool,
    ) -> dict:
        return {}

    def observe(self, activation: torch.Tensor, ctx):
        self.n += 1
        self.min_activ = min(self.min_activ, torch.min(activation))

    def learnable_params(self) -> dict:
        return {}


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
            weight=DummyQuantizer(),
        ),
        conv_quantizers=QuantizationConfig(
            weight=DummyQuantizer(),
        ),
    )
    quantizer.quantize_model()

    model.set_execution_phase(ExecutionPhase.OBSERVATION)
    model.set_quantization_mode(QuantizationMode.DISABLED)

    X = torch.ones((DATASET_SIZE, 1, *INPUT_SIZE), dtype=torch.float32)
    Y = model.model(X)
    assert model.model.lin._weight_base_quantizer.n == 1
    assert model.model.lin._weight_base_quantizer.min_activ == 1
    assert model.model.conv._weight_base_quantizer.n == 1
    assert model.model.conv._weight_base_quantizer.min_activ == 1

    # Observation values should not change
    model.set_execution_phase(ExecutionPhase.INFERENCE)
    X = torch.ones((DATASET_SIZE, 1, *INPUT_SIZE), dtype=torch.float32)
    Y = model.model(X)
    assert model.model.lin._weight_base_quantizer.n == 1
    assert model.model.lin._weight_base_quantizer.min_activ == 1
    assert model.model.conv._weight_base_quantizer.n == 1
    assert model.model.conv._weight_base_quantizer.min_activ == 1
