# test_models_init.py
import pytest
import torch

from hatorch.models import (
    AlexNet,
    Lenet,
    GoogLeNet,
    Squeezenet,
    MobileNet,
    ResNet18,
    ResNet20,
    ResNet34,
    ResNet50,
    ResNet101,
    ResNet152,
    ResNet56,
)

DEVICE = torch.device("cpu")

MODEL_CLASSES = [
    AlexNet,
    Lenet,
    GoogLeNet,
    Squeezenet,
    MobileNet,
    ResNet18,
    ResNet20,
    ResNet34,
    ResNet50,
    ResNet101,
    ResNet152,
    ResNet56,
]


@pytest.mark.parametrize("ModelClass", MODEL_CLASSES)
def test_model_initialization(ModelClass):
    # Ensure each model can be constructed without errors
    model = ModelClass(DEVICE)
    assert model is not None
