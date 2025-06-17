import os
import torch
import pytest

from hatorch.models import Squeezenet

DEVICE = torch.device("cpu")

SQUEEZE_NET_CUSTOM_WEIGHTS_PATH = os.path.join(
    os.path.dirname(__file__), "squeezenet_trained_cifar10.pth"
)


def test_custom_weights_loading():
    # Default (scratch) vs custom-loaded weights
    scratch = Squeezenet(DEVICE)
    custom = Squeezenet(
        DEVICE, pretrained=False, custom_weights_uri=SQUEEZE_NET_CUSTOM_WEIGHTS_PATH
    )
    # Compare parameters
    for p_s, p_c in zip(scratch.model.parameters(), custom.model.parameters()):
        assert not torch.allclose(p_s.data, p_c.data)
