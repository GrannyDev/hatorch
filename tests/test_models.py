import pytest
import torch
from hatorch.models import *

test_device = "cpu"


def test_init_alexnet():
    AlexNet(test_device, pretrained=False, custom_weights_uri=None)
