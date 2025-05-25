import pkgutil
import importlib
import inspect
import pytest
import torch
import os

import hatorch.models
from hatorch.quantizers import LsqWeights
from hatorch.utils import (
    ModelQuantizer,
    QuantizeConfig,
    QuantizedLinear,
    QuantizedConv2d,
)

test_device = "cpu"


def find_subclasses(base_class, package):
    subclasses = []
    package_path = package.__path__
    package_name = package.__name__

    for _, module_name, _ in pkgutil.iter_modules(package_path):
        module = importlib.import_module(f"{package_name}.{module_name}")
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, base_class) and obj is not base_class:
                subclasses.append(obj)

    return subclasses


def compare_models(model1: hatorch.models.Model, model2: hatorch.models.Model):
    for p1, p2 in zip(model1.model.parameters(), model2.model.parameters()):
        if p1.data.ne(p2.data).sum() > 0:
            return True  # Not all parameters are equal
    assert False  # All parameters are equal


@pytest.mark.parametrize("cls", find_subclasses(hatorch.models.Model, hatorch.models))
def test_init_models(cls):
    cls()


# @pytest.mark.parametrize("cls", find_subclasses(hatorch.models.Model, hatorch.models))
# def test_pretrained_weights(cls):
#     signature = inspect.signature(cls.__init__)
#     if "pretrained" in signature.parameters:
#         instance_before_loading = cls(torch.device(test_device), pretrained=False)
#         instance_after_loading = cls(torch.device(test_device), pretrained=True)
#         compare_models(instance_before_loading, instance_after_loading)


def test_custom_weights():
    # Custom weights loading is applied at the model abstract class level
    # Thus testing only one model is enough
    path = (
        os.path.dirname(os.path.abspath(__file__)) + "/squeezenet_trained_cifar10.pth"
    )
    scratch = hatorch.models.Squeezenet(False)
    custom = hatorch.models.Squeezenet(False)
    custom.load_custom_weights(path, test_device)
    compare_models(scratch, custom)


@pytest.mark.parametrize("cls", find_subclasses(hatorch.models.Model, hatorch.models))
def test_layer_replacement(cls):
    model_instance = cls()

    def get_layers(model, layers_to_quantize):
        for name, child in model.named_children():
            get_layers(child, layers_to_quantize)

            if isinstance(child, torch.nn.Linear) or isinstance(child, torch.nn.Conv2d):
                layers_to_quantize.append(child)

    layers_to_quantize = []
    get_layers(model_instance.model, layers_to_quantize)
    nblayers_to_quantize = len(layers_to_quantize)

    quantizer = ModelQuantizer(
        model_instance,
        QuantizeConfig(weight=LsqWeights(2, torch.device(test_device))),
        QuantizeConfig(weight=LsqWeights(4, torch.device(test_device))),
        QuantizeConfig(weight=LsqWeights(6, torch.device(test_device))),
        QuantizeConfig(weight=LsqWeights(8, torch.device(test_device))),
    )
    quantizer.quantize_model()

    quantized_layers = []
    get_layers(model_instance.model, quantized_layers)

    assert len(quantized_layers) == nblayers_to_quantize

    depth = 0
    for layer in quantized_layers:
        assert isinstance(layer, QuantizedLinear) or isinstance(layer, QuantizedConv2d)
        if depth == 0:
            assert layer.quant_weights_params["qn"] == -32
        elif depth == len(quantized_layers) - 1:
            assert layer.quant_weights_params["qn"] == -128
        else:
            if isinstance(layer, QuantizedLinear):
                assert layer.quant_weights_params["qn"] == -2
            else:
                assert layer.quant_weights_params["qn"] == -8
        depth += 1
