import pkgutil
import importlib
import inspect
import pytest
import torch
import os

import hatorch.models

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

def compare_models(model1 : hatorch.models.Model, model2 : hatorch.models.Model):
    for p1, p2 in zip(model1.model.parameters(), model2.model.parameters()):
        if p1.data.ne(p2.data).sum() > 0:
            return True # Not all parameters are equal
    assert False # All parameters are equal

@pytest.mark.parametrize("cls", find_subclasses(hatorch.models.Model, hatorch.models))
def test_init_models(cls):
    cls(torch.device(test_device))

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
    path = os.path.dirname(os.path.abspath(__file__)) + "/squeezenet_trained_cifar10.pth"
    scratch = hatorch.models.Squeezenet(torch.device(test_device))
    custom = hatorch.models.Squeezenet(torch.device(test_device), False, path)
    compare_models(scratch, custom)

