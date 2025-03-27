import torchvision.models
from pytorchcv.model_provider import get_model as ptcv_get_model

from .model import Model
import torch

class ResNet20Cifar(Model):
    name = "ResNet20"
    recommended_input_size = [32, 32]

    def __init__(self, device: torch.device, pretrained: bool = False, is_cifar_100: bool = False):
        self.is_cifar_100 = is_cifar_100
        super().__init__(device, pretrained)

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        model_name = "resnet20_cifar100" if self.is_cifar_100 else "resnet20_cifar10"
        return ptcv_get_model(model_name, pretrained=pretrained)
