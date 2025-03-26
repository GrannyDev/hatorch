import torchvision.models
from pytorchcv.model_provider import get_model as ptcv_get_model

from .model import Model
import torch

class ResNet20(Model):
    name = "ResNet20"
    recommended_input_size = [32, 32]

    def __init__(self, device: torch.device, pretrained: bool = False, is_for_cifar: bool = False):
        self.is_for_cifar = is_for_cifar
        super().__init__(device, pretrained)

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        model_name = "resnet20" if not self.is_for_cifar else "resnet20_cifar10" #TODO
        if self.is_for_cifar:
            return ptcv_get_model(model_name, pretrained=pretrained)
        return ptcv_get_model(model_name, pretrained=pretrained)
