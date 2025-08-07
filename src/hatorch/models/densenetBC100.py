from pytorchcv.model_provider import get_model as ptcv_get_model

from .model import Model
import torch

class DenseNetBC100(Model):
    name = "DenseNet-BC-100"
    recommended_input_size = [32, 32]

    def __init__(self, device: torch.device, pretrained: bool = False, is_cifar_100: bool = False):
        self.is_cifar_100 = is_cifar_100
        super().__init__(device, pretrained)

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        model_name = "densenet40_k12_bc_cifar100"
        return ptcv_get_model(model_name, pretrained=pretrained)
