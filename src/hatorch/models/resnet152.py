import torchvision.models

from hatorch.datasets import DatasetName
from .model import Model
import torch

class ResNet152(Model):
    name = "ResNet152"
    compatible_datasets = [DatasetName.IMAGENET1K]
    default_dataset = DatasetName.IMAGENET1K

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        if pretrained:
            return torch.hub.load('pytorch/vision:v0.10.0', 'resnet152', weights=torchvision.models.ResNet152_Weights.DEFAULT)
        return torchvision.models.resnet152()
