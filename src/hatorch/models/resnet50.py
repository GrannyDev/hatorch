import torchvision.models
from pytorchcv.model_provider import get_model as ptcv_get_model

from hatorch.datasets import DatasetName
from .model import Model
import torch

class ResNet50(Model):
    name = "ResNet50"
    compatible_datasets = [DatasetName.IMAGENET1K]
    default_dataset = DatasetName.IMAGENET1K

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        if pretrained:
            return torch.hub.load('pytorch/vision:v0.10.0', 'resnet34',
                                  weights=torchvision.models.ResNet50_Weights.DEFAULT)
        return torchvision.models.resnet34()
