import torchvision.models

from models.model import Model
import torch

class ResNet101(Model):
    name = "ResNet101"
    recommended_input_size = [224, 224]

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        if pretrained:
            return torch.hub.load('pytorch/vision:v0.10.0', 'resnet101', weights=torchvision.models.ResNet101_Weights.DEFAULT)
        return torch.hub.load('pytorch/vision:v0.10.0', 'resnet101')
