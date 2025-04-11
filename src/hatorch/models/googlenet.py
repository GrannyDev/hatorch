import torchvision.models

from .model import Model
import torch

class GoogLeNet(Model):
    name = "GoogLeNet"
    recommended_input_size = [224, 224]

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        if pretrained:
            return torch.hub.load('pytorch/vision', 'googlenet', weights=torchvision.models.GoogLeNet_Weights.DEFAULT)
        return torchvision.models.googlenet()