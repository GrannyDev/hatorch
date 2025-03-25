import torchvision.models

from models.model import Model
import torch

class AlexNet(Model):
    name = "AlexNet"
    recommended_input_size = [224, 224]

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        if pretrained:
            return torch.hub.load('pytorch/vision:v0.10.0', 'alexnet', weights=torchvision.models.AlexNet_Weights.DEFAULT)
        return torch.hub.load('pytorch/vision:v0.10.0', 'alexnet')