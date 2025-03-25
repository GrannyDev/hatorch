import torchvision.models

from models.model import Model
import torch

class MobileNet(Model):
    name = "MobileNet"
    recommended_input_size = [224, 224]

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        if pretrained:
            return torch.hub.load('pytorch/vision:v0.10.0', 'mobilenet_v2', weights=torchvision.models.MobileNet_V2_Weights.DEFAULT)
        return torch.hub.load('pytorch/vision:v0.10.0', 'mobilenet_v2')