import torchvision.models

from models.model import Model
import torch

class Squeezenet(Model):
    name = "Squeezenet"
    recommended_input_size = [224, 224]

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        if pretrained:
            return torch.hub.load('pytorch/vision:v0.10.0', 'squeezenet1_1', weights=torchvision.models.SqueezeNet1_1_Weights.DEFAULT)
        return torch.hub.load('pytorch/vision:v0.10.0', 'squeezenet1_1')
