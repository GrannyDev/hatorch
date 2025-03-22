from torchvision.models import GoogLeNet_Weights

from models.model import Model
import torch

class Lenet(Model):
    name = "Lenet"
    recommended_input_size = [224, 224]

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        if pretrained:
            return torch.hub.load('pytorch/vision:v0.10.0', 'googlenet', weights=GoogLeNet_Weights.DEFAULT)
        return torch.hub.load('pytorch/vision:v0.10.0', 'googlenet')