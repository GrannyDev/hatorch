from models.model import Model
import torch

class ResNet18(Model):
    name = "MobileNet"

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        return torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=pretrained)