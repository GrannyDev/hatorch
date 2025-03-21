from models.model import Model
import torch

class AlexNet(Model):
    name = "AlexNet"

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        return torch.hub.load('pytorch/vision:v0.10.0', 'alexnet', pretrained=pretrained)