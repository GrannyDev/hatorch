from models.model import Model
import torch

class Lenet(Model):
    name = "Lenet"

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        return torch.hub.load('pytorch/vision:v0.10.0', 'googlenet', pretrained=pretrained)