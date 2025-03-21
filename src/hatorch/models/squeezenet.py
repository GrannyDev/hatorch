from models.model import Model
import torch

class Squeezenet(Model):
    name = "Squeezenet"

    def get_model(self, pretrained: bool) -> torch.nn.Module:
        return torch.hub.load('pytorch/vision:v0.10.0', 'squeezenet1_1', pretrained=pretrained)