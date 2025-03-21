from abc import ABC, abstractmethod
from typing import Optional, Dict
import torch

class Model(ABC):
    @property
    @abstractmethod
    def name(self):
        pass

    def __init__(self, device: torch.device, pretrained: Optional[bool] = False, custom_weights_uri: Optional[str] = None):
        self.device = device
        self.model = self.get_model(pretrained)
        if custom_weights_uri:
            self.load_custom_weights(custom_weights_uri)

        if pretrained:
            print(f"{self.name} model loaded with pretrained weights on {self.device}")
        elif custom_weights_uri:
            print(f"{self.name} model loaded with custom weights on {self.device}")
        else :
            print(f"{self.name} model loaded with uninitialized weights on {self.device}")


    @abstractmethod
    def get_model(self, pretrained: bool) -> torch.nn.Module:
        pass

    def load_custom_weights(self, custom_weights_uri: str) -> None:
        print("Loading custom weights from:", custom_weights_uri)
        state_dict: Dict[str, torch.Tensor] = torch.load(custom_weights_uri, map_location=self.device)
        self.model.load_state_dict(state_dict)