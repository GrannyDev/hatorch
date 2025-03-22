from abc import ABC, abstractmethod
from typing import Optional, Dict, Tuple
import torch

class Model(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def recommended_input_size(self) -> Tuple[int, int]:
        pass

    def __init__(self, device: torch.device, pretrained: Optional[bool] = False, custom_weights_uri: Optional[str] = None):
        if pretrained and custom_weights_uri is not None:
            raise ValueError("Only one of pretrained and custom_weights_uri can be set")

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