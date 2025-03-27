from abc import ABC, abstractmethod
from typing import Optional, Dict, Tuple
import torch
from hatorch.utils import logger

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
            logger.critical(f"Called with pretrained={pretrained} and custom_weights_uri={custom_weights_uri}")
            raise ValueError("Only one of pretrained and custom_weights_uri can be set")

        self.device = device
        self.pretrained = pretrained
        self.model = self.get_model(pretrained)
        if custom_weights_uri:
            self.load_custom_weights(custom_weights_uri)

        self.log_model_info()

    @abstractmethod
    def get_model(self, pretrained: bool) -> torch.nn.Module:
        pass

    def log_model_info(self) -> None:
        pretrained_part = "pretrained" if self.pretrained else "uninitialized"
        logger.info(f"Loaded {self.name} model with {pretrained_part} weights on {self.device}")

    def load_custom_weights(self, custom_weights_uri: str) -> None:
        logger.info(f"Loading custom weights from: {custom_weights_uri}")
        state_dict: Dict[str, torch.Tensor] = torch.load(custom_weights_uri, map_location=self.device)
        self.model.load_state_dict(state_dict)