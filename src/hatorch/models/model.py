from abc import ABC, abstractmethod
from typing import Optional, Dict, Tuple
import torch
from hatorch.utils import logger


class Model(ABC):
    name = "Model"

    @property
    @abstractmethod
    def recommended_input_size(self) -> Tuple[int, int]:
        pass

    def __init__(
        self,
        pretrained: bool = False,
    ):
        self.pretrained = pretrained
        self.model = self.get_model(pretrained)

        self.log_model_info()

    @abstractmethod
    def get_model(self, pretrained: bool) -> torch.nn.Module:
        pass

    def to_device(self, device: torch.device):
        logger.info(f"Model moved to {device}")
        self.model.to(device)

    def log_model_info(self) -> None:
        pretrained_part = "pretrained" if self.pretrained else "uninitialized"
        logger.info(f"Loaded {self.name} model with {pretrained_part} weights")

    def load_custom_weights(
        self, custom_weights_uri: str, device: torch.device
    ) -> None:
        logger.info(f"Loading custom weights from: {custom_weights_uri}")
        state_dict: Dict[str, torch.Tensor] = torch.load(
            custom_weights_uri, map_location=device
        )
        self.model.load_state_dict(state_dict)
