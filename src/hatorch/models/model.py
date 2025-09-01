from abc import ABC, abstractmethod
from typing import Optional, Dict, Tuple, List, Union
import torch
import torchvision

from hatorch.datasets import DatasetName, get_dataset_from_name
from hatorch.utils import logger


class Model(ABC):
    name = "Model"

    @property
    @abstractmethod
    def compatible_datasets(self) -> List[DatasetName]:
        pass

    @property
    @abstractmethod
    def default_dataset(self) -> List[DatasetName]:
        pass

    def __init__(
        self,
        dataset_name: Optional[DatasetName] = None,
        batch_size: Optional[int] = 32,
        padding: Optional[int] = 0,
        pretrained: Optional[bool] = False,
        train_transform: Optional[torchvision.transforms.Compose] = None,
        valid_transform: Optional[torchvision.transforms.Compose] = None,
    ):
        self._pretrained = pretrained
        self._dataset_name = dataset_name
        self.model = self.get_model(pretrained)

        if dataset_name is None:
            dataset_name = self.default_dataset

        if dataset_name not in self.compatible_datasets:
            raise ValueError(
                f"Dataset {dataset_name} is not compatible with {self.name} model. "
                f"Compatible datasets: {self.compatible_datasets}"
            )

        self.dataloader = get_dataset_from_name(dataset_name,
                                                batch_size=batch_size,
                                                padding=padding,
                                                train_transform=train_transform,
                                                valid_transform=valid_transform)

        self.log_model_info()

    @abstractmethod
    def get_model(self, pretrained: bool) -> torch.nn.Module:
        pass

    def to_device(self, device: torch.device):
        logger.info(f"Model moved to {device}")
        self.model.to(device)

    def log_model_info(self) -> None:
        pretrained_part = "pretrained" if self._pretrained else "uninitialized"
        logger.info(f"Loaded {self.name} model with {pretrained_part} weights")

    def load_custom_weights(
        self, custom_weights_uri: str, device: torch.device
    ) -> None:
        logger.info(f"Loading custom weights from: {custom_weights_uri}")
        state_dict: Dict[str, torch.Tensor] = torch.load(
            custom_weights_uri, map_location=device
        )
        self.model.load_state_dict(state_dict)
