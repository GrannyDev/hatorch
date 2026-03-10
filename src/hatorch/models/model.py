from abc import ABC, abstractmethod
from typing import Optional, Dict, List
import torch
import torchvision
from torch.nn.parallel import DistributedDataParallel as DDP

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
        gpu_id: int,
        dataset_name: Optional[DatasetName] = None,
        batch_size: Optional[int] = 32,
        padding: Optional[int] = 0,
        pretrained: Optional[bool] = False,
        train_transform: Optional[torchvision.transforms.Compose] = None,
        valid_transform: Optional[torchvision.transforms.Compose] = None,
    ):
        self.gpu_id = gpu_id
        self._pretrained = pretrained
        self._dataset_name = dataset_name
        self.model = self.get_model(pretrained)
        self.is_distributed = (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        )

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

    def is_wrapped_with_ddp(self) -> bool:
        return isinstance(self.model, DDP)

    def unwrap_from_ddp(self) -> None:
        if self.is_wrapped_with_ddp():
            self.model = self.model.module

    def wrap_with_ddp(self, find_unused_parameters: bool = False) -> None:
        is_distributed = (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        )
        self.is_distributed = is_distributed

        if not is_distributed or self.is_wrapped_with_ddp():
            return

        if torch.distributed.get_world_size() > 1:
            self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)

        if torch.cuda.is_available():
            target_device = torch.device(f"cuda:{self.gpu_id}")
            self.model = self.model.to(target_device)
            self.model = DDP(
                self.model,
                device_ids=[self.gpu_id],
                output_device=self.gpu_id,
                find_unused_parameters=find_unused_parameters,
            )
        else:
            self.model = DDP(
                self.model,
                find_unused_parameters=find_unused_parameters,
            )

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
        model_to_load = self.model.module if hasattr(self.model, "module") else self.model
        if (
            isinstance(state_dict, dict)
            and state_dict
            and all(isinstance(key, str) and key.startswith("module.") for key in state_dict.keys())
        ):
            state_dict = {key[len("module."):]: value for key, value in state_dict.items()}
        model_to_load.load_state_dict(state_dict)
