from abc import ABC, abstractmethod
import torch


__all__ = ["BaseQuantizer"]


class BaseQuantizer(ABC):
    @property
    @abstractmethod
    def quantizer(self) -> torch.autograd.Function:
        pass

    @abstractmethod
    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor, channels: int, is_first_layer: bool, is_scaled: torch.Tensor = torch.Tensor([True])) -> dict:
        pass

    @abstractmethod
    def learnable_params(self) -> dict:
        pass
