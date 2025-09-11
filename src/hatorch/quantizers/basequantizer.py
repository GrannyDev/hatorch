from abc import ABC, abstractmethod
import torch


__all__ = ["BaseQuantizer"]


class BaseQuantizer(ABC):
    @property
    @abstractmethod
    def quantizer(self) -> torch.autograd.Function:
        pass

    @abstractmethod
    def initialize_params(
        self,
        weights: torch.Tensor,
        biases: torch.Tensor,
        channels: int,
        is_first_layer: bool,
    ) -> dict:
        pass

    @abstractmethod
    def learnable_params(self) -> dict:
        pass

    def observe(self, activation: torch.Tensor, ctx):
        pass

    def calibrate(self):
        pass
