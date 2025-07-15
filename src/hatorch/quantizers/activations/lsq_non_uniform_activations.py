import math

import torch

from autograd.fake.lsq_non_uniform_quantizer import LsqNonUniformQuantizer
from basequantizer import BaseQuantizer


class LsqNonUniformActivations(BaseQuantizer):
    quantizer = LsqNonUniformQuantizer

    def __init__(self, targets: torch.Tensor):
        self.targets = targets

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor, channels: int, is_first_layer: bool):
        if torch.min(self.targets).item() < 0:
            raise TypeError("Targets for non-uniform activations quantization must be non-negative.")

        qn = 0
        qp = torch.max(self.targets).item()
        g = 1.0 / math.sqrt(channels * qp)
        scale = torch.zeros(1)
        return {"scale": scale, "targets": self.targets, "qn": qn, "qp": qp, "g": g, "is_init": torch.Tensor([False])}

    def learnable_params(self) -> dict:
        return {"scale": True, "targets": False, "qn": False, "qp": False, "g": False, "is_init": False}
