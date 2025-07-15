import math

import torch

from autograd import HaLsqUniformQuantizer
from basequantizer import BaseQuantizer


class HaLsqUniformWeights(BaseQuantizer):
    quantizer = HaLsqUniformQuantizer

    def __init__(self, bits: int):
        self.bits = bits

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor, channels: int, is_first_layer: bool, is_scaled: torch.Tensor = torch.Tensor([True])) -> dict:
        qn = -(2 ** (self.bits - 1))
        qp = 2 ** (self.bits - 1) - 1
        g = 1.0 / math.sqrt(weights.numel() * qp)
        scale = torch.zeros(1)
        return {"scale": scale, "qn": qn, "qp": qp, "g": g, "is_init": torch.Tensor([False]), "is_scaled": is_scaled}

    def learnable_params(self) -> dict:
        return {"scale": True, "qn": False, "qp": False, "g": False, "is_init": False, "is_scaled": False}
