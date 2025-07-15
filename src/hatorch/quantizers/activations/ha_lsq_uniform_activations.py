import math

import torch

from autograd import HaLsqUniformQuantizer
from basequantizer import BaseQuantizer


class HaLsqUniformActivations(BaseQuantizer):
    quantizer = HaLsqUniformQuantizer

    def __init__(self, bits: int):
        self.bits = bits

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor, channels: int, is_first_layer: bool, is_scaled: torch.Tensor = torch.Tensor([True])) -> dict:
        if is_first_layer:
            qn = -(2 ** (self.bits - 1))
            qp = 2 ** (self.bits - 1) - 1
        else:
            qn = 0
            qp = 2 ** self.bits - 1

        g = 1.0 / math.sqrt(channels * qp)
        scale = torch.zeros(1)
        return {"scale": scale, "qn": qn, "qp": qp, "g": g, "is_init": torch.Tensor([False]), "is_scaled": not is_first_layer}

    def learnable_params(self) -> dict:
        return {"scale": True, "qn": False, "qp": False, "g": False, "is_init": False, "is_scaled": False}
