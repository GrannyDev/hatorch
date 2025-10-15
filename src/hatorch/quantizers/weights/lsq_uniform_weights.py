import math

import torch

from hatorch.quantizers.autograd.lsq_uniform_quantizer import LsqUniformQuantizer
from hatorch.quantizers.basequantizer import BaseQuantizer


class LsqUniformWeights(BaseQuantizer):
    quantizer = LsqUniformQuantizer

    def __init__(self, bits: int):
        self.bits = bits

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor, channels: int, is_first_layer: bool):
        qn = -(2 ** (self.bits - 1))
        qp = 2 ** (self.bits - 1) - 1
        g = 1.0 / math.sqrt(weights.numel() * qp)
        scale = torch.tensor(max(abs(weights.mean() - 3 * weights.std()), abs(weights.mean() + 3 * weights.std())) / (
                2 ** ((math.floor(math.log2(qp - qn + 1))) - 1)), device=weights.device, dtype=weights.dtype)
        return {"scale": scale, "qn": qn, "qp": qp, "g": g}

    def learnable_params(self) -> dict:
        return {"scale": True, "qn": False, "qp": False, "g": False}
