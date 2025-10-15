import math

import torch

from hatorch.quantizers.autograd.lsq_uniform_quantizer import LsqUniformQuantizer
from hatorch.quantizers.basequantizer import BaseQuantizer


class LsqBias(BaseQuantizer):
    quantizer = LsqUniformQuantizer

    def __init__(self, bits: int):
        self.bits = bits

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor, channels: int, is_first_layer: bool):
        qn = -(2 ** (self.bits - 1))
        qp = 2 ** (self.bits - 1) - 1
        g = 1.0 / math.sqrt(weights.numel() * qp) # not used
        # Note: scale is not included here, it's passed explicitly as bias_quantizer_scale
        return {"qn": qn, "qp": qp, "g": g}

    def learnable_params(self) -> dict:
        return {"qn": False, "qp": False, "g": False}
