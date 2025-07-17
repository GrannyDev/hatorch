import math

import torch

from autograd.lsq_uniform_quantizer import LsqUniformQuantizerWeights
from basequantizer import BaseQuantizer


class LsqUniformActivations(BaseQuantizer):
    quantizer = LsqUniformQuantizerWeights

    def __init__(self, bits: int):
        self.bits = bits

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor, channels: int, is_first_layer: bool):
        if is_first_layer:
            qn = -(2 ** (self.bits - 1))
            qp = 2 ** (self.bits - 1) - 1
        else:
            qn = 0
            qp = 2 ** self.bits - 1

        g = 1.0 / math.sqrt(channels * qp)
        scale = torch.zeros(1)
        print(f"Activations: qn: {qn}, qp: {qp}, g: {g}, scale: {scale}")
        return {"scale": scale, "qn": qn, "qp": qp, "g": g, "is_init": torch.Tensor([False])}

    def learnable_params(self) -> dict:
        return {"scale": True, "qn": False, "qp": False, "g": False, "is_init": False}
