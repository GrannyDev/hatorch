import math

import torch
from typing_extensions import override

from autograd.lsq_uniform_quantizer import LsqUniformQuantizerWeights
from basequantizer import BaseQuantizer


class LsqUniformWeights(BaseQuantizer):
    quantizer = LsqUniformQuantizerWeights

    def __init__(self, bits: int):
        self.bits = bits

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor, channels: int, is_first_layer: bool):
        qn = -(2 ** (self.bits - 1))
        qp = 2 ** (self.bits - 1) - 1
        g = 1.0 / math.sqrt(weights.numel() * qp)
        scale = torch.zeros(1)
        print(f"Weights: qn: {qn}, qp: {qp}, g: {g}, scale: {scale} channels: {channels}, is_first_layer: {is_first_layer}")
        return {"scale": scale, "qn": qn, "qp": qp, "g": g, "is_init": torch.Tensor([False])}

    def learnable_params(self) -> dict:
        return {"scale": True, "qn": False, "qp": False, "g": False, "is_init": False}
