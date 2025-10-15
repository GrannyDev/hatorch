import math

import torch
import torch.ao.quantization as tq
from torch import nn

from hatorch.quantizers.autograd.lsq_uniform_quantizer import LsqUniformQuantizer
from hatorch.quantizers.basequantizer import BaseQuantizer

class LsqUniformActivationCalibrator(nn.Module):
    def __init__(self, qn: int, qp: int):
        super().__init__()
        # Moving average min max observer advised (https://github.com/DeadAt0m/LSQFakeQuantize-PyTorch/blob/master/torchlsq/quantized/modules/observers.py)
        self.observer = tq.MovingAverageMinMaxObserver(qscheme=torch.per_tensor_symmetric, quant_min=qn, quant_max=qp)
    
    # take the input tensor, ditch other arguments
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        with torch.no_grad():
            self.observer(x)
        return x

class LsqUniformActivations(BaseQuantizer):
    def __init__(self, bits: int):
        self.bits = bits
        self._calibrators = {}  # Dictionary to store calibrators per layer (keyed by id)
        self._is_calibrating = True

    def get_calibrator(self, layer_id):
        """Get or create calibrator for a specific layer"""
        if layer_id not in self._calibrators:
            raise ValueError(f"Calibrator for layer {layer_id} not initialized. Call initialize_params first.")
        return self._calibrators[layer_id]

    @property
    def quantizer(self):
        """Return the LsqUniformQuantizer class (for non-calibration use)"""
        # During calibration, this won't be used - the layer will use the calibrator directly
        # After calibration, return the actual quantizer class
        return LsqUniformQuantizer

    def initialize_params(self, weights: torch.Tensor, biases: torch.Tensor, channels: int, is_first_layer: bool):
        # Generate a unique ID for this layer based on current calibrator count
        layer_id = len(self._calibrators)
        
        if is_first_layer:
            qn = -(2 ** (self.bits - 1))
            qp = 2 ** (self.bits - 1) - 1
        else:
            qn = 0
            qp = 2 ** self.bits - 1

        g = 1.0 / math.sqrt(channels * qp)
        scale = torch.ones(1)
        
        # Create a NEW calibrator for THIS specific layer
        calibrator = LsqUniformActivationCalibrator(qn, qp)
        self._calibrators[layer_id] = calibrator
        
        return {"scale": scale, "qn": qn, "qp": qp, "g": g, "layer_id": layer_id}

    def learnable_params(self) -> dict:
        return {"scale": True, "qn": False, "qp": False, "g": False, "layer_id": False}

    def end_calibration(self, layer_id):
        """End calibration for a specific layer and return its learned scale"""
        calibrator = self._calibrators[layer_id]
        scale, zero_point = calibrator.observer.calculate_qparams()
        return scale
    
    def end_all_calibration(self):
        """End calibration mode globally"""
        self._is_calibrating = False

