import math

import torch
import torch.ao.quantization as tq
from torch import nn

from hatorch.quantizers.autograd.lsq_uniform_quantizer import LsqUniformQuantizer
from hatorch.quantizers.basequantizer import BaseQuantizer

class LsqUniformActivationCalibrator(nn.Module):
    def __init__(self, qn: int, qp: int, percentile: float = 99.99):
        super().__init__()
        self.qn = qn
        self.qp = qp
        self.num_bits = math.floor(math.log2(qp - qn + 1))
        
        # Use PyTorch's HistogramObserver
        # For symmetric quantization
        self.observer = tq.observer.HistogramObserver(
            bins=2048,
            quant_min=qn,
            quant_max=qp,
            qscheme=torch.per_tensor_affine,
            reduce_range=False
        )
        
        self.scale = None
        
    # take the input tensor, ditch other arguments
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # Pass through PyTorch's HistogramObserver
        self.observer(x)
        return x

    def calculate_qparams(self):
        """Return the calculated scale using PyTorch's HistogramObserver"""
        # Get scale and zero_point from the observer
        scale, zero_point = self.observer.calculate_qparams()
        
        # Convert to the expected format
        if not isinstance(scale, torch.Tensor):
            scale = torch.tensor([scale])
        if not isinstance(zero_point, torch.Tensor):
            zero_point = torch.tensor([zero_point])
        
        self.scale = scale
        return scale, zero_point

class LsqUniformActivations(BaseQuantizer):
    def __init__(self, bits: int, percentile: float = 99.99):
        self.bits = bits
        self.percentile = percentile  # Note: PyTorch's HistogramObserver uses its own percentile method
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
        calibrator = LsqUniformActivationCalibrator(qn, qp, self.percentile)
        self._calibrators[layer_id] = calibrator
        
        return {"scale": scale, "qn": qn, "qp": qp, "g": g, "layer_id": layer_id}

    def learnable_params(self) -> dict:
        return {"scale": True, "qn": False, "qp": False, "g": False, "layer_id": False}

    def end_calibration(self, layer_id):
        """End calibration for a specific layer and return its learned scale"""
        calibrator = self._calibrators[layer_id]
        scale, zero_point = calibrator.calculate_qparams()
        return scale
    
    def end_all_calibration(self):
        """End calibration mode globally"""
        self._is_calibrating = False

