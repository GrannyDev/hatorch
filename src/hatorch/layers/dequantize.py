from torch import Tensor
from torch.nn import Module

from hatorch.layers.quantized_tensor import QuantTensor


class Dequantize(Module):
    """
    Dequantization layer that extracts the tensor value from a QuantTensor.
    
    This layer is typically placed at the end of a quantized network to convert
    the output QuantTensor back to a regular PyTorch tensor.
    """
    
    def forward(self, x: QuantTensor) -> Tensor:
        """
        Extract the dequantized value from a QuantTensor.
        
        Args:
            x: QuantTensor input
            
        Returns:
            Regular PyTorch tensor (the dequantized value)
        """
        if x.value.numel() > 1:
            # Weight: [out_channels, in_channels/groups, kH, kW]
            # Scale: [out_channels] -> [out_channels, 1, 1, 1]
            new_shape = [x.scale.numel()] + [1] * (x.value.ndim - 1)
            x.scale = x.scale.view(new_shape)

        return x.value * x.scale
