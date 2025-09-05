from dataclasses import dataclass
from typing import Optional

from hatorch.quantizers import BaseQuantizer


@dataclass
class QuantizationConfig:
    """
    Container specifying which quantizers to use for each role in a layer.

    Attributes:
        weight: Quantizer for layer weights.
        bias: Quantizer for layer bias.
        activation: Quantizer for input activations.
        output: Quantizer for layer outputs.
    """

    weight: Optional[BaseQuantizer] = None
    bias: Optional[BaseQuantizer] = None
    activation: Optional[BaseQuantizer] = None
    output: Optional[BaseQuantizer] = None
