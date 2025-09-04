from dataclasses import dataclass
from typing import Optional

from hatorch.quantizers import BaseQuantizer


@dataclass
class QuantizationConfig:
    """
    Container specifying which quantizers to use for each role in a layer.

    Attributes:
        weight_config: Quantizer for layer weights.
        bias_config: Quantizer for layer bias.
        activation_config: Quantizer for input activations.
        output_config: Quantizer for layer outputs.
    """

    weight_config: Optional[BaseQuantizer] = None
    bias_config: Optional[BaseQuantizer] = None
    activation_config: Optional[BaseQuantizer] = None
    output_config: Optional[BaseQuantizer] = None
