from enum import Enum, auto


class QuantizationMode(Enum):
    """
    Toggle to enable or disable quantization in quantized layers.

    - DISABLED: run layers in full-precision (no quantization).
    - ENABLED: apply the configured quantizers during forward passes.
    """

    DISABLED = auto()
    ENABLED = auto()
