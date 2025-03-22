from torch import nn

from quantizedLinear import QuantizedLinear
from quantizedConv2d import QuantizedConv2d
from quantizers import BaseQuantizer


class ModelQuantizer:
    def __init__(self, model,
                 linear_quantizers={},  # expects keys: "weight", "bias", "activation", "output"
                 conv_quantizers={}):  # expects same keys for conv layers
        self.model = model
        self.linear_quantizers = linear_quantizers
        self.conv_quantizers = conv_quantizers

        # Check that there are 4 quantizers of type BaseQuantizer for each layer type
        for quantizer in linear_quantizers.values():
            if quantizer is not None and not isinstance(quantizer, BaseQuantizer):
                raise ValueError("All linear quantizers must be of type BaseQuantizer")
        for quantizer in conv_quantizers.values():
            if quantizer is not None and not isinstance(quantizer, BaseQuantizer):
                raise ValueError("All conv quantizers must be of type BaseQuantizer")

        # Check the keys of the quantizers
        for key in ["weight", "bias", "activation", "output"]:
            if key not in linear_quantizers.keys():
                raise ValueError("Missing quantizer for linear layer: {}".format(key))
            if key not in conv_quantizers.keys():
                raise ValueError("Missing quantizer for conv layer: {}".format(key))

    def _quantize_module(self, module):
        # Recursively traverse the model and replace layers in-place
        for name, child in module.named_children():
            # First, apply recursion so that submodules get quantized
            self._quantize_module(child)

            # Replace nn.Linear layers with QuantizedLinear, if desired
            if isinstance(child, nn.Linear):
                quant_layer = QuantizedLinear(
                    child,
                    weight_quantizer=self.linear_quantizers.get("weight", None),
                    bias_quantizer=self.linear_quantizers.get("bias", None),
                    activation_quantizer=self.linear_quantizers.get("activation", None),
                    output_quantizer=self.linear_quantizers.get("output", None)
                )
                module._modules[name] = quant_layer
                print(f"Quantized linear layer: {name}")

            # Replace nn.Conv2d layers with QuantizedConv2d, if desired
            elif isinstance(child, nn.Conv2d):
                quant_layer = QuantizedConv2d(
                    child,
                    weight_quantizer=self.conv_quantizers.get("weight", None),
                    bias_quantizer=self.conv_quantizers.get("bias", None),
                    activation_quantizer=self.conv_quantizers.get("activation", None),
                    output_quantizer=self.conv_quantizers.get("output", None)
                )
                module._modules[name] = quant_layer
                print(f"Quantized conv2d layer: {name}")
        return module

    def get_quantized_model(self):
        return self._quantize_module(self.model)