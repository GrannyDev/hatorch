from typing import TYPE_CHECKING
from torch import nn

from .logger import logger
from .quantized_linear import QuantizedLinear
from .quantized_conv2d import QuantizedConv2d
from .quantize_config import QuantizeConfig

if TYPE_CHECKING:
    from ..models import Model


class ModelQuantizer:
    def __init__(
        self,
        model: 'Model',
        linear_quantizers: QuantizeConfig | None = None,
        conv_quantizers: QuantizeConfig | None = None,
        first_layer_quantizers: QuantizeConfig | None = None,
        last_layer_quantizers: QuantizeConfig | None = None,
        fold_batchnorm: bool = False
    ):
        self._model = model
        self._linear_quantizers = linear_quantizers
        self._conv_quantizers = conv_quantizers
        self._first_layer_quantizers = first_layer_quantizers
        self._last_layer_quantizers = last_layer_quantizers
        self._fold_batchnorm = fold_batchnorm

    def quantize_model(self):
        """Quantize the model by replacing Linear and Conv2d layers with their quantized versions."""
        # First pass: collect all quantizable layers to determine which is first/last
        quantizable_layers = self._collect_quantizable_layers(self._model.model)
        
        if not quantizable_layers:
            logger.info("No quantizable layers found")
            return
            
        # Second pass: quantize layers with proper first/last/preceding information
        quantized_layers = []
        self._quantize_layers_recursive(self._model.model, quantizable_layers, quantized_layers)
        
        num_linear = sum(1 for _, layer_type, _ in quantizable_layers if layer_type == 'linear')
        num_conv = sum(1 for _, layer_type, _ in quantizable_layers if layer_type == 'conv')
        
        logger.info(f"Quantized {num_linear} Linear and {num_conv} Conv2d layers of {self._model.__class__.__name__}")

    def _collect_quantizable_layers(self, module, path="") -> list:
        """Collect all quantizable layers (Linear/Conv2d) in the model."""
        quantizable_layers = []
        
        for name, child in module.named_children():
            child_path = f"{path}.{name}" if path else name
            
            # Recursively collect from submodules first
            quantizable_layers.extend(self._collect_quantizable_layers(child, child_path))
            
            # Check if this layer is potentially quantizable (Conv2d or Linear)
            # We collect ALL such layers because they might be quantized with first/last_layer_quantizers
            if isinstance(child, nn.Linear):
                quantizable_layers.append((child_path, 'linear', child))
            elif isinstance(child, nn.Conv2d):
                quantizable_layers.append((child_path, 'conv', child))
        
        return quantizable_layers

    def _quantize_layers_recursive(self, module, quantizable_layers, quantized_layers, path=""):
        """Recursively quantize layers in the model."""
        module_children = list(module.named_children())
        
        for i, (name, child) in enumerate(module_children):
            child_path = f"{path}.{name}" if path else name
            
            # First recurse into submodules
            self._quantize_layers_recursive(child, quantizable_layers, quantized_layers, child_path)
            
            # Check if this layer should be quantized
            layer_info = next((info for info in quantizable_layers if info[0] == child_path), None)
            if not layer_info:
                continue
                
            _, layer_type, original_layer = layer_info
            
            # Determine layer positions
            is_first_layer_in_network = self._is_first_layer_in_network(child_path, quantizable_layers)
            is_last_layer_in_network = self._is_last_layer_in_network(child_path, quantizable_layers)
            
            # Get quantizer config (may return None to skip quantization)
            quantizer_config = self._get_quantizer_config(layer_type, is_first_layer_in_network, is_last_layer_in_network)
            if quantizer_config is None:
                continue
                
            # Now we know this layer will be quantized
            is_first_quantized_layer = len(quantized_layers) == 0
            is_last_quantized_layer = self._will_be_last_quantized_layer(child_path, quantizable_layers)
            preceding_layer = quantized_layers[-1] if quantized_layers else None
            
            # Create quantized layer
            if layer_type == 'linear':
                quantized_layer = QuantizedLinear(
                    child,
                    quantizer_config,
                    is_first_layer=is_first_layer_in_network,
                    is_first_quantized_layer=is_first_quantized_layer,
                    is_last_layer=is_last_layer_in_network,
                    is_last_quantized_layer=is_last_quantized_layer
                )
                logger.info(f"Quantized Linear layer '{child_path}' (first_layer={is_first_layer_in_network}, first_quantized={is_first_quantized_layer}, last_layer={is_last_layer_in_network}, last_quantized={is_last_quantized_layer})")
                
            elif layer_type == 'conv':
                # Find following BatchNorm layer if exists and folding is enabled
                bn_layer, bn_name = None, None
                if self._fold_batchnorm:
                    bn_layer, bn_name = self._find_following_batchnorm(module_children, i)
                
                quantized_layer = QuantizedConv2d(
                    child,
                    quantizer_config,
                    is_first_layer=is_first_layer_in_network,
                    is_first_quantized_layer=is_first_quantized_layer,
                    is_last_layer=is_last_layer_in_network, 
                    is_last_quantized_layer=is_last_quantized_layer,
                    preceding_layer=preceding_layer,
                    bn_layer=bn_layer
                )
                
                # Replace BatchNorm with Identity if found and folding is enabled
                if self._fold_batchnorm and bn_layer is not None:
                    module._modules[bn_name] = nn.Identity()
                    logger.info(f"Fused BatchNorm '{bn_name}' into Conv2d '{child_path}'")
                
                fold_info = f" (BatchNorm folding: {'enabled' if self._fold_batchnorm else 'disabled'})"
                logger.info(f"Quantized Conv2d layer '{child_path}' (first_layer={is_first_layer_in_network}, first_quantized={is_first_quantized_layer}, last_layer={is_last_layer_in_network}, last_quantized={is_last_quantized_layer}){fold_info}")
            
            # Replace the original layer
            module._modules[name] = quantized_layer
            quantized_layers.append(quantized_layer)

    def _is_first_layer_in_network(self, layer_path: str, quantizable_layers: list) -> bool:
        """Check if this is the first Conv2d/Linear layer in the entire network."""
        current_idx = next(i for i, (path, _, _) in enumerate(quantizable_layers) if path == layer_path)
        return current_idx == 0
        
    def _is_last_layer_in_network(self, layer_path: str, quantizable_layers: list) -> bool:
        """Check if this is the last Conv2d/Linear layer in the entire network."""
        current_idx = next(i for i, (path, _, _) in enumerate(quantizable_layers) if path == layer_path)
        return current_idx == len(quantizable_layers) - 1
        
    def _will_be_last_quantized_layer(self, layer_path: str, quantizable_layers: list) -> bool:
        """Check if this layer will be the last one that actually gets quantized."""
        current_idx = next(i for i, (path, _, _) in enumerate(quantizable_layers) if path == layer_path)
        
        # Check all layers after this one to see if any will be quantized
        for i in range(current_idx + 1, len(quantizable_layers)):
            future_path, future_layer_type, _ = quantizable_layers[i]
            is_future_first = (i == 0)
            is_future_last = (i == len(quantizable_layers) - 1)
            
            future_config = self._get_quantizer_config(future_layer_type, is_future_first, is_future_last)
            if future_config is not None:
                return False  # Found a layer that will be quantized after this one
                
        return True  # No quantized layers found after this one

    def _get_quantizer_config(self, layer_type: str, is_first_layer: bool, is_last_layer: bool) -> QuantizeConfig | None:
        """Get the appropriate quantizer config for a layer."""
        # Handle special first/last layer cases first
        if is_first_layer:
            # First layer can only be quantized if first_layer_quantizers is provided
            if self._first_layer_quantizers is not None:
                return self._first_layer_quantizers
            else:
                return None  # Skip quantization for first layer if no special quantizer
        elif is_last_layer:
            # Last layer can only be quantized if last_layer_quantizers is provided  
            if self._last_layer_quantizers is not None:
                return self._last_layer_quantizers
            else:
                return None  # Skip quantization for last layer if no special quantizer
        
        # For middle layers (non-first, non-last), use regular quantizers
        elif layer_type == 'linear' and self._linear_quantizers is not None:
            return self._linear_quantizers
        elif layer_type == 'conv' and self._conv_quantizers is not None:
            return self._conv_quantizers
        
        # No applicable quantizer found
        return None

    def _find_following_batchnorm(self, module_children: list, conv_idx: int) -> tuple:
        """Find BatchNorm2d layer immediately following a Conv2d layer."""
        if conv_idx + 1 < len(module_children):
            next_name, next_child = module_children[conv_idx + 1]
            if isinstance(next_child, nn.BatchNorm2d):
                return next_child, next_name
        return None, None
