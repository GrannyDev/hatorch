"""
Configuration classes for quantization.

This module provides configuration classes to specify which quantizers
should be used for different components (weights, activations, bias) in quantized layers.
"""

from typing import Optional, Type, Dict, Any
from dataclasses import dataclass, field

from hatorch.observers.min_max_observer import MinMaxObserver
from hatorch.observers.moving_average_min_max_observer import MovingAverageMinMaxObserver


@dataclass
class QuantizerSpec:
    """
    Specification for a quantizer instance.
    
    Attributes:
        quantizer_class: The quantizer class to instantiate
        kwargs: Keyword arguments to pass to the quantizer constructor
    """
    quantizer_class: Type
    kwargs: Dict[str, Any] = field(default_factory=dict)
    
    def create_quantizer(self):
        """
        Create an instance of the quantizer.
        
        Returns:
            Instantiated quantizer
        """
        import copy
        # Deep copy kwargs to avoid sharing mutable objects (like observers) between quantizers
        kwargs_copy = copy.deepcopy(self.kwargs)
        return self.quantizer_class(**kwargs_copy)


@dataclass
class LayerQuantConfig:
    """
    Quantization configuration for a single layer.
    
    Specifies which quantizers to use for weights, activations, and bias.
    
    Attributes:
        weight_quantizer: Specification for weight quantizer (None = no quantization)
        activation_quantizer: Specification for activation quantizer (None = no quantization)
        bias_quantizer: Specification for bias quantizer (None = no quantization)
    """
    weight_quantizer: Optional[QuantizerSpec] = None
    activation_quantizer: Optional[QuantizerSpec] = None
    bias_quantizer: Optional[QuantizerSpec] = None
    
    def __post_init__(self):
        """Validate configuration."""
        # Ensure specs are QuantizerSpec instances or None
        if self.weight_quantizer is not None and not isinstance(self.weight_quantizer, QuantizerSpec):
            raise TypeError("weight_quantizer must be a QuantizerSpec or None")
        if self.activation_quantizer is not None and not isinstance(self.activation_quantizer, QuantizerSpec):
            raise TypeError("activation_quantizer must be a QuantizerSpec or None")
        if self.bias_quantizer is not None and not isinstance(self.bias_quantizer, QuantizerSpec):
            raise TypeError("bias_quantizer must be a QuantizerSpec or None")


@dataclass
class ModelQuantConfig:
    """
    Quantization configuration for an entire model.
    
    Provides default quantization settings and per-layer overrides.
    
    Attributes:
        default_config: Default configuration for all layers
        layer_configs: Dictionary mapping layer names to specific configurations
        calibration_batches: Number of batches to use for calibration (default: 100)
        first_layer_symmetric_activation: Whether first layer activation should be symmetric (default: True)
    """
    default_config: LayerQuantConfig
    layer_configs: Dict[str, LayerQuantConfig] = field(default_factory=dict)
    calibration_batches: int = 100
    first_layer_symmetric_activation: bool = True
    
    def get_config_for_layer(self, layer_name: str, is_first_layer: bool = False) -> LayerQuantConfig:
        """
        Get quantization configuration for a specific layer.
        
        Args:
            layer_name: Name/identifier of the layer
            is_first_layer: Whether this is the first quantized layer
            
        Returns:
            LayerQuantConfig for the specified layer (falls back to default if not specified)
        """
        import copy
        
        # Get base config (from override or default)
        base_config = self.layer_configs.get(layer_name, self.default_config)
        
        # If first layer and we need symmetric activation, modify the config
        if is_first_layer and self.first_layer_symmetric_activation and base_config.activation_quantizer is not None:
            # Deep copy to avoid modifying the original
            config = copy.deepcopy(base_config)
            # Modify activation quantizer to be symmetric and signed
            if 'symmetric' in config.activation_quantizer.kwargs:
                config.activation_quantizer.kwargs['symmetric'] = True
            if 'signed' in config.activation_quantizer.kwargs:
                config.activation_quantizer.kwargs['signed'] = True
            return config
        
        return base_config


# Convenience functions for common configurations

def uniform_8bit_config(
    quantize_weights: bool = True,
    quantize_activations: bool = True,
    quantize_bias: bool = False,
) -> LayerQuantConfig:
    """
    Create a configuration for uniform 8-bit quantization.
    
    Args:
        quantize_weights: Whether to quantize weights
        quantize_activations: Whether to quantize activations
        quantize_bias: Whether to quantize bias
        
    Returns:
        LayerQuantConfig with 8-bit LSQ quantizers
    """
    from hatorch.quantizers.lsq import LsqQuantizer

    weight_spec = None
    if quantize_weights:
        weight_spec = QuantizerSpec(
            quantizer_class=LsqQuantizer,
            kwargs={
                'bit_width': 8,
                'signed': True,
                'symmetric': True,
                'observer': MovingAverageMinMaxObserver(),
                'is_activation': False,
            }
        )
    
    activation_spec = None
    if quantize_activations:
        activation_spec = QuantizerSpec(
            quantizer_class=LsqQuantizer,
            kwargs={
                'bit_width': 8,
                'signed': False,  # Activations typically unsigned after ReLU
                'symmetric': False,
                'observer': MovingAverageMinMaxObserver(),
                'is_activation': True,
            }
        )
    
    bias_spec = None
    if quantize_bias:
        bias_spec = QuantizerSpec(
            quantizer_class=LsqQuantizer,
            kwargs={
                'bit_width': 8,
                'signed': True,
                'symmetric': True,
                'observer': MovingAverageMinMaxObserver(),
                'is_activation': False,
            }
        )
    
    return LayerQuantConfig(
        weight_quantizer=weight_spec,
        activation_quantizer=activation_spec,
        bias_quantizer=bias_spec,
    )


def mixed_precision_config(
    weight_bits: int = 8,
    activation_bits: int = 8,
    quantize_bias: bool = False,
) -> LayerQuantConfig:
    """
    Create a mixed-precision quantization configuration.
    
    Args:
        weight_bits: Bit width for weights
        activation_bits: Bit width for activations
        quantize_bias: Whether to quantize bias
        
    Returns:
        LayerQuantConfig with specified bit widths
    """
    from hatorch.quantizers.lsq import LsqQuantizer

    weight_spec = QuantizerSpec(
        quantizer_class=LsqQuantizer,
        kwargs={
            'bit_width': weight_bits,
            'signed': True,
            'symmetric': True,
            'observer': MovingAverageMinMaxObserver(percentile=0.99),
            'is_activation': False,
        }
    )
    
    activation_spec = QuantizerSpec(
        quantizer_class=LsqQuantizer,
        kwargs={
            'bit_width': activation_bits,
            'signed': False,
            'symmetric': False,
            'observer': MovingAverageMinMaxObserver(),
            'is_activation': True,
        }
    )
    
    bias_spec = None
    if quantize_bias:
        bias_spec = QuantizerSpec(
            quantizer_class=LsqQuantizer,
            kwargs={
                'bit_width': 32,  # Typically higher precision for bias
                'signed': True,
                'symmetric': True,
                'observer': MovingAverageMinMaxObserver(),
                'is_activation': False,
            }
        )
    
    return LayerQuantConfig(
        weight_quantizer=weight_spec,
        activation_quantizer=activation_spec,
        bias_quantizer=bias_spec,
    )
