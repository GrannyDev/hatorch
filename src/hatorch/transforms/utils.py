"""
Model quantization utilities.

This module provides utilities for transforming standard PyTorch models
into quantized versions by replacing layers with their quantized equivalents.
"""

from typing import Optional, Dict
import torch
import torch.nn as nn

from hatorch.layers.quantized_conv2d import QuantConv2d
from hatorch.layers.quantized_linear import QuantLinear
from hatorch.transforms.config import LayerQuantConfig, ModelQuantConfig
from hatorch.quantizers.base import BaseQuantizer


def quantize_model(
    model: nn.Module,
    config: ModelQuantConfig,
    inplace: bool = False,
) -> nn.Module:
    """
    Transform a model by replacing standard layers with quantized versions.
    
    Args:
        model: Original PyTorch model
        config: Quantization configuration specifying which quantizers to use
        inplace: Whether to modify the model in-place (default: False)
        
    Returns:
        Quantized model
    """
    if not inplace:
        import copy
        model = copy.deepcopy(model)
    
    # Recursively replace layers
    _replace_layers_recursive(model, config, "")
    
    return model


def _replace_layers_recursive(
    module: nn.Module,
    config: ModelQuantConfig,
    prefix: str = "",
    is_first_quantized_layer: bool = True,
) -> None:
    """
    Recursively replace layers in a module with quantized versions.
    
    Args:
        module: Module to process
        config: Quantization configuration
        prefix: Current module path (for naming)
        is_first_quantized_layer: Whether we haven't encountered a quantized layer yet
    """
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        
        # Get configuration for this layer
        layer_config = config.get_config_for_layer(full_name, is_first_layer=is_first_quantized_layer)
        
        # Replace Conv2d layers
        if isinstance(child, nn.Conv2d):
            quant_layer = _create_quant_conv2d(child, layer_config)
            setattr(module, name, quant_layer)
            is_first_quantized_layer = False  # Mark that we've seen a quantized layer
        # Replace Linear layers
        elif isinstance(child, nn.Linear):
            # Linear layers are never first layer (only first Conv2d is)
            # So override the flag for Linear layer config
            linear_config = config.get_config_for_layer(full_name, is_first_layer=False)
            quant_layer = _create_quant_linear(child, linear_config)
            setattr(module, name, quant_layer)
        
        # Always recursively process child modules (for nested structures)
        if hasattr(child, 'children') and len(list(child.children())) > 0:
            _replace_layers_recursive(child, config, full_name, is_first_quantized_layer)


def _create_quant_conv2d(
    conv: nn.Conv2d,
    config: LayerQuantConfig,
) -> QuantConv2d:
    """
    Create a QuantConv2d from a Conv2d layer with specified configuration.
    
    Args:
        conv: Original Conv2d layer
        config: Layer quantization configuration
        
    Returns:
        QuantConv2d layer
    """
    # Create quantizers from config
    weight_quantizer = None
    if config.weight_quantizer is not None:
        weight_quantizer = config.weight_quantizer.create_quantizer()
    
    activation_quantizer = None
    if config.activation_quantizer is not None:
        activation_quantizer = config.activation_quantizer.create_quantizer()
        # Set num_channels for activation quantizer to use layer's output channels
        if hasattr(activation_quantizer, 'num_channels') and hasattr(activation_quantizer, 'is_activation'):
            if activation_quantizer.is_activation:
                activation_quantizer.num_channels = conv.out_channels
    
    bias_quantizer = None
    if config.bias_quantizer is not None:
        bias_quantizer = config.bias_quantizer.create_quantizer()
    
    # Create quantized layer
    return QuantConv2d.from_conv2d(
        conv,
        weight_quantizer=weight_quantizer,
        activation_quantizer=activation_quantizer,
        bias_quantizer=bias_quantizer,
        return_quant_tensor=False,
    )


def _create_quant_linear(
    linear: nn.Linear,
    config: LayerQuantConfig,
) -> QuantLinear:
    """
    Create a QuantLinear from a Linear layer with specified configuration.
    
    Args:
        linear: Original Linear layer
        config: Layer quantization configuration
        
    Returns:
        QuantLinear layer
    """
    # Create quantizers from config
    weight_quantizer = None
    if config.weight_quantizer is not None:
        weight_quantizer = config.weight_quantizer.create_quantizer()
    
    activation_quantizer = None
    if config.activation_quantizer is not None:
        activation_quantizer = config.activation_quantizer.create_quantizer()
        # Set num_channels for activation quantizer to use layer's output channels
        if hasattr(activation_quantizer, 'num_channels') and hasattr(activation_quantizer, 'is_activation'):
            if activation_quantizer.is_activation:
                activation_quantizer.num_channels = linear.out_features
    
    bias_quantizer = None
    if config.bias_quantizer is not None:
        bias_quantizer = config.bias_quantizer.create_quantizer()
    
    # Create quantized layer
    return QuantLinear.from_linear(
        linear,
        weight_quantizer=weight_quantizer,
        activation_quantizer=activation_quantizer,
        bias_quantizer=bias_quantizer,
        return_quant_tensor=False,
    )


def set_quantizers_to_mode(
    model: nn.Module,
    mode: str,
) -> None:
    """
    Set all quantizers in a model to a specific mode.
    
    Args:
        model: Model containing quantizers
        mode: Mode to set ('calibration', 'training', 'eval', 'disable', 'enable')
    """
    for module in model.modules():
        if isinstance(module, BaseQuantizer):
            if mode == 'calibration':
                module.calibration_mode_(True)
                module.enable()
            elif mode == 'training':
                module.calibration_mode_(False)
                module.enable()
                module.train()
            elif mode == 'eval':
                module.calibration_mode_(False)
                module.enable()
                module.eval()
            elif mode == 'disable':
                module.disable()
            elif mode == 'enable':
                module.enable()
            else:
                raise ValueError(f"Unknown mode: {mode}")


def calibrate_model(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    num_batches: int = 100,
    device: Optional[torch.device] = None,
) -> None:
    """
    Calibrate quantizers in a model using data from a dataloader.
    
    This runs the model in calibration mode to collect statistics for
    initializing quantization parameters.
    
    Args:
        model: Model with quantizers to calibrate
        dataloader: DataLoader providing calibration data
        num_batches: Number of batches to use for calibration
        device: Device to run calibration on (default: model's current device)
    """
    # Set model to calibration mode
    model.eval()
    set_quantizers_to_mode(model, 'calibration')
    
    # Determine device
    if device is None:
        device = next(model.parameters()).device
    
    # Run calibration
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_batches:
                break
            
            # Handle different batch formats
            if isinstance(batch, (tuple, list)):
                inputs = batch[0]
            else:
                inputs = batch
            
            # If inputs has an extra batch dimension from DataLoader collation, squeeze it
            # This happens when the dataset items are already batched
            if inputs.dim() == 5 and inputs.size(0) == 1:
                inputs = inputs.squeeze(0)
            
            inputs = inputs.to(device)
            
            # Forward pass to collect statistics
            model(inputs)
    
    # Initialize quantizers from collected statistics
    for module in model.modules():
        if isinstance(module, BaseQuantizer):
            if module.observer is not None and module.observer.count > 0:
                module.initialize_from_observer()
    
    # Set back to training mode
    set_quantizers_to_mode(model, 'training')


def freeze_quantizer_parameters(model: nn.Module) -> None:
    """
    Freeze all quantizer parameters (e.g., scales) in a model.
    
    Useful for fine-tuning only the weights while keeping quantization fixed.
    
    Args:
        model: Model containing quantizers
    """
    for module in model.modules():
        if isinstance(module, BaseQuantizer):
            for param in module.parameters():
                param.requires_grad = False


def unfreeze_quantizer_parameters(model: nn.Module) -> None:
    """
    Unfreeze all quantizer parameters in a model.
    
    Args:
        model: Model containing quantizers
    """
    for module in model.modules():
        if isinstance(module, BaseQuantizer):
            for param in module.parameters():
                param.requires_grad = True


def count_quantized_layers(model: nn.Module) -> Dict[str, int]:
    """
    Count the number of quantized layers in a model.
    
    Args:
        model: Model to analyze
        
    Returns:
        Dictionary with counts of different quantized layer types
    """
    counts = {
        'QuantConv2d': 0,
        'QuantLinear': 0,
        'Quantizers': 0,
    }
    
    for module in model.modules():
        if isinstance(module, QuantConv2d):
            counts['QuantConv2d'] += 1
        elif isinstance(module, QuantLinear):
            counts['QuantLinear'] += 1
        elif isinstance(module, BaseQuantizer):
            counts['Quantizers'] += 1
    
    return counts


def print_quantization_summary(model: nn.Module) -> None:
    """
    Print a summary of quantization configuration in a model.
    
    Args:
        model: Model to summarize
    """
    print("=" * 80)
    print("Quantization Summary")
    print("=" * 80)
    
    counts = count_quantized_layers(model)
    print(f"\nQuantized Layers:")
    for layer_type, count in counts.items():
        print(f"  {layer_type}: {count}")
    
    print(f"\nQuantizer Details:")
    print("-" * 80)
    
    for name, module in model.named_modules():
        if isinstance(module, (QuantConv2d, QuantLinear)):
            print(f"\n{name} ({type(module).__name__}):")
            print(f"  Weight quantizer: {type(module.weight_quantizer).__name__}")
            print(f"  Activation quantizer: {type(module.activation_quantizer).__name__}")
            print(f"  Bias quantizer: {type(module.bias_quantizer).__name__}")
    
    print("=" * 80)
