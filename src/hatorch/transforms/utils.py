"""
Model quantization utilities.

This module provides utilities for transforming standard PyTorch models
into quantized versions by replacing layers with their quantized equivalents.
"""

from typing import Optional, Dict
import torch
import torch.nn as nn

from hatorch.layers.quantized_conv2d import QuantConv2d
from hatorch.layers.quantized_conv2d_bn_relu import QuantConvBn2d, QuantConvBnReLU2d, QuantConvReLU2d
from hatorch.layers.quantized_linear import QuantLinear
from hatorch.layers.quantized_relu import QuantReLU
from hatorch.layers.quantized_maxpool2d import QuantMaxPool2d
from hatorch.layers.quantized_dropout import QuantDropout
from hatorch.layers.quantize import Quantize
from hatorch.layers.dequantize import Dequantize
from hatorch.transforms.config import LayerQuantConfig, ModelQuantConfig
from hatorch.quantizers.base import BaseQuantizer
from hatorch.quantizers.lsq import LsqQuantizer, ScaleApproximation


def quantize_model(
    model: nn.Module,
    config: ModelQuantConfig,
    inplace: bool = False,
    add_quantize: bool = True,
    add_dequantize: bool = True,
) -> nn.Module:
    """
    Transform a model by replacing standard layers with quantized versions.
    
    Args:
        model: Original PyTorch model
        config: Quantization configuration specifying which quantizers to use
        inplace: Whether to modify the model in-place (default: False)
        add_quantize: Whether to add a Quantize layer at the beginning (default: True)
        add_dequantize: Whether to add a Dequantize layer at the end (default: True)
        
    Returns:
        Quantized model
    """
    if not inplace:
        import copy
        model = copy.deepcopy(model)
    
    # Add Quantize and Dequantize layers directly into the model structure
    if add_quantize or add_dequantize:
        _inject_quantize_dequantize_layers(model, add_quantize, add_dequantize)
    
    # First pass: identify all quantizable layers to determine which is last
    quantizable_layers = _find_quantizable_layers(model)
    
    # Recursively replace layers
    _replace_layers_recursive(model, config, "", quantizable_layers)
    
    return model


def _find_quantizable_layers(module: nn.Module, prefix: str = "") -> list:
    """
    Find all quantizable layers (Conv2d, Linear) in the model.
    
    Args:
        module: Module to scan
        prefix: Current module path
        
    Returns:
        List of tuples (full_name, layer_type) for all quantizable layers
    """
    quantizable = []
    children_list = list(module.named_children())
    
    for i, (name, child) in enumerate(children_list):
        full_name = f"{prefix}.{name}" if prefix else name
        
        if isinstance(child, nn.Conv2d):
            quantizable.append((full_name, 'Conv2d'))
        elif isinstance(child, nn.Linear):
            quantizable.append((full_name, 'Linear'))
        elif hasattr(child, 'children') and len(list(child.children())) > 0:
            quantizable.extend(_find_quantizable_layers(child, full_name))
    
    return quantizable


def _inject_quantize_dequantize_layers(
    module: nn.Module,
    add_quantize: bool,
    add_dequantize: bool,
) -> None:
    """
    Inject Quantize and Dequantize layers into the model structure.
    
    This function finds the first Sequential container for Quantize (beginning)
    and the last Sequential container for Dequantize (end) to ensure proper placement.
    
    Args:
        module: Module to modify
        add_quantize: Whether to add Quantize layer at the beginning
        add_dequantize: Whether to add Dequantize layer at the end
    """
    # Find the first Sequential or similar container to inject layers
    children = list(module.named_children())
    
    if not children:
        return
    
    # Find first and last Sequential containers
    first_sequential_name = None
    first_sequential = None
    last_sequential_name = None
    last_sequential = None
    
    for name, child in children:
        if isinstance(child, nn.Sequential):
            if first_sequential is None:
                first_sequential_name = name
                first_sequential = child
            last_sequential_name = name
            last_sequential = child
    
    # Add Quantize to the first Sequential
    if add_quantize and first_sequential is not None:
        layers = [Quantize()]
        for name, layer in first_sequential.named_children():
            layers.append(layer)
        setattr(module, first_sequential_name, nn.Sequential(*layers))
    
    # Add Dequantize to the last Sequential
    if add_dequantize and last_sequential is not None:
        layers = []
        for name, layer in last_sequential.named_children():
            layers.append(layer)
        layers.append(Dequantize())
        setattr(module, last_sequential_name, nn.Sequential(*layers))
    
    # If no Sequential found, wrap all children
    if first_sequential is None:
        layers = []
        if add_quantize:
            layers.append(Quantize())
        
        children_to_wrap = []
        for name, child in children:
            children_to_wrap.append((name, child))
        
        for name, child in children_to_wrap:
            layers.append(child)
        
        if add_dequantize:
            layers.append(Dequantize())
        
        for name, _ in children_to_wrap:
            delattr(module, name)
        
        module.add_module('_quantized_sequential', nn.Sequential(*layers))


def _replace_layers_recursive(
    module: nn.Module,
    config: ModelQuantConfig,
    prefix: str = "",
    quantizable_layers: list = None,
    layer_index: list = None,
) -> None:
    """
    Recursively replace layers in a module with quantized versions.
    
    Detects and fuses common patterns:
    - Conv2d + BatchNorm2d + ReLU -> QuantConvBnReLU2d
    - Conv2d + BatchNorm2d -> QuantConvBn2d
    - Conv2d + ReLU -> QuantConvReLU2d
    - Conv2d -> QuantConv2d
    - Linear -> QuantLinear
    
    Args:
        module: Module to process
        config: Quantization configuration
        prefix: Current module path (for naming)
        quantizable_layers: List of all quantizable layer names (for tracking first/last)
        layer_index: Mutable list containing current index [idx]
    """
    if quantizable_layers is None:
        quantizable_layers = []
    if layer_index is None:
        layer_index = [0]
    
    children_list = list(module.named_children())
    skip_next = set()  # Track indices to skip due to fusion
    
    for i, (name, child) in enumerate(children_list):
        if i in skip_next:
            continue
            
        full_name = f"{prefix}.{name}" if prefix else name
        
        # Determine if this is first or last layer
        is_first_layer = (layer_index[0] == 0) if quantizable_layers else True
        is_last_layer = (layer_index[0] == len(quantizable_layers) - 1) if quantizable_layers else False
        
        # Get configuration for this layer
        layer_config = config.get_config_for_layer(full_name, is_first_layer=is_first_layer, is_last_layer=is_last_layer)
        
        # Try to detect Conv2d fusion patterns
        if isinstance(child, nn.Conv2d):
            # Look ahead for BatchNorm2d and/or ReLU
            next_bn = None
            next_relu = None
            bn_name = None
            relu_name = None

            # Check for BatchNorm after Conv
            if i + 1 < len(children_list):
                next_name, next_child = children_list[i + 1]
                if isinstance(next_child, nn.BatchNorm2d):
                    next_bn = next_child
                    bn_name = next_name

                    # Check for ReLU after BatchNorm
                    if i + 2 < len(children_list):
                        relu_candidate_name, relu_candidate = children_list[i + 2]
                        if isinstance(relu_candidate, nn.ReLU):
                            next_relu = relu_candidate
                            relu_name = relu_candidate_name
                elif isinstance(next_child, nn.ReLU):
                    # Conv + ReLU (no BatchNorm)
                    next_relu = next_child
                    relu_name = next_name
            
            # Create the appropriate fused layer
            if next_bn is not None and next_relu is not None:
                # Conv + BN + ReLU fusion
                quant_layer = _create_quant_conv_bn_relu(child, next_bn, layer_config)
                setattr(module, name, quant_layer)
                # Remove the BN and ReLU layers
                delattr(module, bn_name)
                delattr(module, relu_name)
                skip_next.add(i + 1)
                skip_next.add(i + 2)
                layer_index[0] += 1
            elif next_bn is not None:
                # Conv + BN fusion
                quant_layer = _create_quant_conv_bn(child, next_bn, layer_config)
                setattr(module, name, quant_layer)
                # Remove the BN layer
                delattr(module, bn_name)
                skip_next.add(i + 1)
                layer_index[0] += 1
            elif next_relu is not None:
                # Conv + ReLU fusion
                quant_layer = _create_quant_conv_relu(child, layer_config)
                setattr(module, name, quant_layer)
                # Remove the ReLU layer
                delattr(module, relu_name)
                skip_next.add(i + 1)
                layer_index[0] += 1
            else:
                # Just Conv2d
                quant_layer = _create_quant_conv2d(child, layer_config)
                setattr(module, name, quant_layer)
                layer_index[0] += 1
        
        # Replace Linear layers
        elif isinstance(child, nn.Linear):
            quant_layer = _create_quant_linear(child, layer_config)
            setattr(module, name, quant_layer)
            layer_index[0] += 1
        
        # Replace standalone ReLU layers (not fused with Conv)
        elif isinstance(child, nn.ReLU):
            quant_layer = QuantReLU(inplace=child.inplace)
            setattr(module, name, quant_layer)
        
        # Replace MaxPool2d layers
        elif isinstance(child, nn.MaxPool2d):
            quant_layer = QuantMaxPool2d(
                kernel_size=child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                dilation=child.dilation,
                return_indices=child.return_indices,
                ceil_mode=child.ceil_mode
            )
            setattr(module, name, quant_layer)
        
        # Replace Dropout layers
        elif isinstance(child, nn.Dropout):
            quant_layer = QuantDropout(p=child.p, inplace=child.inplace)
            setattr(module, name, quant_layer)
        
        # Always recursively process child modules (for nested structures)
        elif hasattr(child, 'children') and len(list(child.children())) > 0:
            _replace_layers_recursive(child, config, full_name, quantizable_layers, layer_index)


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
        weight_quantizer = config.weight_quantizer.create_quantizer(conv.out_channels)
    
    activation_quantizer = None
    if config.activation_quantizer is not None:
        activation_quantizer = config.activation_quantizer.create_quantizer()
    
    bias_quantizer = None
    if config.bias_quantizer is not None:
        bias_quantizer = config.bias_quantizer
    
    # Create quantized layer
    return QuantConv2d.from_conv2d(
        conv,
        weight_quantizer=weight_quantizer,
        activation_quantizer=activation_quantizer,
        bias_quantizer=bias_quantizer,
    )


def _create_quant_conv_bn(
    conv: nn.Conv2d,
    bn: nn.BatchNorm2d,
    config: LayerQuantConfig,
) -> QuantConvBn2d:
    """
    Create a QuantConvBn2d from Conv2d and BatchNorm2d layers.
    
    Args:
        conv: Original Conv2d layer
        bn: Original BatchNorm2d layer
        config: Layer quantization configuration
        
    Returns:
        QuantConvBn2d layer
    """
    # Create quantizers from config
    weight_quantizer = None
    if config.weight_quantizer is not None:
        weight_quantizer = config.weight_quantizer.create_quantizer(conv.out_channels)
    
    activation_quantizer = None
    if config.activation_quantizer is not None:
        activation_quantizer = config.activation_quantizer.create_quantizer()
    
    bias_quantizer = None
    if config.bias_quantizer is not None:
        bias_quantizer = config.bias_quantizer
    
    # Create fused quantized layer
    return QuantConvBn2d.from_conv_bn(
        conv,
        bn,
        weight_quantizer=weight_quantizer,
        activation_quantizer=activation_quantizer,
        bias_quantizer=bias_quantizer,
        freeze_bn=False,
    )


def _create_quant_conv_bn_relu(
    conv: nn.Conv2d,
    bn: nn.BatchNorm2d,
    config: LayerQuantConfig,
) -> QuantConvBnReLU2d:
    """
    Create a QuantConvBnReLU2d from Conv2d, BatchNorm2d, and ReLU layers.
    
    Args:
        conv: Original Conv2d layer
        bn: Original BatchNorm2d layer
        config: Layer quantization configuration
        
    Returns:
        QuantConvBnReLU2d layer
    """
    # Create quantizers from config
    weight_quantizer = None
    if config.weight_quantizer is not None:
        weight_quantizer = config.weight_quantizer.create_quantizer(conv.out_channels)
    
    activation_quantizer = None
    if config.activation_quantizer is not None:
        activation_quantizer = config.activation_quantizer.create_quantizer()
    
    bias_quantizer = None
    if config.bias_quantizer is not None:
        bias_quantizer = config.bias_quantizer
    
    # Create fused quantized layer
    return QuantConvBnReLU2d.from_conv_bn(
        conv,
        bn,
        weight_quantizer=weight_quantizer,
        activation_quantizer=activation_quantizer,
        bias_quantizer=bias_quantizer,
        freeze_bn=False,
    )


def _create_quant_conv_relu(
    conv: nn.Conv2d,
    config: LayerQuantConfig,
) -> QuantConvReLU2d:
    """
    Create a QuantConvReLU2d from Conv2d and ReLU layers.
    
    Args:
        conv: Original Conv2d layer
        config: Layer quantization configuration
        
    Returns:
        QuantConvReLU2d layer
    """
    # Create quantizers from config
    weight_quantizer = None
    if config.weight_quantizer is not None:
        weight_quantizer = config.weight_quantizer.create_quantizer(conv.out_channels)
    
    activation_quantizer = None
    if config.activation_quantizer is not None:
        activation_quantizer = config.activation_quantizer.create_quantizer()
    
    bias_quantizer = None
    if config.bias_quantizer is not None:
        bias_quantizer = config.bias_quantizer
    
    # Create fused quantized layer
    return QuantConvReLU2d.from_conv(
        conv,
        weight_quantizer=weight_quantizer,
        activation_quantizer=activation_quantizer,
        bias_quantizer=bias_quantizer,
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
        weight_quantizer = config.weight_quantizer.create_quantizer(linear.out_features)
    
    activation_quantizer = None
    if config.activation_quantizer is not None:
        activation_quantizer = config.activation_quantizer.create_quantizer()
    
    bias_quantizer = None
    if config.bias_quantizer is not None:
        bias_quantizer = config.bias_quantizer
    
    # Create quantized layer
    return QuantLinear.from_linear(
        linear,
        weight_quantizer=weight_quantizer,
        activation_quantizer=activation_quantizer,
        bias_quantizer=bias_quantizer,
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

def freeze_model_parameters(model: nn.Module) -> Dict[int, bool]:
    # start by storing the requires_grad state of each parameter in a dict
    param_states = {id(p): p.requires_grad for p in model.parameters()}

    # then set requires_grad to False for all parameters
    for param in model.parameters():
        param.requires_grad = False

    return param_states

def unfreeze_model_parameters(model: nn.Module, param_states: Dict[int, bool]) -> None:
    # restore the requires_grad state of each parameter from the provided dict
    for param in model.parameters():
        if id(param) in param_states:
            param.requires_grad = param_states[id(param)]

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
        'QuantConvBn2d': 0,
        'QuantConvReLU2d': 0,
        'QuantConvBnReLU2d': 0,
        'QuantLinear': 0,
        'QuantReLU': 0,
        'QuantMaxPool2d': 0,
        'QuantDropout': 0,
        'Quantize': 0,
        'Dequantize': 0,
        'Quantizers': 0,
    }
    
    for module in model.modules():
        if isinstance(module, QuantConvBnReLU2d):
            counts['QuantConvBnReLU2d'] += 1
        elif isinstance(module, QuantConvBn2d):
            counts['QuantConvBn2d'] += 1
        elif isinstance(module, QuantConvReLU2d):
            counts['QuantConvReLU2d'] += 1
        elif isinstance(module, QuantConv2d):
            counts['QuantConv2d'] += 1
        elif isinstance(module, QuantLinear):
            counts['QuantLinear'] += 1
        elif isinstance(module, QuantReLU):
            counts['QuantReLU'] += 1
        elif isinstance(module, QuantMaxPool2d):
            counts['QuantMaxPool2d'] += 1
        elif isinstance(module, QuantDropout):
            counts['QuantDropout'] += 1
        elif isinstance(module, Quantize):
            counts['Quantize'] += 1
        elif isinstance(module, Dequantize):
            counts['Dequantize'] += 1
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
        if isinstance(module, (QuantConv2d, QuantConvBn2d, QuantConvReLU2d, QuantConvBnReLU2d, QuantLinear)):
            print(f"\n{name} ({type(module).__name__}):")
            print(f"  Weight quantizer: {type(module.weight_quantizer).__name__}")
            print(f"  Activation quantizer: {type(module.activation_quantizer).__name__}")
            print(f"  Bias quantizer: {type(module.bias_quantizer).__name__}")
    
    print("=" * 80)


def set_scale_approximation(
    model: nn.Module,
    approximation: ScaleApproximation,
    fixed_point_bits: Optional[int] = None,
    weights_only: bool = False,
    activations_only: bool = False,
) -> None:
    """
    Dynamically change the scale approximation method for all LSQ quantizers in a model.
    
    This is useful for switching between training (no approximation) and inference
    (power-of-two or fixed-point approximation) modes.
    
    Args:
        model: Model containing LSQ quantizers
        approximation: Scale approximation method to set
        fixed_point_bits: Number of fractional bits (only used for FIXED_POINT)
        weights_only: Only update weight quantizers (default: False)
        activations_only: Only update activation quantizers (default: False)
        
    Example:
        >>> # Train with exact scales
        >>> set_scale_approximation(model, ScaleApproximation.NONE)
        >>> trainer.train()
        >>> 
        >>> # Evaluate with power-of-two approximation
        >>> set_scale_approximation(model, ScaleApproximation.POWER_OF_TWO)
        >>> trainer.evaluate()
        >>> 
        >>> # Deploy with fixed-point approximation (8 fractional bits)
        >>> set_scale_approximation(model, ScaleApproximation.FIXED_POINT, fixed_point_bits=8)
    """
    if weights_only and activations_only:
        raise ValueError("Cannot specify both weights_only and activations_only")
    
    for module in model.modules():
        if isinstance(module, LsqQuantizer):
            # Filter based on quantizer type
            if weights_only and module.is_activation:
                continue
            if activations_only and not module.is_activation:
                continue
            
            # Update approximation settings
            module.scale_approximation = approximation
            if fixed_point_bits is not None:
                module.fixed_point_bits = fixed_point_bits

