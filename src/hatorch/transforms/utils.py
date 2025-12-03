"""
Model quantization utilities.

This module provides utilities for transforming standard PyTorch models
into quantized versions by replacing layers with their quantized equivalents.
"""

from typing import Callable, Dict, Optional
import torch
import torch.nn as nn

from hatorch.layers.int.int_conv2d import IntConv2d
from hatorch.layers.int.int_linear import IntLinear
from hatorch.transforms.config import LayerQuantConfig, ModelQuantConfig
from hatorch.quantizers import BaseQuantizer

ReplacementFactory = Callable[[nn.Module, LayerQuantConfig, str, bool], nn.Module]


def quantize_model(
    model: nn.Module,
    config: ModelQuantConfig,
    inplace: bool = False,
    replacements: Optional[Dict[type, ReplacementFactory]] = None,
) -> nn.Module:
    """
    Transform a model by replacing standard layers with quantized versions.

    Args:
        model: Original PyTorch model
        config: Quantization configuration specifying which quantizers to use
        inplace: Whether to modify the model in-place (default: False)
        replacements: Mapping from source module type to a factory that returns the
            quantized replacement. If None, defaults to replacing Conv2d/Linear with
            IntConv2d/IntLinear, respectively.

    Returns:
        Quantized model
    """
    if not inplace:
        import copy

        model = copy.deepcopy(model)

    effective_replacements = replacements or {
        nn.Conv2d: lambda mod, cfg, name, is_first: _create_quant_conv2d(mod, cfg),
        nn.Linear: lambda mod, cfg, name, is_first: _create_quant_linear(mod, cfg),
    }

    # Recursively replace layers
    _replace_layers_recursive(model, config, "", True, effective_replacements)

    return model


def _replace_layers_recursive(
    module: nn.Module,
    config: ModelQuantConfig,
    prefix: str = "",
    is_first_quantized_layer: bool = True,
    replacements: Optional[Dict[type, ReplacementFactory]] = None,
) -> None:
    """
    Recursively replace layers in a module with quantized versions.

    Args:
        module: Module to process
        config: Quantization configuration
        prefix: Current module path (for naming)
        is_first_quantized_layer: Whether we haven't encountered a quantized layer yet
        replacements: Mapping from source module type to replacement factory
    """
    replacements = replacements or {}
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name

        # Decide whether this layer can be considered "first"
        is_first_layer = is_first_quantized_layer and isinstance(child, nn.Conv2d)

        # Get configuration for this layer
        layer_config = config.get_config_for_layer(
            full_name, is_first_layer=is_first_layer
        )

        factory = replacements.get(type(child))
        if factory is not None:
            quant_layer = factory(child, layer_config, full_name, is_first_layer)
            setattr(module, name, quant_layer)
            is_first_quantized_layer = False

        # Always recursively process child modules (for nested structures)
        if hasattr(child, "children") and len(list(child.children())) > 0:
            _replace_layers_recursive(
                child, config, full_name, is_first_quantized_layer, replacements
            )


def _create_quant_conv2d(
    conv: nn.Conv2d,
    config: LayerQuantConfig,
) -> IntConv2d:
    """
    Create an IntConv2d from a Conv2d layer with specified configuration.

    Args:
        conv: Original Conv2d layer
        config: Layer quantization configuration

    Returns:
        IntConv2d layer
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
        bias_quantizer = config.bias_quantizer.create_quantizer()

    # Create quantized layer
    return IntConv2d.from_conv2d(
        conv,
        weight_quantizer=weight_quantizer,
        activation_quantizer=activation_quantizer,
        bias_quantizer=bias_quantizer,
        return_quant_tensor=False,
    )


def _create_quant_linear(
    linear: nn.Linear,
    config: LayerQuantConfig,
) -> IntLinear:
    """
    Create an IntLinear from a Linear layer with specified configuration.

    Args:
        linear: Original Linear layer
        config: Layer quantization configuration

    Returns:
        IntLinear layer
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
        bias_quantizer = config.bias_quantizer.create_quantizer()

    # Create quantized layer
    return IntLinear.from_linear(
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
            if mode == "calibration":
                module.calibration_mode_(True)
                module.enable()
            elif mode == "training":
                module.calibration_mode_(False)
                module.enable()
                module.train()
            elif mode == "eval":
                module.calibration_mode_(False)
                module.enable()
                module.eval()
            elif mode == "disable":
                module.disable()
            elif mode == "enable":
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
        "IntConv2d": 0,
        "IntLinear": 0,
        "Quantizers": 0,
    }

    for module in model.modules():
        if isinstance(module, IntConv2d):
            counts["IntConv2d"] += 1
        elif isinstance(module, IntLinear):
            counts["IntLinear"] += 1
        elif isinstance(module, BaseQuantizer):
            counts["Quantizers"] += 1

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
        if isinstance(module, (IntConv2d, IntLinear)):
            print(f"\n{name} ({type(module).__name__}):")
            print(f"  Weight quantizer: {type(module.weight_quantizer).__name__}")
            print(
                f"  Activation quantizer: {type(module.activation_quantizer).__name__}"
            )
            print(f"  Bias quantizer: {type(module.bias_quantizer).__name__}")

    print("=" * 80)
