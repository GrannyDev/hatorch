"""
Configuration classes for quantization.

This module provides configuration classes to specify which quantizers
should be used for different components (weights, activations, bias) in quantized layers.
"""

from typing import Optional, Type, Dict, Any
from dataclasses import dataclass, field
import copy

from torch import Tensor

from hatorch.utils.logger import logger
from hatorch.quantizers.lsq import LsqQuantizer, ScaleApproximation
from hatorch.quantizers.bias.bias_quantizer import BiasQuantizer


@dataclass
class QuantizerSpec:
    """
    Specification for a quantizer instance.

    Attributes:
        quantizer_class: The quantizer class to instantiate
        is_activation: Whether this quantizer is for activations (True) or weights (False)
        symmetric: Whether to use symmetric quantization around zero
        per_channel: Whether to use per-channel quantization
        kwargs: Additional keyword arguments to pass to the quantizer constructor
    """
    quantizer_class: Type
    is_activation: bool
    symmetric: bool
    per_channel: bool
    kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate the quantizer specification."""
        if self.is_activation:
            if self.per_channel:
                logger.warning(
                    "Per-channel quantization is unsupported for activations. This will be ignored.")
                self.per_channel = False
        else:
            if not self.symmetric:
                logger.warning(
                    "Asymmetric quantization for weights is unsupported by the lowering process. This will be ignored.")
                self.symmetric = True

    def create_quantizer(self, num_channels: Optional[int] = None):
        """
        Create an instance of the quantizer.

        Returns:
            Instantiated quantizer
        """

        # Deep copy kwargs to avoid sharing mutable objects (like observers) between quantizers
        kwargs_copy = copy.deepcopy(self.kwargs)
        return self.quantizer_class(self.is_activation, self.symmetric, self.per_channel, num_channels, **kwargs_copy)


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
    bias_quantizer: Optional[BiasQuantizer] = None
    
    def __post_init__(self):
        """Validate configuration."""
        # Ensure specs are QuantizerSpec instances or None
        if self.weight_quantizer is not None and not isinstance(self.weight_quantizer, QuantizerSpec):
            raise TypeError("weight_quantizer must be a QuantizerSpec or None")
        if self.activation_quantizer is not None and not isinstance(self.activation_quantizer, QuantizerSpec):
            raise TypeError("activation_quantizer must be a QuantizerSpec or None")
        if self.bias_quantizer is not None and not isinstance(self.bias_quantizer, BiasQuantizer):
            raise TypeError("bias_quantizer must be a BiasQuantizer or None")


@dataclass
class ModelQuantConfig:
    """
    Quantization configuration for an entire model.
    
    Provides default quantization settings and per-layer overrides.
    
    Attributes:
        default_config: Default configuration for all layers
        layer_configs: Dictionary mapping layer names to specific configurations
        first_layer_config: Optional configuration specifically for the first quantized layer
        last_layer_config: Optional configuration specifically for the last quantized layer
        first_layer_symmetric_activation: Whether first layer activation should be symmetric (default: True)
        scale_approximation: Scale approximation method (NONE, POWER_OF_TWO, FIXED_POINT)
        fixed_point_bits: Number of fractional bits for fixed-point approximation
        fold_batch_norm: Whether to fold BN into conv during QAT (default: True)
    """
    default_config: LayerQuantConfig
    layer_configs: Dict[str, LayerQuantConfig] = field(default_factory=dict)
    first_layer_config: Optional[LayerQuantConfig] = None
    last_layer_config: Optional[LayerQuantConfig] = None
    first_layer_symmetric_activation: bool = True
    scale_approximation: ScaleApproximation = ScaleApproximation.NONE
    fixed_point_bits: int = 32
    fold_batch_norm: bool = True
    
    def get_config_for_layer(self, layer_name: str, is_first_layer: bool = False, is_last_layer: bool = False) -> LayerQuantConfig:
        """
        Get quantization configuration for a specific layer.
        
        Args:
            layer_name: Name/identifier of the layer
            is_first_layer: Whether this is the first quantized layer
            is_last_layer: Whether this is the last quantized layer
            
        Returns:
            LayerQuantConfig for the specified layer (falls back to default if not specified)
        """
        import copy
        
        # Priority: layer_configs > first/last_layer_config > default_config
        if layer_name in self.layer_configs:
            base_config = self.layer_configs[layer_name]
        elif is_last_layer and self.last_layer_config is not None:
            base_config = self.last_layer_config
        elif is_first_layer and self.first_layer_config is not None:
            base_config = self.first_layer_config
        else:
            base_config = self.default_config
        
        # If first layer and we need symmetric activation, modify the config
        if is_first_layer and self.first_layer_symmetric_activation and base_config.activation_quantizer is not None:
            # Deep copy to avoid modifying the original
            config = copy.deepcopy(base_config)
            # Modify activation quantizer to be signed
            if 'signed' in config.activation_quantizer.kwargs:
                config.activation_quantizer.kwargs['signed'] = True
            return config
        
        return base_config


@dataclass(frozen=True)
class ManualWeightBits:
    """Explicit manual weight quantization settings."""

    bits: int | Tensor


@dataclass(frozen=True)
class AutoWeightBits:
    """Auto-determined non-uniform weight quantization settings."""

    codebook_bits: int
    target_min: Optional[int] = None
    target_max: Optional[int] = None
    learnable_codebook: bool = False
    initializer: str = "gaussian_quantile"
    target_utilization: Optional[float] = None


def manual_weight_bits(bits: int | Tensor) -> ManualWeightBits:
    """
    Build explicit manual weight quantization settings.

    Args:
        bits: Manual weight quantization setting (e.g., LSQ bit width or non-uniform steps tensor)
    """
    if bits is None:
        raise ValueError("Manual weight settings require `bits` (e.g., LSQ_BITS or NU_STEPS).")
    return ManualWeightBits(bits=bits)


def auto_weight_bits(
    codebook_bits: int,
    target_min: Optional[int] = None,
    target_max: Optional[int] = None,
    learnable_codebook: bool = False,
    initializer: str = "gaussian_quantile",
    target_utilization: Optional[float] = None,
) -> AutoWeightBits:
    """
    Build explicit auto weight quantization settings.

    Args:
        codebook_bits: Number of bits used to define 2**N auto-determined levels
        target_min: Optional minimum integer target value
        target_max: Optional maximum integer target value
        learnable_codebook: Whether auto-determined codebook values should be learnable
        initializer: Auto-codebook initializer
            ('gaussian_quantile', 'lloyd_max')
        target_utilization: Optional desired utilization ratio in (0, 1]
            for a second scale-shrink pass to widen selected code span.
    """
    if codebook_bits < 1:
        raise ValueError("codebook_bits must be >= 1")
    if (target_min is None) != (target_max is None):
        raise ValueError("target_min and target_max must be both set or both None.")
    if target_min is not None and target_max is not None and target_min >= target_max:
        raise ValueError("target_min must be smaller than target_max.")
    if not isinstance(learnable_codebook, bool):
        raise ValueError("learnable_codebook must be a bool.")
    if initializer not in {"gaussian_quantile", "lloyd_max"}:
        raise ValueError(
            "initializer must be one of {'gaussian_quantile', 'lloyd_max'}."
        )
    if target_utilization is not None and not (0.0 < float(target_utilization) <= 1.0):
        raise ValueError("target_utilization must be in (0, 1].")
    return AutoWeightBits(
        codebook_bits=codebook_bits,
        target_min=target_min,
        target_max=target_max,
        learnable_codebook=learnable_codebook,
        initializer=initializer,
        target_utilization=target_utilization,
    )


def _resolve_weight_settings(
    weight_bits: int | Tensor | ManualWeightBits | AutoWeightBits,
    auto_determine_weights: Optional[int] = None,
    auto_determine_weights_min: Optional[int] = None,
    auto_determine_weights_max: Optional[int] = None,
    auto_determine_weights_learnable_codebook: bool = False,
    auto_determine_weights_initializer: str = "gaussian_quantile",
    auto_determine_weights_target_utilization: Optional[float] = None,
) -> tuple[int | Tensor, Optional[int], Optional[int], Optional[int], bool, str, Optional[float]]:
    """
    Resolve manual/auto weight settings.

    Returns:
        Tuple of:
        (
            effective_bit_width_or_steps,
            auto_bits,
            auto_min,
            auto_max,
            auto_learnable_codebook,
            auto_initializer,
            auto_target_utilization,
        )
    """
    if not isinstance(auto_determine_weights_learnable_codebook, bool):
        raise ValueError("auto_determine_weights_learnable_codebook must be a bool.")
    if auto_determine_weights_initializer not in {
        "gaussian_quantile",
        "lloyd_max"
    }:
        raise ValueError(
            "auto_determine_weights_initializer must be one of "
            "{'gaussian_quantile', 'lloyd_max'}."
        )
    if (
        auto_determine_weights_target_utilization is not None
        and not (0.0 < float(auto_determine_weights_target_utilization) <= 1.0)
    ):
        raise ValueError("auto_determine_weights_target_utilization must be in (0, 1].")

    # Defensive compatibility: unwrap wrappers created from equivalent classes
    # loaded under a different module path (e.g. transforms.config vs hatorch.transforms.config).
    weight_bits_type_name = type(weight_bits).__name__
    if weight_bits_type_name == "ManualWeightBits" and hasattr(weight_bits, "bits") and not isinstance(weight_bits, ManualWeightBits):
        weight_bits = ManualWeightBits(bits=weight_bits.bits)
    elif (
        weight_bits_type_name == "AutoWeightBits"
        and hasattr(weight_bits, "codebook_bits")
        and hasattr(weight_bits, "target_min")
        and hasattr(weight_bits, "target_max")
        and not isinstance(weight_bits, AutoWeightBits)
    ):
        weight_bits = AutoWeightBits(
            codebook_bits=weight_bits.codebook_bits,
            target_min=weight_bits.target_min,
            target_max=weight_bits.target_max,
            learnable_codebook=getattr(weight_bits, "learnable_codebook", False),
            initializer=getattr(weight_bits, "initializer", "gaussian_quantile"),
            target_utilization=getattr(weight_bits, "target_utilization", None),
        )

    has_legacy_auto_args = any(
        value is not None
        for value in (auto_determine_weights, auto_determine_weights_min, auto_determine_weights_max)
    ) or (
        auto_determine_weights_learnable_codebook
        or auto_determine_weights_initializer != "gaussian_quantile"
        or auto_determine_weights_target_utilization is not None
    )

    if isinstance(weight_bits, (ManualWeightBits, AutoWeightBits)) and has_legacy_auto_args:
        raise ValueError(
            "Do not mix explicit weight mode wrappers with legacy auto_determine_weights arguments."
        )

    if isinstance(weight_bits, ManualWeightBits):
        if weight_bits.bits is None:
            raise ValueError("ManualWeightBits requires `bits` (e.g., LSQ_BITS or NU_STEPS).")
        return weight_bits.bits, None, None, None, False, "gaussian_quantile", None

    if isinstance(weight_bits, AutoWeightBits):
        if weight_bits.codebook_bits < 1:
            raise ValueError("AutoWeightBits.codebook_bits must be >= 1")
        if (weight_bits.target_min is None) != (weight_bits.target_max is None):
            raise ValueError("AutoWeightBits.target_min and target_max must be both set or both None.")
        if (
            weight_bits.target_min is not None
            and weight_bits.target_max is not None
            and weight_bits.target_min >= weight_bits.target_max
        ):
            raise ValueError("AutoWeightBits.target_min must be smaller than target_max.")
        if weight_bits.initializer not in {"gaussian_quantile", "lloyd_max"}:
            raise ValueError(
                "AutoWeightBits.initializer must be one of "
                "{'gaussian_quantile', 'lloyd_max'}."
            )
        if (
            weight_bits.target_utilization is not None
            and not (0.0 < float(weight_bits.target_utilization) <= 1.0)
        ):
            raise ValueError("AutoWeightBits.target_utilization must be in (0, 1].")
        return (
            weight_bits.codebook_bits,
            weight_bits.codebook_bits,
            weight_bits.target_min,
            weight_bits.target_max,
            weight_bits.learnable_codebook,
            weight_bits.initializer,
            weight_bits.target_utilization,
        )

    if auto_determine_weights is None:
        if auto_determine_weights_min is not None or auto_determine_weights_max is not None:
            raise ValueError("auto_determine_weights must be set when min/max bounds are provided.")
        if auto_determine_weights_learnable_codebook:
            raise ValueError(
                "auto_determine_weights_learnable_codebook can only be used when auto_determine_weights is set."
            )
        if auto_determine_weights_initializer != "gaussian_quantile":
            raise ValueError(
                "auto_determine_weights_initializer can only be used when auto_determine_weights is set."
            )
        if auto_determine_weights_target_utilization is not None:
            raise ValueError(
                "auto_determine_weights_target_utilization can only be used when auto_determine_weights is set."
            )
        return weight_bits, None, None, None, False, "gaussian_quantile", None

    if auto_determine_weights < 1:
        raise ValueError("auto_determine_weights must be >= 1")
    if (auto_determine_weights_min is None) != (auto_determine_weights_max is None):
        raise ValueError(
            "auto_determine_weights_min and auto_determine_weights_max must be both set or both None."
        )
    if (
        auto_determine_weights_min is not None
        and auto_determine_weights_max is not None
        and auto_determine_weights_min >= auto_determine_weights_max
    ):
        raise ValueError("auto_determine_weights_min must be smaller than auto_determine_weights_max.")

    return (
        auto_determine_weights,
        auto_determine_weights,
        auto_determine_weights_min,
        auto_determine_weights_max,
        auto_determine_weights_learnable_codebook,
        auto_determine_weights_initializer,
        auto_determine_weights_target_utilization,
    )


# Convenience functions for common configurations

def uniform_8bit_config(
    quantize_weights: bool = True,
    quantize_activations: bool = True,
    quantize_bias: bool = False,
    affine_activations: bool = True,
    per_channel_weights: bool = False,
) -> LayerQuantConfig:
    """
    Create a configuration for uniform 8-bit quantization.
    
    Args:
        quantize_weights: Whether to quantize weights
        quantize_activations: Whether to quantize activations
        quantize_bias: Whether to quantize bias
        affine_activations: Whether activations are affine (affects symmetry)
        per_channel_weights: Whether to use per-channel quantization for weights
        
    Returns:
        LayerQuantConfig with 8-bit LSQ quantizers
    """

    weight_spec = None
    if quantize_weights:
        weight_spec = QuantizerSpec(
            quantizer_class=LsqQuantizer,
            is_activation=False,
            symmetric=True,
            per_channel=per_channel_weights,
            kwargs={
                'bit_width': 8,
                'signed': True,
                'observer': None,
            }
        )

    activation_spec = None
    if quantize_activations:
        activation_spec = QuantizerSpec(
            quantizer_class=LsqQuantizer,
            is_activation=True,
            symmetric=not affine_activations,
            per_channel=False,
            kwargs={
                'bit_width': 8,
                'signed': False,
                'observer': None,
            }
        )

    bias_spec = None
    if quantize_bias:
        bias_spec = QuantizerSpec(
            quantizer_class=LsqQuantizer,
            is_activation=False,
            symmetric=True,
            per_channel=False,
            kwargs={
                'bit_width': 32,  # Typically higher precision for bias
                'signed': True,
                'observer': None,
            }
        )

    return LayerQuantConfig(
        weight_quantizer=weight_spec,
        activation_quantizer=activation_spec,
        bias_quantizer=bias_spec,
    )


def mixed_precision_config(
    weight_bits: int | Tensor | ManualWeightBits | AutoWeightBits = 8,
    activation_bits: int = 8,
    bias_bits: int = 32,
    affine_activations: bool = True,
    per_channel_weights: bool = False,
    scale_approximation: ScaleApproximation = ScaleApproximation.NONE,
    fixed_point_bits: int = 8,
    auto_determine_weights: Optional[int] = None,
    auto_determine_weights_min: Optional[int] = None,
    auto_determine_weights_max: Optional[int] = None,
    auto_determine_weights_learnable_codebook: bool = False,
    auto_determine_weights_initializer: str = "gaussian_quantile",
    auto_determine_weights_target_utilization: Optional[float] = None,
) -> LayerQuantConfig:
    """
    Create a mixed-precision quantization configuration.
    
    Args:
        weight_bits: Weight settings (manual int/Tensor or explicit wrappers)
        activation_bits: Bit width for activations
        bias_bits: Bit width for bias
        affine_activations: Whether activations are affine (affects symmetry)
        per_channel_weights: Whether to use per-channel quantization for weights
        scale_approximation: Scale approximation method (NONE, POWER_OF_TWO, FIXED_POINT)
        fixed_point_bits: Number of fractional bits for fixed-point approximation
        auto_determine_weights: If provided, automatically determine non-uniform
            weight targets from floating-point weights using 2**N levels, where
            N is this value.
        auto_determine_weights_min: Minimum integer target value for
            auto-determined non-uniform weights (optional).
        auto_determine_weights_max: Maximum integer target value for
            auto-determined non-uniform weights (optional).
        auto_determine_weights_learnable_codebook: Whether auto-determined
            codebook values are learnable (legacy compatibility arg).
        auto_determine_weights_initializer: Auto-codebook initializer
            ('gaussian_quantile', 'lloyd_max') for legacy args.
        auto_determine_weights_target_utilization: Optional desired utilization
            ratio in (0, 1] for a second scale-shrink pass (legacy args).
        
    Returns:
        LayerQuantConfig with specified bit widths
    """
    (
        resolved_weight_bits,
        resolved_auto_bits,
        resolved_auto_min,
        resolved_auto_max,
        resolved_auto_learnable_codebook,
        resolved_auto_initializer,
        resolved_auto_target_utilization,
    ) = _resolve_weight_settings(
        weight_bits=weight_bits,
        auto_determine_weights=auto_determine_weights,
        auto_determine_weights_min=auto_determine_weights_min,
        auto_determine_weights_max=auto_determine_weights_max,
        auto_determine_weights_learnable_codebook=auto_determine_weights_learnable_codebook,
        auto_determine_weights_initializer=auto_determine_weights_initializer,
        auto_determine_weights_target_utilization=auto_determine_weights_target_utilization,
    )

    weight_kwargs = {
        'bit_width': resolved_auto_bits if resolved_auto_bits is not None else resolved_weight_bits,
        'signed': True,
        'scale_approximation': scale_approximation,
        'fixed_point_bits': fixed_point_bits,
    }
    if resolved_auto_bits is not None:
        weight_kwargs['auto_determine_weights'] = resolved_auto_bits
        weight_kwargs['auto_determine_weights_min'] = resolved_auto_min
        weight_kwargs['auto_determine_weights_max'] = resolved_auto_max
        weight_kwargs['auto_determine_weights_learnable_codebook'] = resolved_auto_learnable_codebook
        weight_kwargs['auto_determine_weights_initializer'] = resolved_auto_initializer
        weight_kwargs['auto_determine_weights_target_utilization'] = resolved_auto_target_utilization

    weight_spec = QuantizerSpec(
        quantizer_class=LsqQuantizer,
        is_activation=False,
        symmetric=True,
        per_channel=per_channel_weights,
        kwargs=weight_kwargs
    )
    
    activation_spec = QuantizerSpec(
        quantizer_class=LsqQuantizer,
        is_activation=True,
        symmetric=not affine_activations,
        per_channel=False,
        kwargs={
            'bit_width': activation_bits,
            'signed': False,
            'scale_approximation': scale_approximation,
            'fixed_point_bits': fixed_point_bits,
        }
    )
    
    bias_quantizer = BiasQuantizer(bit_width=bias_bits, signed=True, enabled=True)
    
    return LayerQuantConfig(
        weight_quantizer=weight_spec,
        activation_quantizer=activation_spec,
        bias_quantizer=bias_quantizer,
    )


def create_model_config_with_edge_layers(
    default_weight_bits: int | Tensor | ManualWeightBits | AutoWeightBits = 8,
    default_activation_bits: int | Tensor = 8,
    first_layer_weight_bits: int | Tensor | ManualWeightBits | AutoWeightBits | None = None,
    first_layer_activation_bits: int = None,
    last_layer_weight_bits: int | Tensor | ManualWeightBits | AutoWeightBits | None = None,
    last_layer_activation_bits: int = None,
    bias_bits: int = 32,
    affine_activations: bool = True,
    per_channel_weights: bool = False,
    scale_approximation: ScaleApproximation = ScaleApproximation.NONE,
    fixed_point_bits: int = 8,
    fold_batch_norm: bool = True,
    auto_determine_weights: Optional[int] = None,
    auto_determine_weights_min: Optional[int] = None,
    auto_determine_weights_max: Optional[int] = None,
    auto_determine_weights_learnable_codebook: bool = False,
    auto_determine_weights_initializer: str = "gaussian_quantile",
    auto_determine_weights_target_utilization: Optional[float] = None,
) -> ModelQuantConfig:
    """
    Create a ModelQuantConfig with separate bit widths for first and last layers.
    
    This is a convenience function to easily configure different quantization
    bit widths for the first layer (typically higher precision for input features)
    and last layer (typically higher precision for classification logits).
    
    Args:
        default_weight_bits: Weight settings for middle layers. Can be:
            - Manual setting: integer/Tensor, or manual_weight_bits(...)
            - Auto setting: auto_weight_bits(...)
        default_activation_bits: Bit width for activations in middle layers
        first_layer_weight_bits: Weight settings for first layer (None = use default)
        first_layer_activation_bits: Bit width for first layer activations (None = use default)
        last_layer_weight_bits: Weight settings for last layer (None = use default)
        last_layer_activation_bits: Bit width for last layer activations (None = use default)
        bias_bits: Bit width for bias terms (typically high precision)
        affine_activations: Whether activations are affine (affects symmetry)
        per_channel_weights: Whether to use per-channel quantization for weights
        scale_approximation: Scale approximation method (NONE, POWER_OF_TWO, FIXED_POINT)
        fixed_point_bits: Number of fractional bits for fixed-point approximation
        fold_batch_norm: Whether to fold BN into conv during QAT
        auto_determine_weights: Legacy compatibility argument. Prefer
            default_weight_bits=auto_weight_bits(...).
        auto_determine_weights_min: Legacy compatibility argument. Prefer
            default_weight_bits=auto_weight_bits(...).
        auto_determine_weights_max: Legacy compatibility argument. Prefer
            default_weight_bits=auto_weight_bits(...).
        auto_determine_weights_learnable_codebook: Legacy compatibility argument.
            Prefer default_weight_bits=auto_weight_bits(..., learnable_codebook=True/False).
        auto_determine_weights_initializer: Legacy compatibility argument.
            Prefer default_weight_bits=auto_weight_bits(
                ..., initializer='gaussian_quantile'/'lloyd_max'
            ).
        auto_determine_weights_target_utilization: Legacy compatibility argument.
            Prefer default_weight_bits=auto_weight_bits(..., target_utilization=...).
        
    Returns:
        ModelQuantConfig with separate configurations for first, middle, and last layers
        
    Example:
        >>> # 8-bit for most layers, but 6-bit for first layer activations and 4-bit weights elsewhere
        >>> config = create_model_config_with_edge_layers(
        ...     default_weight_bits=4,
        ...     default_activation_bits=8,
        ...     first_layer_activation_bits=6,
        ...     last_layer_weight_bits=8,
        ... )
    """
    has_legacy_auto_args = any(
        value is not None
        for value in (auto_determine_weights, auto_determine_weights_min, auto_determine_weights_max)
    ) or (
        auto_determine_weights_learnable_codebook
        or auto_determine_weights_initializer != "gaussian_quantile"
        or auto_determine_weights_target_utilization is not None
    )
    if has_legacy_auto_args:
        if isinstance(default_weight_bits, (ManualWeightBits, AutoWeightBits)):
            raise ValueError(
                "Do not combine explicit default_weight_bits mode wrappers with legacy auto_determine_weights arguments."
            )
        if auto_determine_weights is None:
            raise ValueError("auto_determine_weights must be set when min/max bounds are provided.")
        default_weight_setting: int | Tensor | ManualWeightBits | AutoWeightBits = auto_weight_bits(
            auto_determine_weights,
            target_min=auto_determine_weights_min,
            target_max=auto_determine_weights_max,
            learnable_codebook=auto_determine_weights_learnable_codebook,
            initializer=auto_determine_weights_initializer,
            target_utilization=auto_determine_weights_target_utilization,
        )
    else:
        default_weight_setting = default_weight_bits

    # Create default config for middle layers
    default_config = mixed_precision_config(
        weight_bits=default_weight_setting,
        activation_bits=default_activation_bits,
        bias_bits=bias_bits,
        affine_activations=affine_activations,
        per_channel_weights=per_channel_weights,
        scale_approximation=scale_approximation,
        fixed_point_bits=fixed_point_bits,
    )
    
    # Create first layer config if any parameter is specified
    first_layer_config = None
    if first_layer_weight_bits is not None or first_layer_activation_bits is not None:
        first_weight_bits = (
            first_layer_weight_bits if first_layer_weight_bits is not None else default_weight_setting
        )
        first_layer_config = mixed_precision_config(
            weight_bits=first_weight_bits,
            activation_bits=first_layer_activation_bits if first_layer_activation_bits is not None else default_activation_bits,
            bias_bits=bias_bits,
            affine_activations=affine_activations,
            per_channel_weights=per_channel_weights,
            scale_approximation=scale_approximation,
            fixed_point_bits=fixed_point_bits,
        )
    
    # Create last layer config if any parameter is specified
    last_layer_config = None
    if last_layer_weight_bits is not None or last_layer_activation_bits is not None:
        last_weight_bits = (
            last_layer_weight_bits if last_layer_weight_bits is not None else default_weight_setting
        )
        last_layer_config = mixed_precision_config(
            weight_bits=last_weight_bits,
            activation_bits=last_layer_activation_bits if last_layer_activation_bits is not None else default_activation_bits,
            bias_bits=bias_bits,
            affine_activations=affine_activations,
            per_channel_weights=per_channel_weights,
            scale_approximation=scale_approximation,
            fixed_point_bits=fixed_point_bits,
        )
    
    return ModelQuantConfig(
        default_config=default_config,
        first_layer_config=first_layer_config,
        last_layer_config=last_layer_config,
        scale_approximation=scale_approximation,
        fixed_point_bits=fixed_point_bits,
        fold_batch_norm=fold_batch_norm,
    )
