import pytest

from hatorch.transforms.config import (
    auto_weight_bits,
    create_model_config_with_edge_layers,
    manual_weight_bits,
)


def test_default_weight_bits_manual_mode_wrapper():
    config = create_model_config_with_edge_layers(
        default_weight_bits=manual_weight_bits(4),
        default_activation_bits=8,
    )

    weight_kwargs = config.default_config.weight_quantizer.kwargs
    assert weight_kwargs["bit_width"] == 4
    assert "auto_determine_weights" not in weight_kwargs


def test_default_weight_bits_auto_mode_wrapper():
    config = create_model_config_with_edge_layers(
        default_weight_bits=auto_weight_bits(4, target_min=-64, target_max=63),
        default_activation_bits=8,
    )

    weight_kwargs = config.default_config.weight_quantizer.kwargs
    assert weight_kwargs["bit_width"] == 4
    assert weight_kwargs["auto_determine_weights"] == 4
    assert weight_kwargs["auto_determine_weights_min"] == -64
    assert weight_kwargs["auto_determine_weights_max"] == 63


def test_default_weight_bits_auto_mode_wrapper_with_learnable_codebook():
    config = create_model_config_with_edge_layers(
        default_weight_bits=auto_weight_bits(
            4,
            target_min=-64,
            target_max=63,
            learnable_codebook=True,
        ),
        default_activation_bits=8,
    )

    weight_kwargs = config.default_config.weight_quantizer.kwargs
    assert weight_kwargs["auto_determine_weights"] == 4
    assert weight_kwargs["auto_determine_weights_learnable_codebook"] is True


def test_auto_default_with_manual_first_layer_override():
    config = create_model_config_with_edge_layers(
        default_weight_bits=auto_weight_bits(4, target_min=-64, target_max=63),
        default_activation_bits=8,
        first_layer_weight_bits=8,
    )

    default_weight_kwargs = config.default_config.weight_quantizer.kwargs
    first_weight_kwargs = config.first_layer_config.weight_quantizer.kwargs

    assert default_weight_kwargs["auto_determine_weights"] == 4
    assert first_weight_kwargs["bit_width"] == 8
    assert "auto_determine_weights" not in first_weight_kwargs


def test_legacy_auto_args_still_work():
    config = create_model_config_with_edge_layers(
        default_weight_bits=4,
        default_activation_bits=8,
        auto_determine_weights=4,
        auto_determine_weights_min=-64,
        auto_determine_weights_max=63,
    )

    weight_kwargs = config.default_config.weight_quantizer.kwargs
    assert weight_kwargs["bit_width"] == 4
    assert weight_kwargs["auto_determine_weights"] == 4
    assert weight_kwargs["auto_determine_weights_min"] == -64
    assert weight_kwargs["auto_determine_weights_max"] == 63


def test_legacy_auto_args_with_learnable_codebook_still_work():
    config = create_model_config_with_edge_layers(
        default_weight_bits=4,
        default_activation_bits=8,
        auto_determine_weights=4,
        auto_determine_weights_min=-64,
        auto_determine_weights_max=63,
        auto_determine_weights_learnable_codebook=True,
    )

    weight_kwargs = config.default_config.weight_quantizer.kwargs
    assert weight_kwargs["auto_determine_weights"] == 4
    assert weight_kwargs["auto_determine_weights_learnable_codebook"] is True


def test_mixing_wrappers_and_legacy_auto_args_fails():
    with pytest.raises(ValueError, match="legacy auto_determine_weights"):
        create_model_config_with_edge_layers(
            default_weight_bits=auto_weight_bits(4, target_min=-64, target_max=63),
            default_activation_bits=8,
            auto_determine_weights=4,
        )
