import torch
import torch.nn as nn

from hatorch.layers.lns_neuron.lns_linear import LNSNeuronLinear
from hatorch.transforms.config import LayerQuantConfig, ModelQuantConfig
from hatorch.transforms.utils import quantize_model


def test_default_replacements_use_int_layers() -> None:
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU())
    config = ModelQuantConfig(default_config=LayerQuantConfig())

    quantized = quantize_model(model, config, inplace=False)

    assert isinstance(quantized[0], nn.Module)
    assert quantized[0].__class__.__name__ == "IntLinear"
    assert torch.allclose(quantized[0].weight, model[0].weight)
    assert torch.allclose(quantized[0].bias, model[0].bias)


def test_custom_replacement_can_use_lns_linear() -> None:
    model = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
    config = ModelQuantConfig(default_config=LayerQuantConfig())

    def linear_to_lns(
        module: nn.Module, layer_cfg: LayerQuantConfig, name: str, is_first: bool
    ) -> nn.Module:
        assert isinstance(module, nn.Linear)
        return LNSNeuronLinear.from_linear(
            module,
            weight_quantizer=None,
            activation_quantizer=None,
            accumulator_quantizer=None,
            return_quant_tensor=False,
        )

    quantized = quantize_model(
        model,
        config,
        inplace=False,
        replacements={nn.Linear: linear_to_lns},
    )

    assert isinstance(quantized[0], LNSNeuronLinear)
    assert torch.allclose(quantized[0].weight, model[0].weight)
    assert torch.allclose(quantized[0].bias, model[0].bias)

    x = torch.randn(3, 2)
    y_orig = model[0](x)
    y_quant = quantized[0](x)
    assert torch.allclose(y_quant, y_orig)
