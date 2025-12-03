import torch
import torch.nn.functional as F
import torch.nn as nn

from hatorch.layers.lns_neuron.lns_linear import LNSNeuronLinear
from hatorch.layers.lns.lns_linear import LNSLinear
from hatorch.quantizers.int import IntStepQuantizer
from hatorch.quantizers.lns import LNSStepQuantizer
from hatorch.tensors import LNSTensor, QuantizedTensor


def test_forward_identity_matches_linear() -> None:
    layer = LNSNeuronLinear(in_features=3, out_features=2, bias=True)
    with torch.no_grad():
        layer.weight.copy_(
            torch.tensor([[0.5, -1.0, 0.25], [1.5, -0.5, 0.75]], dtype=torch.float32)
        )
        layer.bias.copy_(torch.tensor([0.1, -0.2], dtype=torch.float32))

    x = torch.tensor([[1.0, -0.5, 0.2], [-0.3, 0.7, 0.5]], dtype=torch.float32)

    output = layer(x)

    expected = F.linear(x, layer.weight, layer.bias)
    assert isinstance(output, QuantizedTensor)
    assert torch.allclose(output.value, expected)
    assert torch.allclose(output.scale, torch.tensor(1.0))
    assert torch.allclose(output.zero_point, torch.tensor(0.0))


def test_forward_without_quant_tensor_returns_tensor() -> None:
    layer = LNSNeuronLinear(
        in_features=2, out_features=1, bias=True, return_quant_tensor=False
    )
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5, 1.0]], dtype=torch.float32))
        layer.bias.copy_(torch.tensor([0.25], dtype=torch.float32))

    x = torch.tensor([[2.0, -1.0], [-0.5, 0.5]], dtype=torch.float32)

    output = layer(x)

    expected = F.linear(x, layer.weight, layer.bias)
    assert isinstance(output, torch.Tensor)
    assert torch.allclose(output, expected)


def test_forward_applies_quantizers_chain() -> None:
    activation_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    weight_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    accumulator_q = IntStepQuantizer(
        bit_width=3, signed=True, step_size=0.5, zero_point=0.0
    )

    layer = LNSNeuronLinear(
        in_features=2,
        out_features=1,
        bias=False,
        weight_quantizer=weight_q,
        activation_quantizer=activation_q,
        accumulator_quantizer=accumulator_q,
    )
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.9, -0.6]], dtype=torch.float32))

    x = torch.tensor([[0.6, -0.4]], dtype=torch.float32)

    output = layer(x)

    expected_activation = activation_q(x)
    assert torch.allclose(expected_activation.value, torch.tensor([[0.5, -0.5]]))
    expected_weight = weight_q(layer.weight)
    assert torch.allclose(expected_weight.value, torch.tensor([[1.0, -0.5]]))
    # products: broadcasted elementwise multiplication over batch x out_features x in_features
    products = expected_activation.value.unsqueeze(1) * expected_weight.value.unsqueeze(
        0
    )
    quantized_products = accumulator_q(products)
    assert torch.allclose(quantized_products.value, torch.tensor([[[0.5, 0.5]]]))
    summed = quantized_products.value.sum(dim=-1)
    expected_output = activation_q(summed)

    assert isinstance(output, LNSTensor)
    assert torch.allclose(output.value, expected_output.value)
    assert output.log_base == activation_q.log_base
    assert output.exponent_msb == activation_q.exponent_msb
    assert output.exponent_lsb == activation_q.exponent_lsb
    assert output.signed_exponent is activation_q.signed_exponent


def test_lns_linear_pure_lns_forward() -> None:
    activation_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    weight_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    layer = LNSLinear(
        in_features=2,
        out_features=1,
        bias=True,
        weight_quantizer=weight_q,
        activation_quantizer=activation_q,
        bias_quantizer=activation_q,
        return_quant_tensor=True,
    )
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.9, -0.6]], dtype=torch.float32))
        layer.bias.copy_(torch.tensor([0.25], dtype=torch.float32))

    x = torch.tensor([[0.6, -0.4]], dtype=torch.float32)

    output = layer(x)

    qx = activation_q(x)
    qw = weight_q(layer.weight)
    qb = activation_q(layer.bias)
    expected = torch.nn.functional.linear(qx.value, qw.value, qb.value)

    assert isinstance(output, LNSTensor)
    assert torch.allclose(output.value, expected)
    assert output.log_base == activation_q.log_base
    assert output.exponent_msb == activation_q.exponent_msb
    assert output.exponent_lsb == activation_q.exponent_lsb
    assert output.signed_exponent is activation_q.signed_exponent


def test_lns_neuron_linear_two_outputs_quantized_chain() -> None:
    activation_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    weight_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    accumulator_q = IntStepQuantizer(
        bit_width=3, signed=True, step_size=0.5, zero_point=0.0
    )

    layer = LNSNeuronLinear(
        in_features=2,
        out_features=2,
        bias=False,
        weight_quantizer=weight_q,
        activation_quantizer=activation_q,
        accumulator_quantizer=accumulator_q,
    )
    with torch.no_grad():
        layer.weight.copy_(
            torch.tensor([[0.9, -0.6], [0.3, 0.45]], dtype=torch.float32)
        )

    x = torch.tensor([[0.6, -0.4], [0.2, 0.7]], dtype=torch.float32)

    output = layer(x)

    expected_activation = activation_q(x)
    assert torch.allclose(
        expected_activation.value,
        torch.tensor([[0.5, -0.5], [0.25, 0.5]], dtype=torch.float32),
    )
    expected_weight = weight_q(layer.weight)
    assert torch.allclose(
        expected_weight.value,
        torch.tensor([[1.0, -0.5], [0.25, 0.5]], dtype=torch.float32),
    )
    # products: broadcasted elementwise multiplication over batch x out_features x in_features
    products = expected_activation.value.unsqueeze(1) * expected_weight.value.unsqueeze(
        0
    )
    quantized_products = accumulator_q(products)
    assert torch.allclose(
        quantized_products.value,
        torch.tensor(
            [
                [[0.5, 0.5], [0.0, 0.0]],
                [[0.5, 0.0], [0.0, 0.5]],
            ],
            dtype=torch.float32,
        ),
    )
    summed = quantized_products.value.sum(dim=-1)
    expected_output = activation_q(summed)

    assert isinstance(output, LNSTensor)
    assert output.value.shape == (2, 2)
    assert torch.allclose(output.value, expected_output.value)
    assert output.log_base == activation_q.log_base
    assert output.exponent_msb == activation_q.exponent_msb
    assert output.exponent_lsb == activation_q.exponent_lsb
    assert output.signed_exponent is activation_q.signed_exponent


def test_from_linear_copies_params_and_quantizers() -> None:
    linear = nn.Linear(2, 2, bias=True)
    with torch.no_grad():
        linear.weight.copy_(
            torch.tensor([[0.5, -0.25], [0.1, 0.3]], dtype=torch.float32)
        )
        linear.bias.copy_(torch.tensor([0.05, -0.1], dtype=torch.float32))

    activation_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    weight_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    accumulator_q = IntStepQuantizer(
        bit_width=3, signed=True, step_size=0.5, zero_point=0.0
    )

    quant_layer = LNSNeuronLinear.from_linear(
        linear,
        weight_quantizer=weight_q,
        activation_quantizer=activation_q,
        accumulator_quantizer=accumulator_q,
        return_quant_tensor=True,
    )

    assert torch.allclose(quant_layer.weight, linear.weight)
    assert torch.allclose(quant_layer.bias, linear.bias)
    assert quant_layer.weight_quantizer_fallback is weight_q
    assert quant_layer.activation_quantizer_fallback is activation_q
    assert quant_layer.accumulator_quantizer is accumulator_q

    x = torch.tensor([[0.6, -0.4]], dtype=torch.float32)
    output = quant_layer(x)

    expected_activation = activation_q(x)
    expected_weight = weight_q(quant_layer.weight)
    products = expected_activation.value.unsqueeze(1) * expected_weight.value.unsqueeze(
        0
    )
    quantized_products = accumulator_q(products)
    summed = quantized_products.value.sum(dim=-1)
    expected_output = activation_q(summed + accumulator_q(quant_layer.bias).value)

    assert isinstance(output, LNSTensor)
    assert torch.allclose(output.value, expected_output.value)
    assert output.log_base == activation_q.log_base
    assert output.exponent_msb == activation_q.exponent_msb
    assert output.exponent_lsb == activation_q.exponent_lsb
    assert output.signed_exponent is activation_q.signed_exponent
