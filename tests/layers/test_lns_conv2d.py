import torch
import torch.nn as nn

from hatorch.layers.lns_neuron.lns_conv2d import LNSNeuronConv2d
from hatorch.layers.lns.lns_conv2d import LNSConv2d
from hatorch.quantizers.int import IntStepQuantizer
from hatorch.quantizers.lns import LNSStepQuantizer
from hatorch.tensors import LNSTensor, QuantizedTensor


def test_identity_quantizers_match_conv2d() -> None:
    layer = LNSNeuronConv2d(
        in_channels=1, out_channels=1, kernel_size=2, stride=1, padding=0, bias=True
    )
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[[[0.5, -0.25], [0.75, 0.0]]]]))
        layer.bias.copy_(torch.tensor([0.1]))

    x = torch.tensor([[[[1.0, 0.5, -0.5], [0.25, -0.75, 0.0], [0.5, 0.5, -0.25]]]])

    output = layer(x)

    expected = torch.nn.functional.conv2d(x, layer.weight, layer.bias)
    assert isinstance(output, QuantizedTensor)
    assert torch.allclose(output.value, expected)
    assert torch.allclose(output.scale, torch.tensor(1.0))
    assert torch.allclose(output.zero_point, torch.tensor(0.0))


def test_quantized_chain_matches_manual_products_sum() -> None:
    activation_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    weight_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    accumulator_q = IntStepQuantizer(
        bit_width=3, signed=True, step_size=0.5, zero_point=0.0
    )

    layer = LNSNeuronConv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=2,
        stride=1,
        padding=0,
        bias=False,
        weight_quantizer=weight_q,
        activation_quantizer=activation_q,
        accumulator_quantizer=accumulator_q,
    )
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[[[0.9, -0.6], [0.3, 0.45]]]]))

    x = torch.tensor([[[[0.6, -0.4], [0.2, 0.7]]]])

    output = layer(x)

    expected_activation = activation_q(x)
    assert torch.allclose(
        expected_activation.value,
        torch.tensor([[[[0.5, -0.5], [0.25, 0.5]]]]),
    )
    expected_weight = weight_q(layer.weight)
    assert torch.allclose(
        expected_weight.value,
        torch.tensor([[[[1.0, -0.5], [0.25, 0.5]]]]),
    )
    # products: broadcasted elementwise multiplication over batch x out_channels x (C*kH*kW) x L
    unfolded = torch.nn.functional.unfold(
        x, kernel_size=2, dilation=1, padding=0, stride=1
    )
    weight_flat = expected_weight.value.view(1, -1)
    products = unfolded.unsqueeze(1) * weight_flat.unsqueeze(0).unsqueeze(-1)
    quantized_products = accumulator_q(products)
    assert torch.allclose(
        quantized_products.value,
        torch.tensor([[[[0.5], [0.0], [0.0], [0.5]]]]),
    )
    summed = quantized_products.value.sum(dim=2)
    summed = summed.view(x.shape[0], layer.out_channels, 1, 1)
    expected_output = activation_q(summed)

    assert isinstance(output, LNSTensor)
    assert torch.allclose(output.value, expected_output.value)
    assert output.log_base == activation_q.log_base
    assert output.exponent_msb == activation_q.exponent_msb
    assert output.exponent_lsb == activation_q.exponent_lsb
    assert output.signed_exponent is activation_q.signed_exponent


def test_from_conv2d_copies_parameters() -> None:
    conv = nn.Conv2d(1, 1, kernel_size=2, bias=True)
    with torch.no_grad():
        conv.weight.copy_(torch.tensor([[[[0.5, -0.5], [0.25, 0.75]]]]))
        conv.bias.copy_(torch.tensor([0.2]))

    activation_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    weight_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    accumulator_q = IntStepQuantizer(
        bit_width=3, signed=True, step_size=0.5, zero_point=0.0
    )

    quant_conv = LNSNeuronConv2d.from_conv2d(
        conv,
        weight_quantizer=weight_q,
        activation_quantizer=activation_q,
        accumulator_quantizer=accumulator_q,
    )

    assert torch.allclose(quant_conv.weight, conv.weight)
    assert torch.allclose(quant_conv.bias, conv.bias)
    assert quant_conv.weight_quantizer_fallback is weight_q
    assert quant_conv.activation_quantizer_fallback is activation_q
    assert quant_conv.accumulator_quantizer is accumulator_q

    x = torch.tensor([[[[1.0, -0.5], [0.0, 0.25]]]])
    output = quant_conv(x)

    expected_activation = activation_q(x)
    assert torch.allclose(
        expected_activation.value,
        torch.tensor([[[[1.0, -0.5], [0.125, 0.25]]]]),
    )
    expected_weight = weight_q(quant_conv.weight)
    assert torch.allclose(
        expected_weight.value,
        torch.tensor([[[[0.5, -0.5], [0.25, 1.0]]]]),
    )
    unfolded = torch.nn.functional.unfold(
        x, kernel_size=2, dilation=1, padding=0, stride=1
    )
    unfolded_act = torch.nn.functional.unfold(
        expected_activation.value, kernel_size=2, dilation=1, padding=0, stride=1
    )
    products = unfolded_act.unsqueeze(1) * expected_weight.value.view(1, -1).unsqueeze(
        -1
    )
    quantized_products = accumulator_q(products)
    assert torch.allclose(
        quantized_products.value,
        torch.tensor([[[[0.5], [0.5], [0.0], [0.5]]]]),
    )
    summed = quantized_products.value.sum(dim=2)
    summed = summed + accumulator_q(quant_conv.bias).value.view(1, -1, 1)
    summed = summed.view(x.shape[0], quant_conv.out_channels, 1, 1)
    expected_output = activation_q(summed)

    assert isinstance(output, LNSTensor)
    assert torch.allclose(output.value, expected_output.value)
    assert output.log_base == activation_q.log_base
    assert output.exponent_msb == activation_q.exponent_msb
    assert output.exponent_lsb == activation_q.exponent_lsb
    assert output.signed_exponent is activation_q.signed_exponent


def test_lns_conv2d_pure_lns_forward() -> None:
    activation_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    weight_q = LNSStepQuantizer(
        log_base=2.0, exponent_msb=1, exponent_lsb=0, signed_exponent=False
    )
    layer = LNSConv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=2,
        stride=1,
        padding=0,
        bias=True,
        weight_quantizer=weight_q,
        activation_quantizer=activation_q,
        bias_quantizer=activation_q,
        return_quant_tensor=True,
    )
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[[[0.9, -0.6], [0.3, 0.45]]]]))
        layer.bias.copy_(torch.tensor([0.25]))

    x = torch.tensor([[[[0.6, -0.4], [0.2, 0.7]]]])

    output = layer(x)

    qx = activation_q(x)
    qw = weight_q(layer.weight)
    qb = activation_q(layer.bias)
    expected = torch.nn.functional.conv2d(
        qx.value, qw.value, qb.value, stride=1, padding=0
    )

    assert isinstance(output, LNSTensor)
    assert torch.allclose(output.value, expected)
    assert output.log_base == activation_q.log_base
    assert output.exponent_msb == activation_q.exponent_msb
    assert output.exponent_lsb == activation_q.exponent_lsb
    assert output.signed_exponent is activation_q.signed_exponent
