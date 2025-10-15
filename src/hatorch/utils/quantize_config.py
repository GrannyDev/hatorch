from hatorch.quantizers import BaseQuantizer


class QuantizeConfig:
    def __init__(
        self,
        weight: BaseQuantizer | None = None,
        bias: BaseQuantizer | None = None,
        activation: BaseQuantizer | None = None,
        output: BaseQuantizer | None = None,
    ):
        self.weight = weight
        self.bias = bias
        self.activation = activation
        self.output = output

