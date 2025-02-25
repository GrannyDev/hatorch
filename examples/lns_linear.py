import torch
import torchvision
import torchvision.transforms as transforms
from torch import Tensor

import torch.nn as nn
import torch.nn.functional as F

from HATorch.quantizer import LNS, SFix
import HATorch.quantizer as quant


# TODO: Refactor
def lns_matmul(
    input: Tensor, mat2: Tensor, mul_format: LNS, linear_format: SFix, sum_format: SFix
) -> Tensor:
    if input.dim() == 1 and mat2.dim() == 1:
        mul = input * mat2
        mul_lns = quant.LNSQuantizer.apply(
            mul, mul_format.base, mul_format.msb + 1, mul_format.lsb
        )
        linear_pow = quant.SFixQuantizer.apply(mul_lns, *linear_format.parameters())
        s = torch.sum(linear_pow)
        s_sfix = quant.SFixQuantizer.apply(s, *sum_format.parameters())
        return quant.LNSQuantizer.apply(s_sfix, *mul_format.parameters())
    elif input.dim() == 2 and mat2.dim() == 2:
        input = torch.unsqueeze(input, -1)
        mat2 = torch.unsqueeze(mat2, 0)
        mul = input * mat2
        mul_lns = quant.LNSQuantizer.apply(
            mul, mul_format.base, mul_format.msb + 1, mul_format.lsb
        )
        linear_pow = quant.SFixQuantizer.apply(mul_lns, *linear_format.parameters())
        s = torch.sum(linear_pow, axis=1)
        s_sfix = quant.SFixQuantizer.apply(s, *sum_format.parameters())
        return quant.LNSQuantizer.apply(s_sfix, *mul_format.parameters())
    elif input.dim() == 1 and mat2.dim() == 2:
        input = torch.unsqueeze(input, 0)
        out = lns_matmul(input, mat2, mul_format, linear_format, sum_format)
        return torch.squeeze(out)
    elif input.dim() == 2 and mat2.dim() == 1:
        mat2 = torch.unsqueeze(mat2, -1)
        out = lns_matmul(input, mat2, mul_format, linear_format, sum_format)
        return torch.squeeze(out)
    elif input.dim() >= 1 and mat2.dim() >= 1 and (input.dim() > 2 or mat2.dim() > 2):
        raise NotImplementedError
    else:
        raise ValueError


mul_format = LNS(2.0, 2, -2)
lin_format = SFix(1, -3)
sum_format = SFix(2, -3)

A = torch.randn((2, 4))
B = torch.randn((4, 3))
