from typing import TypeAlias

from .base import BaseQuantizer
from .identity import IdentityQuantizer
from .lns.exact import LNSQuantizer
from .lsq import IntLsqQuantizer
from hatorch.tensors import IntTensor

IntQuantizer: TypeAlias = BaseQuantizer[IntTensor]

__all__ = [
    "BaseQuantizer",
    "IdentityQuantizer",
    "LNSQuantizer",
    "IntLsqQuantizer",
    "IntQuantizer",
]
