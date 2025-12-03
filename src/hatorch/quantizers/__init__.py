from typing import TypeAlias

from .base import BaseQuantizer
from .identity import IdentityQuantizer
from .int import IntLsqQuantizer, IntStepQuantizer
from .lns import LNSStepQuantizer
from hatorch.tensors import IntTensor

IntQuantizer: TypeAlias = BaseQuantizer[IntTensor]

__all__ = [
    "BaseQuantizer",
    "IdentityQuantizer",
    "IntLsqQuantizer",
    "IntStepQuantizer",
    "LNSStepQuantizer",
    "IntQuantizer",
]
