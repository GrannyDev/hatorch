import pytest 
import torch 
from hatorch.quantizers import LsqWeights

def test_init_lsq_weights():
    LsqWeights(8)