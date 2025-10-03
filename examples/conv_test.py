import torch
from torch.nn import functional as F
import sys
import os

from cudnn_int8_conv2d import CudnnInt8Conv
from cudnn_fp32_conv2d import CudnnFP32Conv

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))


a = torch.randint(-128, 127, (1,1,5,5), device="cuda", dtype=torch.int8)
w = torch.randint(-128, 127, (1,1,3,3), device="cuda", dtype=torch.int8)

conv_ref = F.conv2d(a.to(torch.float32), w.to(torch.float32), bias=None, stride=1, padding=0)

runner_int = CudnnInt8Conv(a.shape, w.shape)
conv_int32 = runner_int.forward(a, w)

runner_fp32 = CudnnFP32Conv(a.shape, w.shape)
conv_fp32 = runner_fp32.forward(a.to(torch.float32), w.to(torch.float32))

print("float conv (reference):", conv_ref)
print("int8 conv (int32 outputs):", conv_int32)
print("float conv (fp32 outputs):", conv_fp32)

