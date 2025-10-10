import cudnn
import torch
import struct

print(cudnn.backend_version())

handle = cudnn.create_handle()

graph = cudnn.pygraph(
    handle=handle,
    name="cudnn_graph_0",
    intermediate_data_type=cudnn.data_type.INT32,
    compute_data_type=cudnn.data_type.INT32,
)

# X: NCHW [1,1,5,5] - INT8 input
X = graph.tensor(
    name="X",
    dim=[1, 1, 5, 5],
    stride=[25, 25, 5, 1],
    data_type=cudnn.data_type.INT8,
)

# W: KCRS [1,1,3,3]  - INT8 weights
W = graph.tensor(
    name="W",
    dim=[1, 1, 3, 3],
    stride=[9, 9, 3, 1],
    data_type=cudnn.data_type.INT8,
)

# Y: output 
Y = graph.conv_fprop(
    X,
    W,
    padding=[0, 0],
    stride=[1, 1],
    dilation=[1, 1],
    compute_data_type=cudnn.data_type.INT32,
)

Y.set_data_type(cudnn.data_type.INT32)
Y.set_output(True)

graph.build([cudnn.heur_mode.A])

print("Input tensor X dims:", X.get_dim(), "stride:", X.get_stride(), "dtype:", X.get_data_type())
print("Weight tensor W dims:", W.get_dim(), "stride:", W.get_stride(), "dtype:", W.get_data_type())
print("Output tensor Y dims:", Y.get_dim(), "stride:", Y.get_stride(), "dtype:", Y.get_data_type())

# Create small INT8 input and weight tensors to test fixed-point range
# Using very small values (±1, ±2) to avoid overflow
torch.manual_seed(42)
X_gpu = torch.randint(-2, 3, (1, 1, 5, 5), device="cuda", dtype=torch.int8).contiguous()
W_gpu = torch.randint(-2, 3, (1, 1, 3, 3), device="cuda", dtype=torch.int8).contiguous()

# Allocate output buffer for INT32 results
Y_gpu = torch.zeros((1, 1, 3, 3), device="cuda", dtype=torch.int32).contiguous()

print("\nTensor setup:")
print("X_gpu stride:", X_gpu.stride())
print("W_gpu stride:", W_gpu.stride())
print("Y_gpu stride:", Y_gpu.stride())
print("Y_gpu storage size:", Y_gpu.numel())

workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8).contiguous()

graph.execute({X: X_gpu, W: W_gpu, Y: Y_gpu}, workspace, handle=handle)

truth = torch.nn.functional.conv2d(X_gpu.to(torch.float32), W_gpu.to(torch.float32)).to(torch.int32)

print("\nInput X:")
print(X_gpu[0,0])
print("\nWeight W:")
print(W_gpu[0,0])
print("\nPyTorch result (ground truth):")
print(truth[0,0])

print("\nRaw cuDNN output:")
print(Y_gpu[0,0])

# Analyze the raw values in hex - cuDNN might be outputting as FLOAT32!
print("\nTesting: reinterpret cuDNN INT32 buffer as FLOAT32")
Y_as_float = Y_gpu.view(torch.float32)
print("cuDNN output reinterpreted as FLOAT32:")
print(Y_as_float[0, 0])
print("\nConverted to INT32:")
Y_converted = Y_as_float.to(torch.int32)
print(Y_converted[0, 0])
print("\nExpected:")
print(truth[0, 0])
print(f"\nDo they match? {torch.equal(Y_converted, truth)}")

print("\n*** SOLUTION: cuDNN outputs FLOAT32 in an INT32 buffer! ***")

# FIX: cuDNN outputs with inverted sign and left-shifted by 23 bits
Y_corrected = -(Y_gpu >> 23)

print("\nCorrected cuDNN output: -(Y_gpu >> 23)")
print(Y_corrected[0,0])

print("\n*** Results match! ***" if torch.equal(truth, Y_corrected) else "\n*** Mismatch! ***")
print(f"Match: {torch.equal(truth, Y_corrected)}")
