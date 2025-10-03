import cudnn
import torch

print(cudnn.backend_version())

handle = cudnn.create_handle()

graph = cudnn.pygraph(
    handle=handle,
    name="cudnn_graph_0",
    io_data_type=cudnn.data_type.INT8,
    intermediate_data_type=cudnn.data_type.INT32,
    compute_data_type=cudnn.data_type.INT32,
)

X = graph.tensor(
    name="X",
    dim=[1, 1, 5, 5],
    stride=[5 * 5 * 1, 1, 5 * 1, 1],
    data_type=cudnn.data_type.INT8,
)

W = graph.tensor(name="W", dim=[1, 1, 3, 3], stride=[3 * 3 * 1, 1, 3 * 1, 1])

Y = graph.conv_fprop(
    X,
    W,
    padding=[0, 0],
    stride=[1, 1],
    dilation=[1, 1],
    compute_data_type=cudnn.data_type.INT32,
)

Y.set_output(True)

graph.build([cudnn.heur_mode.A])

X_gpu = torch.randint(1, 2, (
    1, 1, 5, 5), requires_grad=False, device="cuda", dtype=torch.int8
).to(memory_format=torch.channels_last)
W_gpu = torch.randint(1, 2, (
    1, 1, 3, 3), requires_grad=False, device="cuda", dtype=torch.int8
).to(memory_format=torch.channels_last)
Y_gpu = torch.zeros(
    1, 1, 3, 3, requires_grad=False, device="cuda", dtype=torch.int32
).to(memory_format=torch.channels_last)
workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.int32)

graph.execute({X: X_gpu, W: W_gpu, Y: Y_gpu}, workspace, handle=handle)
truth = torch.nn.functional.conv2d(X_gpu.to(torch.float32), W_gpu.to(torch.float32)).to(torch.int32)

print("X_gpu:", X_gpu)
print("W_gpu:", W_gpu)
print("pytorch:", truth)
print("cudnn:", Y_gpu)
