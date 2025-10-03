# cudnn_frontend_int8_conv_adaptive.py
import torch
from typing import Tuple, Dict
import cudnn
from torch import Tensor


class CudnnFP32Conv:
    def __init__(self, activation_shape: Tuple[int], weights_shape: Tuple[int], stride: Tuple[int, ...]=(1, 1), padding: Tuple[int, ...]=(0, 0), dilation: Tuple[int, ...]=(1, 1), groups: int=1):
        self.handle = cudnn.create_handle() # kind of context, needs to be destroyed at the end

        # figure out the dimensions
        N, C, H, W = activation_shape # batch N, channels C, height H, width W
        K, C_per_group, R, S = weights_shape # out channels K, in channels per group C_per_group, kernel height R, kernel width S

        if C != C_per_group * groups:
            raise ValueError(f"Input channels {C} do not match C_per_group * groups {C_per_group * groups}")

        # Store parameters for forward pass
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        self.graph, self.activations_tensor, self.weights_tensor, self.output_tensor = self._build_graph(activation_shape, weights_shape, stride, padding, dilation, groups)

        # Build and validate the graph before getting workspace size
        self.graph.build([cudnn.heur_mode.A])

    def __del__(self):
        try:
            if hasattr(self, 'handle') and self.handle is not None and cudnn is not None:
                cudnn.destroy_handle(self.handle)
        except:
            pass

    def _build_graph(self, activation_shape, weights_shape, stride, padding, dilation, groups):
        # Extract dimensions from shape tuples
        N, C, H, W = activation_shape
        K, C_per_group, R, S = weights_shape
        graph = cudnn.pygraph(
            handle=self.handle,
            name="int8_conv2d_graph",
            io_data_type=cudnn.data_type.FLOAT,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
        )

        activations = graph.tensor(
            name="activations",
            dim=[N, C, H, W],
            stride=[C * H * W, 1, C * W, C],
            data_type=cudnn.data_type.FLOAT,
        )

        weights = graph.tensor(
            name="weights",
            dim=[K, C_per_group, R, S],
            stride=[C_per_group * R * S, 1, C_per_group * S, C_per_group],
            data_type=cudnn.data_type.FLOAT,
        )

        y_output = graph.conv_fprop(
            activations,
            weights,
            padding=padding,
            stride=stride,
            dilation=dilation,
            compute_data_type=cudnn.data_type.FLOAT,
        )

        y_output.set_output(True)

        return graph, activations, weights, y_output

    def forward(self, activations: Tensor, weights: Tensor) -> Tensor:
        # Calculate output shape
        N, C, H, W = activations.shape
        K, _, R, S = weights.shape

        # Create output tensor with proper shape and data type
        output_tensor = torch.zeros(
            N, K, R, S,
            device=activations.device,
            dtype=torch.float32
        ).to(memory_format=torch.channels_last)

        variant_pack = {
            self.activations_tensor.get_uid(): activations,
            self.weights_tensor.get_uid(): weights,
            self.output_tensor.get_uid(): output_tensor,
        }

        workspace = torch.empty(self.graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
        self.graph.execute(variant_pack, workspace, handle=self.handle)

        return variant_pack[self.output_tensor.get_uid()]
