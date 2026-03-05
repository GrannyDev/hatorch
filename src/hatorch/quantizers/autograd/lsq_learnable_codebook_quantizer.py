from typing import Any

import torch
from torch import Tensor


class LsqLearnableCodebookQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        scale: Tensor,
        zp: Tensor,
        targets: Tensor,
        qn: int,
        qp: int,
        fused_scales: bool = False,
        approx_bits: int | None = None,
    ) -> Tensor:
        r"""
        The formula used is:

            q(x) = argmin_{c_k in targets} |(x+b)/s - c_k|

        """
        orig_scale = scale
        orig_zp = zp

        # compute scaled representation
        channel_dim = 0  # assume channel first
        if scale.numel() > 1:
            if scale.numel() != zp.numel():
                # we have a fused scale case, zp stays scalar
                new_shape = [1] + [scale.numel()] + [1] * (x.ndim - 2)
                channel_dim = 1
            else:
                # for broadcasting, assume channel first
                new_shape = [scale.numel()] + [1] * (x.ndim - 1)
                zp = zp.view(new_shape)
            scale = scale.view(new_shape)
        scaled = (x - zp) / scale

        # Find the nearest target constant for each element.
        # targets:
        # - 1D: shared targets for all channels
        # - 2D: per-channel targets [channels, num_levels]
        scaled_c_first = torch.movedim(scaled, channel_dim, 0)
        channels = scaled_c_first.shape[0]

        if targets.ndim == 1:
            targets_per_channel = targets.unsqueeze(0).expand(channels, -1)
        else:
            targets_per_channel = targets

        num_levels = targets_per_channel.shape[1]
        target_shape = [channels] + [1] * (scaled_c_first.ndim - 1) + [num_levels]
        targets_expanded = targets_per_channel.view(*target_shape)
        differences = torch.abs(scaled_c_first.unsqueeze(-1) - targets_expanded)
        indices = torch.argmin(differences, dim=-1, keepdim=True)
        rounded_c_first = torch.gather(
            targets_expanded.expand(*scaled_c_first.shape, num_levels),
            dim=-1,
            index=indices,
        ).squeeze(-1)
        rounded = torch.movedim(rounded_c_first, 0, channel_dim)

        # save what backward needs
        ctx.save_for_backward(scaled, scale, indices, targets_per_channel, orig_scale, orig_zp)
        ctx.other = (qn, qp, channel_dim, targets.ndim, num_levels)
        return rounded

    # Quantizer outputs only a single tensor, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        r"""Define the formula for differentiating the `ScaledSFixQuantizer` with backward mode automatic differentiation.

        The computed gradients are:
        - (partial Q(x,scale,bits))/(partial x) = 1
        - (partial Q(x,scale,bits))/(partial scale) = LSQ
        - (partial Q(x,scale,bits))/(partial bits) = None
        """
        scaled, scale, indices, targets_per_channel, orig_scale, orig_zp = ctx.saved_tensors
        qn, qp, channel_dim, targets_ndim, num_levels = ctx.other

        grad_x = grad_scale = grad_zp = grad_targets = None

        # Determine which dimensions to sum over for scale/zp gradients
        # If scale is per-channel and input is multi-dimensional, sum over all dims except channel dim (0)
        # If input is 1D (like bias), keep the gradient 1D by summing nothing or using keepdim
        sum_dims = list(range(grad_output.ndim))
        if scale.numel() > 1:
            # Per-channel quantization: sum over all dimensions except channel dimension
            sum_dims.remove(channel_dim)
        reduce_dims = tuple(sum_dims)

        indices_flat = indices.squeeze(-1).reshape(indices.shape[0], -1).long()
        targets_prev = torch.gather(
            targets_per_channel,
            1,
            torch.clamp(indices_flat - 1, min=0),
        )
        targets_curr = torch.gather(targets_per_channel, 1, indices_flat)
        targets_next = torch.gather(
            targets_per_channel,
            1,
            torch.clamp(indices_flat + 1, max=num_levels - 1),
        )

        delta_left = targets_curr - targets_prev
        delta_right = targets_next - targets_curr
        is_first = indices_flat == 0
        is_last = indices_flat == (num_levels - 1)
        deltak_flat = torch.where(
            is_first,
            delta_right,
            torch.where(is_last, delta_left, torch.minimum(delta_left, delta_right)),
        )

        eps = torch.finfo(deltak_flat.dtype).eps
        inv_deltak_flat = 1.0 / deltak_flat.abs().clamp_min(eps)
        inv_deltak = inv_deltak_flat.reshape(indices.shape[:-1])
        inv_deltak = torch.movedim(inv_deltak, 0, channel_dim)

        if ctx.needs_input_grad[0]:
            mask_x = (scaled > qn) & (scaled < qp)  # strict as original
            grad_x = grad_output * mask_x / scale
        if ctx.needs_input_grad[1]:
            delta = -scaled / scale
            contrib = delta.clone()
            mask_saturated = (scaled < qn) | (scaled > qp)
            if mask_saturated.any():
                contrib[mask_saturated] = 0
            contrib = contrib * inv_deltak
            grad_scale = (grad_output * contrib).sum(dim=reduce_dims).reshape_as(orig_scale)
        if ctx.needs_input_grad[2]:
            grad_zp_contrib = -1.0 / scale
            # Zero out gradients if saturated (zp shouldn't move if we are clamped)
            mask_active = (scaled > qn) & (scaled < qp)
            grad_zp_contrib = grad_zp_contrib * mask_active.float()
            grad_zp_contrib = grad_zp_contrib
            grad_zp = (grad_output * grad_zp_contrib).sum(dim=reduce_dims).reshape_as(orig_zp)

        # Gradients for learnable codebook values.
        # Each selected code receives grad_output; non-selected codes receive 0.
        if ctx.needs_input_grad[3]:
            grad_output_c_first = torch.movedim(grad_output, channel_dim, 0).reshape(indices.shape[0], -1)
            selected_idx = indices.squeeze(-1).reshape(indices.shape[0], -1).long()
            grad_targets_per_channel = torch.zeros(
                (indices.shape[0], num_levels),
                device=grad_output.device,
                dtype=grad_output.dtype,
            )
            grad_targets_per_channel.scatter_add_(1, selected_idx, grad_output_c_first)

            # Keep one code anchored at zero: mask its gradient.
            zero_idx = torch.argmin(targets_per_channel.abs(), dim=1, keepdim=True)
            grad_targets_per_channel.scatter_(
                1,
                zero_idx,
                torch.zeros(
                    (indices.shape[0], 1),
                    device=grad_targets_per_channel.device,
                    dtype=grad_targets_per_channel.dtype,
                ),
            )

            if targets_ndim == 1:
                grad_targets = grad_targets_per_channel.sum(dim=0)
            else:
                grad_targets = grad_targets_per_channel

        # other grads (qn, qp) are None (not learned)
        return grad_x, grad_scale, grad_zp, grad_targets, None, None, None, None
