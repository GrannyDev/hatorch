from typing import Any

import torch
from torch import Tensor


class LsqStepDrivenQuantizer(torch.autograd.Function):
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

            q(x) = scale * round(clip((x+b)/s, min, max))

        """
        # compute scaled representation, clamp & round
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
        scaled = (x - zp) / scale  # scale

        # Find the nearest target constant for each element.
        # targets:
        # - 1D: shared targets for all channels
        # - 2D: per-channel targets [channels, num_levels]
        clamped_c_first = torch.movedim(torch.clamp(scaled, qn, qp), channel_dim, 0)
        channels = clamped_c_first.shape[0]

        if targets.ndim == 1:
            targets_per_channel = targets.unsqueeze(0).expand(channels, -1)
        elif targets.ndim == 2:
            if channels != targets.shape[0]:
                raise ValueError(
                    "Per-channel targets first dimension must match channel count "
                    f"(got targets={targets.shape}, channel_dim={channel_dim}, x={scaled.shape})."
                )
            targets_per_channel = targets
        else:
            raise ValueError("targets must be 1D or 2D")

        num_levels = targets_per_channel.shape[1]
        target_shape = [channels] + [1] * (clamped_c_first.ndim - 1) + [num_levels]
        targets_expanded = targets_per_channel.view(*target_shape)
        differences = torch.abs(clamped_c_first.unsqueeze(-1) - targets_expanded)
        indices = torch.argmin(differences, dim=-1, keepdim=True)
        rounded_c_first = torch.gather(
            targets_expanded.expand(*clamped_c_first.shape, num_levels),
            dim=-1,
            index=indices,
        ).squeeze(-1)
        rounded = torch.movedim(rounded_c_first, 0, channel_dim)
        # save what backward needs
        ctx.save_for_backward(scaled, scale)
        ctx.other = (qn, qp, channel_dim)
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
        scaled, scale = ctx.saved_tensors
        qn, qp, channel_dim = ctx.other

        grad_x = grad_scale = grad_zp = None
        
        # Determine which dimensions to sum over for scale/zp gradients
        # If scale is per-channel and input is multi-dimensional, sum over all dims except channel dim (0)
        # If input is 1D (like bias), keep the gradient 1D by summing nothing or using keepdim
        if scale.numel() > 1:
            # Per-channel quantization: sum over all dimensions except channel dimension
            sum_dims = list(range(grad_output.ndim))
            sum_dims.remove(channel_dim)
        else:
            # Per-tensor quantization: sum over all dimensions
            sum_dims = list(range(scale.ndim))

        if ctx.needs_input_grad[0]:
            mask_x = (scaled > qn) & (scaled < qp)  # strict as original
            grad_x = grad_output * mask_x / scale
        if ctx.needs_input_grad[1]:
            delta = -scaled / scale
            contrib = delta.clone()
            mask_saturated = (scaled < qn) | (scaled > qp)
            if mask_saturated.any():
                contrib[mask_saturated] = 0
            if sum_dims:
                grad_scale = (grad_output * contrib).sum(dim=sum_dims)
            else:
                grad_scale = grad_output * contrib
        if ctx.needs_input_grad[2]:
            grad_zp_contrib = -1.0 / scale
            # Zero out gradients if saturated (zp shouldn't move if we are clamped)
            mask_active = (scaled > qn) & (scaled < qp)
            grad_zp_contrib = grad_zp_contrib * mask_active.float()
            # Sum unscaled gradients
            if sum_dims:
                grad_zp = (grad_output * grad_zp_contrib).sum(dim=sum_dims)
            else:
                grad_zp = grad_output * grad_zp_contrib

        # other grads (qn, qp) are None (not learned)
        return grad_x, grad_scale, grad_zp, None, None, None, None, None
