import math
from bdb import effective
from typing import Any, Tuple

import torch
from torch import Tensor

from hatorch.quantizers.scale_approximation import ScaleApproximation

class LsqUniformQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        scale: Tensor,
        zp: Tensor,
        qn: int,
        qp: int,
        fused_scales: bool = False,
        scale_approx_type: ScaleApproximation = ScaleApproximation.NONE,
        approx_bits: int | None = None
    ) -> Tensor:
        r"""
        The formula used is:

            q(x) = scale * round(clip((x+b)/s, min, max))

        """
        # Determine channel dimension and reshape scale/zp for broadcasting
        channel_dim = 0
        if scale.numel() > 1:
            # Fused scale case or channels at dim 1 (activations)
            if scale.numel() != zp.numel() or (x.ndim > 1 and scale.numel() == x.shape[1]):
                new_shape = [1, scale.numel()] + [1] * (x.ndim - 2)
                channel_dim = 1
            else:
                # Channels at dim 0 (weights/bias)
                new_shape = [scale.numel()] + [1] * (x.ndim - 1)
            scale = scale.view(new_shape)
            zp = zp.view(1) if zp.numel() == 1 else zp.view(new_shape)

        if fused_scales:
            # then this is an activation quantizer where scale is m=s1*s2/s3
            # pre-scaled zero-point in lsq class, just round to integer
            zp = zp.round()
            if scale_approx_type == ScaleApproximation.NONE:
                scaled = (x / scale) - zp
                real_scaled = scaled
            elif scale_approx_type == ScaleApproximation.FIXED_POINT:
                int_scale = torch.round((1 / scale) * float(1 << approx_bits)).to(torch.int64)  # int64 multipliers
                prod = (int_scale * x).to(torch.int64)  # convert to int64 for fixed-point arithmetic
                round_to_nearest = 1 << (approx_bits - 1)
                prod_rounded = prod + torch.sign(prod.float()).to(torch.int64) * round_to_nearest
                scaled = ((prod_rounded >> approx_bits) - zp).float()  # shift as integer, then convert back to float
                real_scaled = ((1 / scale) * x) - zp # real scaled for backward, approximation only in forward
            elif scale_approx_type == ScaleApproximation.POWER_OF_TWO:
                # Approximate each scale value to the nearest positive power of two.
                tiny = torch.finfo(scale.dtype).tiny
                scale_abs = scale.abs().clamp_min(tiny)
                nearest_exp = torch.round(torch.log2(scale_abs))
                scaled = (x * torch.pow(2, -nearest_exp)) - zp
                real_scaled = ((1 / scale) * x) - zp # real scaled for backward, approximation only in forward
            else:
                raise ValueError(f"Unsupported scale approximation type: {scale_approx_type}")
        else:
            scaled = (x - zp) / scale
            real_scaled = scaled
        rounded = scaled.clamp(qn, qp).round()  # clamp

        # save what backward needs
        ctx.save_for_backward(real_scaled, scale)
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
        #print(grad_output.shape, sum_dims, scale.numel(), scale.shape)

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
