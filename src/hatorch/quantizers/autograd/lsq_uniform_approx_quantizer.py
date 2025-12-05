import torch
from torch import Tensor
from typing import Any

class LsqUniformQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, scale: Tensor, zp: Tensor, qn: int, qp: int) -> Tensor:
        r"""
        The formula used is:

            q(x) = round( clip( (x - zp) / scale, qn, qp ) )

        This forward replaces the floating-point division by a fixed-point
        multiplication approximation for M = 1/scale:

            quantized_multiplier = round(M * 2^B)
            approx_scaled = round( (round(x - zp) * quantized_multiplier) / 2^B )

        We still save the true floating `scaled_true = (x - zp) / scale` for
        the backward pass so gradients are computed the same as before (STE).
        """
        # How many fractional bits to use for fixed-point multiplier (tuneable)
        fractional_bits = 31  # default: Q31-style accuracy; safe to reduce if you need

        # compute shapes & broadcasting like original implementation
        channel_dim = 0  # assume channel first
        if scale.numel() > 1:
            if scale.numel() != zp.numel():
                # fused-scale case (zp stays scalar)
                new_shape = [1] + [scale.numel()] + [1] * (x.ndim - 2)
                channel_dim = 1
            else:
                new_shape = [scale.numel()] + [1] * (x.ndim - 1)
                zp = zp.view(new_shape)
            scale_view = scale.view(new_shape)
        else:
            scale_view = scale  # will broadcast automatically

        # --- Fixed-point approximation of division by `scale_view` ---
        # quantized multiplier per scale element: q = round((1/scale) * 2^B)
        # compute on the un-reshaped scale to get one multiplier per channel (or one scalar)
        # prevent NaNs / Infs if scale contains zeros (optional safety)
        # inv_scale = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
        q_int = torch.round(scale_view * float(1 << fractional_bits)).to(torch.int64)  # int64 multipliers

        # reshape q_int to broadcast like scale_view
        if q_int.numel() > 1:
            q_int = q_int.view(new_shape).to(torch.int64)

        # Convert (x - zp) to integer-like values we will multiply by q_int
        # Round x-zp to nearest integer first (assumes x is integer-like)
        x_minus_zp = x - zp
        x_int = torch.round(x_minus_zp).to(torch.int64)

        # compute product in 64-bit to avoid overflow: prod = x_int * q_int
        prod = x_int * q_int  # dtype: int64, broadcastable shapes

        # sign-aware rounding for right shift (round-to-nearest)
        rounding = 1 << (fractional_bits - 1)
        # add sign * rounding to implement nearest rounding before shift
        prod_rounded = prod + torch.sign(prod) * rounding

        # arithmetic right shift (keeps sign) to divide by 2^fractional_bits
        approx_scaled_int = prod_rounded >> fractional_bits  # int64 result

        # clamp to quantization range and cast back to original dtype for downstream ops
        approx_scaled = approx_scaled_int.clamp(qn, qp).to(x.dtype)

        # Save for backward: the *true* float scaled and original scale (float)
        ctx.save_for_backward(approx_scaled, scale_view)
        ctx.other = (qn, qp, channel_dim)  # fractional_bits not needed in backward

        return approx_scaled

    @staticmethod
    def backward(ctx, grad_output):
        # This is your original backward (STE-ish). I left the math unchanged.
        scaled, scale = ctx.saved_tensors
        qn, qp, channel_dim = ctx.other

        grad_x = grad_scale = grad_zp = None

        # Determine which dimensions to sum over for scale/zp gradients
        if scale.numel() > 1:
            # Per-channel quantization: sum over all dimensions except channel dimension
            sum_dims = list(range(grad_output.ndim))
            sum_dims.remove(channel_dim)
        else:
            # Per-tensor quantization: sum over all dimensions
            sum_dims = list(range(scale.ndim))

        if ctx.needs_input_grad[0]:
            # STE for x: pass gradients only where not saturated
            mask_x = (scaled > qn) & (scaled < qp)  # strict as original
            grad_x = grad_output * mask_x / scale

        if ctx.needs_input_grad[1]:
            # gradient w.r.t. scale (LSQ formula)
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
        return grad_x, grad_scale, grad_zp, None, None
