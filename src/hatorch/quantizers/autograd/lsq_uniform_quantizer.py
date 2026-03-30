import torch
from torch import Tensor

from hatorch.quantizers.scale_approximation import ScaleApproximation


class LsqUniformQuantizer:
    @staticmethod
    def gradscale(x: Tensor, scale: float | Tensor) -> Tensor:
        y_out = x
        y_grad = x * scale
        return (y_out - y_grad).detach() + y_grad

    @staticmethod
    def roundpass(x: Tensor) -> Tensor:
        y_out = x.round()
        y_grad = x
        return (y_out - y_grad).detach() + y_grad

    @staticmethod
    def _forward_with_real_backward(forward_tensor: Tensor, backward_tensor: Tensor) -> Tensor:
        return (forward_tensor - backward_tensor).detach() + backward_tensor

    @staticmethod
    def _approx_power_of_two(scale: Tensor) -> Tensor:
        tiny = torch.finfo(scale.dtype).tiny
        scale_abs = scale.abs().clamp_min(tiny)
        nearest_exp = torch.round(torch.log2(scale_abs))
        return torch.sign(scale) * torch.pow(2.0, nearest_exp)

    @staticmethod
    def apply(
        x: Tensor,
        scale: Tensor,
        zp: Tensor,
        qn: int,
        qp: int,
        grad_scale_factor: float | Tensor = 1.0,
        grad_zp_factor: float | Tensor = 1.0,
        fused_scales: bool = False,
        scale_approx_type: ScaleApproximation = ScaleApproximation.NONE,
        approx_bits: int | None = None,
        s_a: Tensor | None = None,
        s_w: Tensor | None = None,
        symmetric: bool = True,
        return_metadata: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        r"""Uniform LSQ quantization with STE-style detach tricks."""

        # Apply LSQ grad scaling directly here (instead of external hooks).
        meta_scale = LsqUniformQuantizer.gradscale(scale, grad_scale_factor)
        meta_zp = LsqUniformQuantizer.gradscale(zp, grad_zp_factor)

        input_scale = (s_a * s_w) if (s_a is not None and s_w is not None) else s_a

        approx_scale = None
        if fused_scales and input_scale is not None:
            scale = meta_scale / input_scale.view(-1)
            if not symmetric:
                zp = (meta_zp / meta_scale.view(-1)).detach()
            else:
                zp = meta_zp

            if scale_approx_type == ScaleApproximation.POWER_OF_TWO:
                approx_meta_scale = LsqUniformQuantizer._approx_power_of_two(meta_scale)
                if s_a is not None and s_w is not None:
                    approx_input_scale = (
                        LsqUniformQuantizer._approx_power_of_two(s_a)
                        * LsqUniformQuantizer._approx_power_of_two(s_w)
                    )
                else:
                    approx_input_scale = LsqUniformQuantizer._approx_power_of_two(input_scale)
                approx_scale = approx_meta_scale / approx_input_scale.view(-1)
        else:
            scale = meta_scale
            zp = meta_zp

        # Determine broadcasting shape for per-channel scale/zp.
        if scale.numel() > 1:
            if scale.numel() != zp.numel() or (x.ndim > 1 and scale.numel() == x.shape[1]):
                new_shape = [1, scale.numel()] + [1] * (x.ndim - 2)
            else:
                new_shape = [scale.numel()] + [1] * (x.ndim - 1)
            scale = scale.view(new_shape)
            if approx_scale is not None:
                approx_scale = approx_scale.view(new_shape)
            zp = zp.view(1) if zp.numel() == 1 else zp.view(new_shape)

        if fused_scales:
            # then this is an activation quantizer where scale is m=s1*s2/s3
            # pre-scaled zero-point in lsq class, just round to integer
            zp = zp.round()
            real_scaled = (x / scale) - zp
            if scale_approx_type == ScaleApproximation.NONE:
                scaled = real_scaled
            elif scale_approx_type == ScaleApproximation.POWER_OF_TWO:
                if approx_scale is None:
                    raise ValueError("approx_scale must be computed for POWER_OF_TWO fused quantization.")
                approx_scaled = (x / approx_scale) - zp
                scaled = LsqUniformQuantizer._forward_with_real_backward(approx_scaled, real_scaled)
            elif scale_approx_type == ScaleApproximation.FIXED_POINT:
                if approx_bits is None:
                    raise ValueError("approx_bits must be provided for FIXED_POINT scale approximation.")
                int_scale = torch.round((1 / scale) * float(1 << approx_bits)).to(torch.int64)  # int64 multipliers
                prod = (int_scale * x).to(torch.int64)  # convert to int64 for fixed-point arithmetic
                round_to_nearest = 1 << (approx_bits - 1)
                prod_rounded = prod + round_to_nearest
                approx_scaled = ((prod_rounded >> approx_bits) - zp).float()
                scaled = LsqUniformQuantizer._forward_with_real_backward(approx_scaled, real_scaled)
            else:
                raise ValueError(f"Unsupported scale approximation type: {scale_approx_type}")
        else:
            scaled = (x - zp) / scale

        clipped = scaled.clamp(qn, qp)
        rounded = LsqUniformQuantizer.roundpass(clipped)
        if return_metadata:
            return rounded, meta_scale, meta_zp
        return rounded
