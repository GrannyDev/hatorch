import torch
from torch import Tensor


class LsqStepDrivenQuantizer:
    @staticmethod
    def gradscale(x: Tensor, scale: float | Tensor) -> Tensor:
        y_out = x
        y_grad = x * scale
        return (y_out - y_grad).detach() + y_grad

    @staticmethod
    def _forward_with_real_backward(forward_tensor: Tensor, backward_tensor: Tensor) -> Tensor:
        return (forward_tensor - backward_tensor).detach() + backward_tensor

    @staticmethod
    def _round_to_nearest_targets(
        scaled: Tensor,
        targets: Tensor,
        channel_dim: int,
    ) -> Tensor:
        # targets:
        # - 1D: shared targets for all channels
        # - 2D: per-channel targets [channels, num_levels]
        scaled_c_first = torch.movedim(scaled, channel_dim, 0)
        channels = scaled_c_first.shape[0]
        if targets.ndim == 1:
            targets_per_channel = targets.unsqueeze(0).expand(channels, -1)
        else:
            targets_per_channel = targets
            if targets_per_channel.shape[0] == 1 and channels > 1:
                targets_per_channel = targets_per_channel.expand(channels, -1)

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
        return torch.movedim(rounded_c_first, 0, channel_dim)

    @staticmethod
    def apply(
        x: Tensor,
        scale: Tensor,
        zp: Tensor,
        targets: Tensor,
        qn: int,
        qp: int,
        grad_scale_factor: float | Tensor = 1.0,
        grad_zp_factor: float | Tensor = 1.0,
        fused_scales: bool = False,
        s_a: Tensor | None = None,
        s_w: Tensor | None = None,
        symmetric: bool = True,
        return_metadata: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        r"""
        The formula used is:

            q(x) = argmin_{c_k in targets} |(x+b)/s - c_k|
        """
        # Apply LSQ grad scaling directly here (instead of external hooks).
        meta_scale = LsqStepDrivenQuantizer.gradscale(scale, grad_scale_factor)
        meta_zp = LsqStepDrivenQuantizer.gradscale(zp, grad_zp_factor)

        input_scale = (s_a * s_w) if (s_a is not None and s_w is not None) else s_a

        if fused_scales and input_scale is not None:
            scale = meta_scale / input_scale.view(-1)
            if not symmetric:
                zp = (meta_zp / meta_scale.view(-1)).detach()
            else:
                zp = meta_zp
        else:
            scale = meta_scale
            zp = meta_zp

        # Determine broadcasting shape for per-channel scale/zp.
        channel_dim = 0
        if scale.numel() > 1:
            if scale.numel() != zp.numel() or (x.ndim > 1 and scale.numel() == x.shape[1]):
                new_shape = [1, scale.numel()] + [1] * (x.ndim - 2)
                channel_dim = 1
            else:
                new_shape = [scale.numel()] + [1] * (x.ndim - 1)
            scale = scale.view(new_shape)
            zp = zp.view(1) if zp.numel() == 1 else zp.view(new_shape)

        if fused_scales:
            # Pre-scaled zero-point in lsq class, just round to integer.
            zp = zp.round()
            scaled = (x / scale) - zp
        else:
            scaled = (x - zp) / scale

        clipped = scaled.clamp(qn, qp)
        rounded = LsqStepDrivenQuantizer._round_to_nearest_targets(
            clipped,
            targets,
            channel_dim,
        )
        quant = LsqStepDrivenQuantizer._forward_with_real_backward(rounded, clipped)
        if return_metadata:
            return quant, meta_scale, meta_zp
        return quant
