import torch
from torch import Tensor


class LsqLearnableCodebookQuantizer:
    @staticmethod
    def gradscale(x: Tensor, scale: float | Tensor) -> Tensor:
        y_out = x
        y_grad = x * scale
        return (y_out - y_grad).detach() + y_grad

    @staticmethod
    def _forward_with_surrogate(forward_tensor: Tensor, surrogate_tensor: Tensor) -> Tensor:
        return (forward_tensor - surrogate_tensor).detach() + surrogate_tensor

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
        in_scale: Tensor | None = None,
        symmetric: bool = True,
        return_metadata: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        r"""
        The formula used is:

            q(x) = argmin_{c_k in targets} |(x+b)/s - c_k|
        """
        # Apply LSQ grad scaling directly here (instead of external hooks).
        meta_scale = LsqLearnableCodebookQuantizer.gradscale(scale, grad_scale_factor)
        meta_zp = LsqLearnableCodebookQuantizer.gradscale(zp, grad_zp_factor)

        if fused_scales and in_scale is not None:
            scale = meta_scale / in_scale.view(-1)
            if not symmetric:
                zp = (meta_zp / meta_scale.view(-1)).detach()
            else:
                zp = meta_zp
        else:
            scale = meta_scale
            zp = meta_zp

        # Compute scaled representation.
        channel_dim = 0  # assume channel first
        if scale.numel() > 1:
            if scale.numel() != zp.numel():
                # fused scale case, zp stays scalar and channels are on dim 1
                new_shape = [1] + [scale.numel()] + [1] * (x.ndim - 2)
                channel_dim = 1
            else:
                # for broadcasting, assume channel first
                new_shape = [scale.numel()] + [1] * (x.ndim - 1)
                zp = zp.view(new_shape)
            scale = scale.view(new_shape)
        scaled = (x - zp) / scale

        # Find nearest target constant for each element.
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

        # Reuse step-driven delta_k weighting for x/scale/zp gradients.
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

        # Surrogate gradient decomposition:
        # - step_surrogate drives x/scale/zp as in step-driven quantizer.
        # - target_surrogate injects gradients to the selected code values.
        step_surrogate = scaled.clamp(qn, qp) * inv_deltak.detach()
        target_surrogate = rounded - rounded.detach()
        surrogate = step_surrogate + target_surrogate * 25

        quant = LsqLearnableCodebookQuantizer._forward_with_surrogate(rounded, surrogate)
        if return_metadata:
            return quant, meta_scale, meta_zp
        return quant
