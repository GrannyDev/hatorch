import torch
from torch import Tensor


class LsqLearnableCodebookQuantizer:
    @staticmethod
    def gradscale(x: Tensor, scale: float | Tensor) -> Tensor:
        y_out = x
        y_grad = x * scale
        return (y_out - y_grad).detach() + y_grad

    @staticmethod
    def _forward_with_real_backward(forward_tensor: Tensor, backward_tensor: Tensor) -> Tensor:
        return (forward_tensor - backward_tensor).detach() + backward_tensor

    @staticmethod
    def _prepare_targets_per_channel(targets: Tensor, channels: int) -> Tensor:
        if targets.ndim == 1:
            return targets.unsqueeze(0).expand(channels, -1)
        targets_per_channel = targets
        if targets_per_channel.shape[0] == 1 and channels > 1:
            targets_per_channel = targets_per_channel.expand(channels, -1)
        return targets_per_channel

    @staticmethod
    def project_targets(targets: Tensor, qn: int, qp: int) -> Tensor:
        qn_i = int(qn)
        qp_i = int(qp)
        if targets.ndim not in (1, 2):
            raise ValueError("targets must be 1D or 2D.")

        squeeze = targets.ndim == 1
        sorted_targets = torch.sort(targets, dim=-1).values
        if squeeze:
            sorted_targets = sorted_targets.unsqueeze(0)

        num_levels = sorted_targets.shape[-1]
        if num_levels > (qp_i - qn_i + 1):
            raise ValueError(
                f"Cannot make {num_levels} unique integer centroids in range [{qn_i}, {qp_i}]."
            )

        idx = torch.arange(num_levels, device=sorted_targets.device, dtype=sorted_targets.dtype)
        lower = float(qn_i) + idx
        upper = float(qp_i) - (num_levels - 1 - idx)

        projected = torch.round(sorted_targets).clamp(lower, upper)

        # Enforce strict monotonicity with unit spacing using only tensor ops.
        projected = torch.cummax(projected - idx, dim=-1).values + idx
        tail_idx = (num_levels - 1) - idx
        projected = torch.flip(
            torch.cummin(torch.flip(projected + tail_idx, dims=[-1]), dim=-1).values,
            dims=[-1],
        ) - tail_idx
        projected = torch.cummax(projected - idx, dim=-1).values + idx

        if qn_i <= 0 <= qp_i:
            zero_missing = ~torch.any(projected == 0, dim=-1)
            if torch.any(zero_missing):
                replace_idx = torch.argmin(torch.abs(sorted_targets), dim=-1, keepdim=True)
                projected = projected.clone()
                projected[zero_missing] = projected[zero_missing].scatter(
                    1,
                    replace_idx[zero_missing],
                    torch.zeros_like(replace_idx[zero_missing], dtype=projected.dtype),
                )
                projected = projected.clamp(lower, upper)
                projected = torch.cummax(projected - idx, dim=-1).values + idx
                projected = torch.flip(
                    torch.cummin(torch.flip(projected + tail_idx, dims=[-1]), dim=-1).values,
                    dims=[-1],
                ) - tail_idx
                projected = torch.cummax(projected - idx, dim=-1).values + idx

        projected = projected.to(dtype=targets.dtype)
        if squeeze:
            return projected.squeeze(0)
        return projected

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
    ) -> Tensor | tuple[Tensor, Tensor, Tensor, Tensor]:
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

        scaled_c_first = torch.movedim(scaled, channel_dim, 0)
        channels = scaled_c_first.shape[0]

        targets_per_channel = LsqLearnableCodebookQuantizer._prepare_targets_per_channel(targets, channels)
        sorted_targets_per_channel = torch.sort(targets_per_channel, dim=1).values
        projected_targets_per_channel = LsqLearnableCodebookQuantizer.project_targets(
            sorted_targets_per_channel,
            qn,
            qp,
        )
        projected_targets_ste = LsqLearnableCodebookQuantizer._forward_with_real_backward(
            projected_targets_per_channel,
            sorted_targets_per_channel,
        )
        rounded_targets_per_channel = projected_targets_per_channel
        active_qn = rounded_targets_per_channel.min(dim=1).values
        active_qp = rounded_targets_per_channel.max(dim=1).values
        num_levels = rounded_targets_per_channel.shape[1]
        target_shape = [channels] + [1] * (scaled_c_first.ndim - 1) + [num_levels]
        targets_expanded = rounded_targets_per_channel.view(*target_shape)
        clip_shape = [channels] + [1] * (scaled_c_first.ndim - 1)
        clipped_c_first = scaled_c_first.clamp(
            min=active_qn.view(*clip_shape),
            max=active_qp.view(*clip_shape),
        )
        differences = torch.abs(clipped_c_first.unsqueeze(-1) - targets_expanded)
        indices = torch.argmin(differences, dim=-1, keepdim=True).long()
        rounded_c_first = torch.gather(
            targets_expanded.expand(*clipped_c_first.shape, num_levels),
            dim=-1,
            index=indices,
        ).squeeze(-1)
        rounded = torch.movedim(rounded_c_first, 0, channel_dim)

        # Extra path vs step-driven: gradients to selected floating-point codebook entries.
        indices_flat = indices.squeeze(-1).reshape(channels, -1)
        offsets = (
            torch.arange(channels, device=indices_flat.device, dtype=indices_flat.dtype).unsqueeze(1) * num_levels
        )
        usage_counts = torch.bincount(
            (indices_flat + offsets).reshape(-1),
            minlength=channels * num_levels,
        ).view(channels, num_levels).to(dtype=targets.dtype)
        selected_targets_ste_flat = torch.gather(projected_targets_ste, 1, indices_flat)
        selected_targets_ste = selected_targets_ste_flat.view_as(indices.squeeze(-1))
        selected_targets_ste = torch.movedim(selected_targets_ste, 0, channel_dim)
        codebook_surrogate = selected_targets_ste - selected_targets_ste.detach()
        clipped = torch.movedim(clipped_c_first, 0, channel_dim)
        backward = clipped + codebook_surrogate

        quant = LsqLearnableCodebookQuantizer._forward_with_real_backward(rounded, backward)
        if return_metadata:
            return quant, meta_scale, meta_zp, usage_counts
        return quant
