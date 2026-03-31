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
    def _prepare_per_channel(values: Tensor, channels: int, name: str) -> Tensor:
        if values.ndim == 1:
            return values.unsqueeze(0).expand(channels, -1)
        if values.ndim != 2:
            raise ValueError(f"{name} must be 1D or 2D, got shape {tuple(values.shape)}.")
        if values.shape[0] == 1 and channels > 1:
            return values.expand(channels, -1)
        if values.shape[0] != channels:
            raise ValueError(
                f"{name} first dimension must match channel count {channels}, got shape {tuple(values.shape)}."
            )
        return values

    @staticmethod
    def _midpoint_boundaries(targets_per_channel: Tensor) -> Tensor:
        if targets_per_channel.shape[1] < 2:
            return targets_per_channel.new_empty(targets_per_channel.shape[0], 0)
        return 0.5 * (targets_per_channel[:, :-1] + targets_per_channel[:, 1:])

    @staticmethod
    def _normalize_rounding_boundaries(
        rounding_limits_per_channel: Tensor,
        num_levels: int,
    ) -> Tensor:
        num_limits = rounding_limits_per_channel.shape[1]
        if num_limits == max(num_levels - 1, 0):
            boundaries = rounding_limits_per_channel
        elif num_limits == num_levels + 1:
            if not torch.isneginf(rounding_limits_per_channel[:, 0]).all():
                raise ValueError("rounding_limits must start with -inf when interval bounds are provided.")
            if not torch.isposinf(rounding_limits_per_channel[:, -1]).all():
                raise ValueError("rounding_limits must end with +inf when interval bounds are provided.")
            boundaries = rounding_limits_per_channel[:, 1:-1]
        elif num_limits == num_levels + 2:
            if not torch.isneginf(rounding_limits_per_channel[:, 0]).all():
                raise ValueError("rounding_limits must start with -inf when interval bounds are provided.")
            if not torch.isposinf(rounding_limits_per_channel[:, -1]).all():
                raise ValueError("rounding_limits must end with +inf when interval bounds are provided.")
            # Tolerate the redundant trailing clip limit used by some specs/examples.
            boundaries = rounding_limits_per_channel[:, 1:-2]
        else:
            raise ValueError(
                "rounding_limits must contain either N-1 internal boundaries, "
                "N+1 interval bounds including +/-inf, or the tolerated N+2 variant."
            )

        if boundaries.numel() > 0:
            diffs = boundaries[:, 1:] - boundaries[:, :-1]
            if not torch.all(diffs >= 0):
                raise ValueError("rounding_limits must be sorted in non-decreasing order.")
        return boundaries

    @staticmethod
    def _round_to_targets(
        scaled: Tensor,
        targets: Tensor,
        rounding_limits: Tensor | None,
        channel_dim: int,
    ) -> Tensor:
        scaled_c_first = torch.movedim(scaled, channel_dim, 0)
        channels = scaled_c_first.shape[0]
        targets_per_channel = LsqStepDrivenQuantizer._prepare_per_channel(
            targets,
            channels,
            "targets",
        )
        if rounding_limits is None:
            boundaries = LsqStepDrivenQuantizer._midpoint_boundaries(targets_per_channel)
        else:
            rounding_limits_per_channel = LsqStepDrivenQuantizer._prepare_per_channel(
                rounding_limits,
                channels,
                "rounding_limits",
            )
            boundaries = LsqStepDrivenQuantizer._normalize_rounding_boundaries(
                rounding_limits_per_channel,
                targets_per_channel.shape[1],
            )

        num_levels = targets_per_channel.shape[1]
        boundary_shape = [channels] + [1] * (scaled_c_first.ndim - 1) + [boundaries.shape[1]]
        target_shape = [channels] + [1] * (scaled_c_first.ndim - 1) + [num_levels]
        targets_expanded = targets_per_channel.view(*target_shape)
        if boundaries.shape[1] == 0:
            indices = torch.zeros_like(scaled_c_first, dtype=torch.long).unsqueeze(-1)
        else:
            boundaries_expanded = boundaries.view(*boundary_shape)
            indices = (scaled_c_first.unsqueeze(-1) >= boundaries_expanded).sum(dim=-1, keepdim=True)
            indices = indices.clamp(max=num_levels - 1)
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
        rounding_limits: Tensor | None,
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

            q(x) = R((x - z) / s), where R is defined either by the provided
            rounding limits or by midpoint boundaries between target levels.
        """
        # Apply LSQ grad scaling directly here (instead of external hooks).
        meta_scale = LsqStepDrivenQuantizer.gradscale(scale, grad_scale_factor)
        meta_zp = LsqStepDrivenQuantizer.gradscale(zp, grad_zp_factor)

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

        clipped = scaled.clamp(qn, qp)
        rounded = LsqStepDrivenQuantizer._round_to_targets(
            clipped,
            targets,
            rounding_limits,
            channel_dim,
        )
        quant = LsqStepDrivenQuantizer._forward_with_real_backward(rounded, clipped)
        if return_metadata:
            return quant, meta_scale, meta_zp
        return quant
