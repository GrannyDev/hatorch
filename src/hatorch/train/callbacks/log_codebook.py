"""Callback for logging codebook usage and drift statistics to TensorBoard."""

from typing import Dict, Optional

import torch
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter

from hatorch.models import Model
from hatorch.quantizers.lsq import LsqQuantizer
from hatorch.train.trainer_control import TrainerControl
from hatorch.train.trainer_state import TrainerState
from hatorch.train.training_args import TrainingArguments
from hatorch.train.utils import LoggingStrategy

from .trainer_callback import TrainerCallback


class LogCodebookStatsCallback(TrainerCallback):
    """
    Log per-quantizer codebook usage and code drift.

    Usage is computed during forward passes by `LsqQuantizer` when monitoring is enabled.
    Drift is the per-log-step change in floating-point codebook entries.
    """

    def __init__(self, weights_only: bool = True):
        self.weights_only = weights_only

    def _should_track(self, quantizer: LsqQuantizer) -> bool:
        if self.weights_only and quantizer.is_activation:
            return False
        return (
            quantizer.is_non_uniform_bitwidth
            or quantizer.auto_determine_weights is not None
        ) and isinstance(quantizer.bit_width, torch.Tensor)

    def on_train_begin(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
    ):
        for module in model.model.modules():
            if isinstance(module, LsqQuantizer) and self._should_track(module):
                module.enable_codebook_monitoring(True)

    def on_log(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
        last_metrics: Dict[str, float],
        summary_writer: SummaryWriter,
    ):
        step = (
            state.global_step
            if args.logging_strategy == LoggingStrategy.STEPS
            else state.epoch
        )

        for layer_name, module in model.model.named_modules():
            if not isinstance(module, LsqQuantizer) or not self._should_track(module):
                continue

            tag_prefix = f"Codebook/{layer_name.replace('.', '/') or 'root'}"

            usage = module.codebook_usage.detach()
            if usage.numel() > 0:
                usage_flat = usage.reshape(-1).float()
                total = usage_flat.sum()
                if total.item() > 0:
                    probs = usage_flat / total
                    entropy = -(probs * (probs + 1e-12).log()).sum()
                    max_entropy = torch.log(torch.tensor(float(probs.numel()), device=probs.device))
                    norm_entropy = entropy / max_entropy if max_entropy.item() > 0 else torch.tensor(0.0, device=probs.device)
                    active_levels = (usage_flat > 0).sum()

                    summary_writer.add_scalar(f"{tag_prefix}/usage_total", total.item(), step)
                    summary_writer.add_scalar(f"{tag_prefix}/usage_active_levels", active_levels.item(), step)
                    summary_writer.add_scalar(f"{tag_prefix}/usage_norm_entropy", norm_entropy.item(), step)
                    summary_writer.add_histogram(f"{tag_prefix}/usage_counts", usage_flat.cpu(), step)

            codebook_fp = module.bit_width.detach().float()
            codebook_rounded = torch.round(codebook_fp)
            summary_writer.add_histogram(f"{tag_prefix}/codebook_fp", codebook_fp.reshape(-1).cpu(), step)
            summary_writer.add_histogram(
                f"{tag_prefix}/codebook_rounded",
                codebook_rounded.reshape(-1).cpu(),
                step,
            )
            summary_writer.add_scalar(
                f"{tag_prefix}/drift_l1_mean",
                module.codebook_drift_l1.detach().float().item(),
                step,
            )
            summary_writer.add_scalar(
                f"{tag_prefix}/drift_linf",
                module.codebook_drift_linf.detach().float().item(),
                step,
            )
