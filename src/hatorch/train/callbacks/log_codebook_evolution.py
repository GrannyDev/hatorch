"""Callback for tracking and plotting learnable LSQ codebook evolution."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter

from hatorch.models import Model
from hatorch.quantizers.lsq import LsqQuantizer
from hatorch.train.codebook_plots import plot_codebook_evolution_from_history
from hatorch.train.trainer_control import TrainerControl
from hatorch.train.trainer_state import TrainerState
from hatorch.train.training_args import TrainingArguments

from .trainer_callback import TrainerCallback


class LearnableCodebookEvolutionCallback(TrainerCallback):
    def __init__(
        self,
        output_root: str,
        enabled: bool = True,
        output_subdir: str = "codebook_evolution",
        include_epoch_zero: bool = True,
        print_summary: bool = True,
    ):
        self.output_root = output_root
        self.enabled = enabled
        self.output_subdir = output_subdir
        self.include_epoch_zero = include_epoch_zero
        self.print_summary = print_summary

        self._last_recorded_epoch: Optional[int] = None
        self._history: Dict[str, List[torch.Tensor]] = {}
        self._epochs: Dict[str, List[int]] = {}

    def _iter_learnable_codebooks(self, model_module: torch.nn.Module):
        for layer_name, layer in model_module.named_modules():
            if not hasattr(layer, "weight_quantizer"):
                continue
            quantizer = layer.weight_quantizer
            if not isinstance(quantizer, LsqQuantizer):
                continue
            if not getattr(quantizer, "auto_determine_weights_learnable_codebook", False):
                continue
            if not isinstance(getattr(quantizer, "bit_width", None), torch.nn.Parameter):
                continue
            yield layer_name, quantizer.bit_width.detach().float().cpu().clone()

    def _record_epoch(self, model_module: torch.nn.Module, epoch: int) -> None:
        for layer_name, codebook in self._iter_learnable_codebooks(model_module):
            if layer_name not in self._history:
                self._history[layer_name] = []
                self._epochs[layer_name] = []
            self._history[layer_name].append(codebook)
            self._epochs[layer_name].append(epoch)

    def on_train_begin(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
    ):
        if not self.enabled:
            return
        self._history = {}
        self._epochs = {}
        self._last_recorded_epoch = None
        if self.include_epoch_zero:
            self._record_epoch(model.model, epoch=0)

    def on_log(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
        # Specific to `on_log`:
        last_metrics: Dict[str, float],
        summary_writer: SummaryWriter,
    ):
        if not self.enabled:
            return
        current_epoch = int(state.epoch)
        if current_epoch <= 0 or current_epoch == self._last_recorded_epoch:
            return
        self._record_epoch(model.model, epoch=current_epoch)
        self._last_recorded_epoch = current_epoch

    def save_plots(self) -> list[str]:
        if not self.enabled:
            return []
        return plot_codebook_evolution_from_history(
            history=self._history,
            epochs=self._epochs,
            output_root=self.output_root,
            output_subdir=self.output_subdir,
            print_summary=self.print_summary,
        )


LogCodebookEvolutionCallback = LearnableCodebookEvolutionCallback
LogCodebookStatsCallback = LearnableCodebookEvolutionCallback
