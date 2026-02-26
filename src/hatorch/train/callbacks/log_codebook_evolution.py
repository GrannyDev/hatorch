"""Callback that tracks codebook values over time and renders evolution plots."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, Optional

import matplotlib
import numpy as np
import torch
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter

from hatorch.models import Model
from hatorch.quantizers.lsq import LsqQuantizer
from hatorch.train.trainer_control import TrainerControl
from hatorch.train.trainer_state import TrainerState
from hatorch.train.training_args import TrainingArguments
from hatorch.train.utils import LoggingStrategy
from hatorch.utils.logger import logger

from .trainer_callback import TrainerCallback

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402


class LogCodebookEvolutionCallback(TrainerCallback):
    """
    Track floating-point codebook entries across logs and render evolution line plots.

    The callback stores one snapshot of each tracked codebook at each `on_log` event
    and writes:
    - `codebook_evolution.csv`: long-form rows (layer, step, entry, value)
    - `<layer>.fp_lines.png`: floating-point codebook value trajectories
    - `<layer>.rounded_lines.png`: rounded codebook value trajectories (optional)
    """

    def __init__(
        self,
        weights_only: bool = True,
        learnable_only: bool = True,
        save_subdir: str = "codebook_evolution",
        include_rounded: bool = True,
        rounded_only: bool = False,
        plot_every_n_epochs: int = 1,
        write_tensorboard_figures: bool = True,
    ):
        if plot_every_n_epochs < 1:
            raise ValueError("plot_every_n_epochs must be >= 1.")

        self.weights_only = weights_only
        self.learnable_only = learnable_only
        self.save_subdir = save_subdir
        self.include_rounded = include_rounded
        self.rounded_only = rounded_only
        self.plot_every_n_epochs = plot_every_n_epochs
        self.write_tensorboard_figures = write_tensorboard_figures

        self._history_fp: Dict[str, list[torch.Tensor]] = {}
        self._history_rounded: Dict[str, list[torch.Tensor]] = {}
        self._steps: Dict[str, list[int]] = {}
        self._output_dir: Optional[Path] = None
        self._csv_path: Optional[Path] = None
        self._step_label = "epoch"
        self._log_counter = 0
        self._warned_no_quantizers = False

    def _should_track(self, quantizer: LsqQuantizer) -> bool:
        if self.weights_only and quantizer.is_activation:
            return False
        if not isinstance(quantizer.bit_width, torch.Tensor):
            return False

        if self.learnable_only:
            return isinstance(quantizer.bit_width, torch.nn.Parameter)

        return (
            quantizer.is_non_uniform_bitwidth
            or quantizer.auto_determine_weights is not None
        )

    @staticmethod
    def _layer_key(layer_name: str) -> str:
        return layer_name.replace(".", "/") or "root"

    @staticmethod
    def _safe_filename(layer_key: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", layer_key)

    @staticmethod
    def _build_matrix(history: list[torch.Tensor]) -> np.ndarray:
        if not history:
            return np.empty((0, 0), dtype=np.float32)

        max_entries = max(snapshot.numel() for snapshot in history)
        matrix = np.full((len(history), max_entries), np.nan, dtype=np.float32)
        for row_idx, snapshot in enumerate(history):
            values = snapshot.numpy()
            matrix[row_idx, : values.shape[0]] = values
        return matrix

    @staticmethod
    def _compute_figure_size(matrix: np.ndarray) -> tuple[float, float]:
        if matrix.size == 0:
            return 7.0, 4.0
        _, cols = matrix.shape
        width = min(16.0, max(7.0, 6.0 + cols * 0.20))
        height = min(9.0, max(4.0, 4.0 + cols * 0.05))
        return width, height

    def _render_trajectory_plot(
        self,
        matrix: np.ndarray,
        steps: list[int],
        title: str,
        value_label: str,
    ):
        fig_size = self._compute_figure_size(matrix)
        fig, ax = plt.subplots(figsize=fig_size)
        ax.set_title(title)
        ax.set_xlabel(self._step_label.capitalize())
        ax.set_ylabel(value_label)

        if matrix.size > 0 and steps:
            x = np.asarray(steps, dtype=np.float32)
            num_entries = matrix.shape[1]
            colors = plt.cm.tab20(np.linspace(0.0, 1.0, max(20, num_entries)))
            for entry_idx in range(num_entries):
                y = matrix[:, entry_idx]
                valid = np.isfinite(y)
                if not np.any(valid):
                    continue
                ax.plot(
                    x[valid],
                    y[valid],
                    linewidth=1.8,
                    alpha=0.95,
                    color=colors[entry_idx % colors.shape[0]],
                    label=f"code[{entry_idx}]",
                )

            if num_entries <= 20:
                ax.legend(
                    loc="upper left",
                    bbox_to_anchor=(1.01, 1.0),
                    borderaxespad=0.0,
                    fontsize="small",
                    ncol=1,
                )

        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
        fig.tight_layout()
        return fig

    def _init_output(self, args: TrainingArguments) -> None:
        output_dir = Path(args.output_dir) / self.save_subdir
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "codebook_evolution.csv"
        if not csv_path.exists():
            with csv_path.open("w", newline="", encoding="utf-8") as file_obj:
                writer = csv.writer(file_obj)
                writer.writerow(
                    [
                        "layer",
                        "step_axis",
                        "step",
                        "entry_index",
                        "value_fp",
                        "value_rounded",
                    ]
                )

        self._output_dir = output_dir
        self._csv_path = csv_path

    def _append_csv_rows(
        self,
        layer_key: str,
        step: int,
        values_fp: torch.Tensor,
        values_rounded: torch.Tensor,
    ) -> None:
        if self._csv_path is None:
            return

        with self._csv_path.open("a", newline="", encoding="utf-8") as file_obj:
            writer = csv.writer(file_obj)
            for entry_index, fp_value in enumerate(values_fp.tolist()):
                rounded_value = values_rounded[entry_index].item()
                writer.writerow(
                    [
                        layer_key,
                        self._step_label,
                        step,
                        entry_index,
                        float(fp_value),
                        float(rounded_value),
                    ]
                )

    def on_train_begin(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
    ):
        self._init_output(args)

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
        if self._output_dir is None:
            self._init_output(args)

        if args.logging_strategy == LoggingStrategy.STEPS:
            step = int(state.global_step)
            self._step_label = "step"
        else:
            step = int(state.epoch)
            self._step_label = "epoch"

        tracked_layers: list[str] = []
        for layer_name, module in model.model.named_modules():
            if not isinstance(module, LsqQuantizer) or not self._should_track(module):
                continue

            layer_key = self._layer_key(layer_name)
            values_fp = module.bit_width.detach().float().reshape(-1).cpu()
            values_rounded = torch.round(values_fp)

            self._history_fp.setdefault(layer_key, []).append(values_fp)
            self._history_rounded.setdefault(layer_key, []).append(values_rounded)
            self._steps.setdefault(layer_key, []).append(step)
            self._append_csv_rows(layer_key, step, values_fp, values_rounded)
            tracked_layers.append(layer_key)

        if not tracked_layers:
            if not self._warned_no_quantizers:
                logger.warning(
                    "LogCodebookEvolutionCallback did not find tracked quantizers "
                    "(weights_only=%s, learnable_only=%s).",
                    self.weights_only,
                    self.learnable_only,
                )
                self._warned_no_quantizers = True
            return

        self._log_counter += 1
        if args.logging_strategy == LoggingStrategy.EPOCH:
            if step % self.plot_every_n_epochs != 0:
                return
        elif self._log_counter % self.plot_every_n_epochs != 0:
            return

        for layer_key in tracked_layers:
            safe_name = self._safe_filename(layer_key)
            layer_steps = self._steps[layer_key]

            if not self.rounded_only:
                fp_matrix = self._build_matrix(self._history_fp[layer_key])
                fp_fig = self._render_trajectory_plot(
                    fp_matrix,
                    layer_steps,
                    title=f"{layer_key} codebook (floating-point)",
                    value_label="Code value",
                )
                fp_path = self._output_dir / f"{safe_name}.fp_lines.png"
                fp_fig.savefig(fp_path, dpi=160)
                if self.write_tensorboard_figures:
                    summary_writer.add_figure(
                        f"CodebookEvolution/{layer_key}/fp_lines",
                        fp_fig,
                        global_step=step,
                        close=False,
                    )
                plt.close(fp_fig)

            if not self.include_rounded and not self.rounded_only:
                continue

            rounded_matrix = self._build_matrix(self._history_rounded[layer_key])
            rounded_fig = self._render_trajectory_plot(
                rounded_matrix,
                layer_steps,
                title=f"{layer_key} codebook (rounded)",
                value_label="Rounded code value",
            )
            rounded_path = self._output_dir / f"{safe_name}.rounded_lines.png"
            rounded_fig.savefig(rounded_path, dpi=160)
            if self.write_tensorboard_figures:
                summary_writer.add_figure(
                    f"CodebookEvolution/{layer_key}/rounded_lines",
                    rounded_fig,
                    global_step=step,
                    close=False,
                )
            plt.close(rounded_fig)
