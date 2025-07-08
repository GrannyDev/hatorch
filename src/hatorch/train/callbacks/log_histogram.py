from typing import Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter

from hatorch.models import Model
from hatorch.train.trainer_state import TrainerState
from hatorch.train.trainer_control import TrainerControl
from hatorch.train.training_args import TrainingArguments
from hatorch.train.utils import LoggingStrategy

from .trainer_callback import TrainerCallback


class LogParametersHistogramCallback(TrainerCallback):
    def _save_histogram(
        self,
        model: Model,
        summary_writer: SummaryWriter,
        step: int,
    ):
        for layer_name, layer in model.model.named_modules():
            layer_name = layer_name.replace(".", "/")
            # TODO: Refactor
            if hasattr(layer, "qweight") and layer.Qw is not None:
                qweight = layer.qweight()
                self._save_quantized_params(
                    summary_writer,
                    layer_name + "/qweight",
                    qweight,
                    step,
                )
            elif hasattr(layer, "weight"):
                weight = layer.weight.detach().cpu().numpy()
                summary_writer.add_histogram(
                    layer_name + "/weight",
                    weight,
                    global_step=step,
                )

            if hasattr(layer, "qbias") and layer.Qb is not None:
                qbias = layer.qbias()
                self._save_quantized_params(
                    summary_writer,
                    layer_name + "/qbias",
                    qbias,
                    step,
                )
            elif hasattr(layer, "bias") and layer.bias is not None:
                bias = layer.bias.detach().cpu().numpy()
                summary_writer.add_histogram(
                    layer_name + "/bias",
                    bias,
                    global_step=step,
                )

    def _save_quantized_params(
        self,
        summary_writer: SummaryWriter,
        tag: str,
        qparam: Tensor,
        step: int,
    ):
        w = qparam.detach().cpu().numpy().ravel()
        # get the unique values *and* how many times each occurs
        levels, counts = np.unique(w, return_counts=True)

        # minimum gap
        min_gap = np.min(levels[1:] - levels[:-1])

        # Plot manually
        fig, ax = plt.subplots()
        ax.bar(levels, counts, width=min_gap / 2)
        ax.set_xlabel("Quantized Value")
        ax.set_ylabel("Count")

        # Add to tensorboard
        summary_writer.add_figure(tag, fig, global_step=step)
        plt.close(fig)

    def on_log(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
        # Specific to `on_log`:
        logs: Dict[str, float],
        summary_writer: SummaryWriter,
    ):
        step = 0
        if args.logging_strategy == LoggingStrategy.STEPS:
            step = state.global_step
        elif args.logging_strategy == LoggingStrategy.EPOCH:
            step = state.epoch

        print("SAVE HISTOGRAM")
        self._save_histogram(model, summary_writer, step)
