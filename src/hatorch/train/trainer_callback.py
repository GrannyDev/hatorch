from typing import Dict

from torch.utils.tensorboard import SummaryWriter

from hatorch.models import Model
from .trainer_state import TrainerState
from .trainer_control import TrainerControl
from .training_args import TrainingArguments


class TrainerCallback:
    def on_log(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        logs: Dict[str, float],
        summary_writer: SummaryWriter,
    ):
        pass


class LogParametersHistogramCallback(TrainerCallback):
    def on_log(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        logs: Dict[str, float],
        summary_writer: SummaryWriter,
    ):
        print("LOG")
