from typing import Dict

from .trainer_state import TrainerState
from .trainer_control import TrainerControl


class TrainerCallback:
    def on_train_begin(self, state: TrainerState, control: TrainerControl):
        pass

    def on_epoch_begin(self, state: TrainerState, control: TrainerControl):
        pass

    def on_step_end(self, state: TrainerState, control: TrainerControl):
        pass

    def on_epoch_end(self, state: TrainerState, control: TrainerControl):
        pass

    def on_evaluate(
        self, state: TrainerState, control: TrainerControl, metrics: Dict[str, float]
    ):
        pass

    def on_log(
        self, state: TrainerState, control: TrainerControl, logs: Dict[str, float]
    ):
        pass

    def on_train_end(self, state: TrainerState, control: TrainerControl):
        pass
