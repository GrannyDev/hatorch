# Credits to https://github.com/huggingface/transformers/blob/v4.53.1/src/transformers/training_args.py

import json
from dataclasses import dataclass, fields
from enum import Enum
from typing import Optional

from .utils import SaveStrategy, EvaluationStrategy, LoggingStrategy

from hatorch.utils.logger import logger


@dataclass
class TrainingArguments:
    """
    Dataclass for holding configuration arguments related to training and evaluation.

    Attributes:
        output_dir (Optional[str]):
            Directory where the model predictions and checkpoints will be written.
            Default: None.

        seed (int):
            Random seed for reproducibility.
            Default: 42.

        full_determinism (bool):
            Whether to ensure full reproducibility at the cost of performance.
            Default: False.

        num_epochs (int):
            Total number of training epochs.
            Default: 50.

        save_strategy (SaveStrategy):
            The checkpoint saving strategy. Options:
                - SaveStrategy.NO: No checkpoints are saved.
                - SaveStrategy.EPOCH: Save at end of each epoch and at end of training.
                - SaveStrategy.STEPS: Save every `save_steps` steps and at end of training.
                - SaveStrategy.BEST: Save when a new best metric is achieved.
            Default: SaveStrategy.BEST.

        save_steps (int):
            Number of update steps between checkpoint saves when using SaveStrategy.STEPS.
            Default: 500.

        amp (bool):
            Whether to use automatic mixed precision.
            Default: False.

        eval_strategy (EvaluationStrategy):
            The evaluation strategy. Options:
                - EvaluationStrategy.NO: No evaluation is performed.
                - EvaluationStrategy.STEPS: Evaluate every `eval_steps` steps.
                - EvaluationStrategy.EPOCH: Evaluate at end of every epoch.
            Default: EvaluationStrategy.EPOCH.

        eval_on_start (bool):
            Whether to run evaluation before the first training step.
            Default: False.

        eval_steps (int):
            Number of update steps between evaluations when using EvaluationStrategy.STEPS.
            Default: 100.

        per_device_train_batch_size (int):
            Training batch size per device.
            Default: 8.

        per_device_eval_batch_size (int):
            Evaluation batch size per device.
            Default: 8.

        logging_strategy (LoggingStrategy):
            TODO:
                - logging train loss/top 1/top 5/validation loss should be always on
                - logging parameters then

            The logging strategy. Options:
                - LoggingStrategy.NO: No logging is performed.
                - LoggingStrategy.STEPS: Log every `logging_steps` steps.
                - LoggingStrategy.EPOCH: Log at end of every epoch.
            Default: LoggingStrategy.EPOCH.

        logging_steps (int):
            Number of update steps between logs when using LoggingStrategy.STEPS.
            Default: 100.

        tqdm_steps (int):
            Number of steps between tqdm progress bar updates.
            Default: 300.

        log_parameters (bool):
            Log parameters using TensorBoard
            Default: False
    """

    output_dir: Optional[str] = None
    overwrite_output_dir: bool = True
    seed: int = 42
    full_determinism: bool = False
    num_epochs: int = 50
    save_strategy: SaveStrategy = SaveStrategy.BEST
    save_steps: int = 500
    amp: bool = False
    eval_strategy: EvaluationStrategy = EvaluationStrategy.EPOCH
    eval_on_start: bool = False
    eval_steps: int = 100
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    logging_strategy: LoggingStrategy = LoggingStrategy.EPOCH
    logging_steps: int = 100
    tqdm_steps: int = 300
    log_parameters: bool = False

    def __post_init__(self):
        if self.output_dir is None:
            self.output_dir = "trainer_output"
            logger.info(
                "No output directory specified, defaulting to 'trainer_output'. "
                "To change this behavior, specify --output_dir when creating TrainingArguments."
            )

    def to_dict(self):
        """
        Serializes this instance.

        Replace `Enum` by their values (for JSON serialization support).
        """
        # filter out fields that are defined as field(init=False)
        d = {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.init
        }

        for k, v in d.items():
            if isinstance(v, Enum):
                d[k] = v.value

        return d

    def to_json_string(self):
        """
        Serializes this instance to a JSON string.
        """
        return json.dumps(self.to_dict(), indent=2)
