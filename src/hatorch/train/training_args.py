from dataclasses import dataclass
from typing import Optional

from .utils import SaveStrategy, EvaluationStrategy, LoggingStrategy


@dataclass
class TrainingArguments:
    """
    Dataclass for holding configuration arguments related to training and evaluation.

    Attributes:
        output_dir (Optional[str]):
            Directory where the model predictions and checkpoints will be written.
            Default is None.

        overwrite_output_dir (bool):
            Whether to overwrite the content of the output directory.
            Use this to continue training if `output_dir` points to a checkpoint directory.
            Default is False.

        do_train (bool):
            Whether to run training. Default is True.

        do_eval (bool):
            Whether to run evaluation on the validation set. Default is True.

        seed (int):
            Random seed that will be set at the beginning of training for reproducibility.
            Default is 42.

        full_determinism (bool):
            If True, ensures full reproducibility at the cost of performance.
            Default is False.

        num_epochs (int):
            Total number of training epochs to perform. Default is 50.

        save_strategy (SaveStrategy):
            The checkpoint save strategy to adopt during training. Possible values are:

                - "no": No checkpoints are saved during training.
                - "epoch": Checkpoint is saved at the end of each epoch.
                - "steps": Checkpoint is saved every `save_steps`.
                - "best": Checkpoint is saved whenever a new best top1 score is achieved.

            If "epoch" or "steps" is chosen, saving will also be performed at the
            very end of training, always.
            Default is SaveStrategy.STEPS.

        save_steps (int):
            Number of update steps between two model saves when using `save_strategy="steps"`.
            Default is 500.

        amp (bool):
            Whether to use automatic mixed precision training (if supported).
            Default is False.

        eval_strategy (EvaluationStrategy):
            The evaluation strategy to adopt during training. Possible values are:

                - "no": No evaluation is performed during training.
                - "steps": Evaluation is run every `eval_steps`.
                - "epoch": Evaluation is run at the end of each epoch.

            Default is EvaluationStrategy.NO.

        eval_on_start (bool):
            Whether to run evaluation before the first training step.
            Default is False.

        eval_steps (int):
            Number of update steps between evaluations when `eval_strategy="steps"`.
            Default is 100.

        per_device_train_batch_size (int):
            Batch size to use per device during training.
            Default is 8.

        per_device_eval_batch_size (int):
            Batch size to use per device during evaluation.
            Default is 8.

        logging_strategy (LoggingStrategy):
            The logging strategy to adopt during training. Possible values are:

                - "no": No logging is performed.
                - "steps": Logs are recorded every `logging_steps`.
                - "epoch": Logs are recorded at the end of each epoch.

            Default is LoggingStrategy.EPOCH.

        logging_steps (int):
            Number of update steps between logging outputs when `logging_strategy="steps"`.
            Default is 100.
    """

    output_dir: Optional[str] = None
    do_train: bool = True
    do_eval: bool = True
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
