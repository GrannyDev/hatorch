# The class Trainer is simplified from:
# https://github.com/huggingface/transformers/blob/main/src/transformers/trainer.py


from hatorch.models import Model
from hatorch.utils.logger import logger

from .training_args import TrainingArguments
from .utils import *

import json
import csv
import datetime
from typing import Callable, Optional
from tqdm import tqdm


class Trainer:
    """
    A "step" (also called "training step" or "optimization step") is a single forward pass + backward pass through the model.
    """

    TRAIN_ARGS_FILENAME = "training_args.json"
    EVAL_LOG_FILENAME = "eval_log.csv"
    TRAIN_LOG_FILENAME = "train_log.csv"

    def __init__(
        self,
        model: Model,
        device: torch.device,
        train_loader,
        valid_loader,
        optimizer: torch.optim.Optimizer,
        compute_loss_func: Optional[Callable],
        args: TrainingArguments = None,
        # compute_metrics: Optional[Callable[[EvalPrediction], dict]] = None,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler = None,
    ):
        if args is None:
            logger.info(f"No `TrainingArguments`. Using default")
            args = TrainingArguments()

        self.model = model
        self.device = device
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.optimizer = optimizer
        self.compute_loss_func = compute_loss_func
        self.args = args
        # self.compute_metrics = compute_metrics
        self.lr_scheduler = lr_scheduler

        # Output dir
        if self.args.output_dir is None:
            model_name = self.model.name
            current_time = datetime.datetime.now()
            # Format current time to HH:MM_DD-MM-YYYY
            current_time_str = current_time.strftime("%H:%M_%d-%m-%y")
            self.args.output_dir = f"{model_name}_{current_time_str}"

        # Seed
        if self.args.full_determinism:
            enable_full_determinism(self.args.seed)
        else:
            set_seed(self.args.seed)

    def prepare_output_dir(self):
        if os.path.exists(self.args.output_dir):
            logger.warn(f"Output directory {self.args.output_dir} already exists")
            # TODO: Handle overwrite logic
        else:
            logger.info(f"Creating output directory {self.args.output_dir}")
            os.makedirs(self.args.output_dir, exist_ok=False)

    def save_training_args(self):
        training_args_save_path = os.path.join(
            self.args.output_dir, self.TRAIN_ARGS_FILENAME
        )
        args_dict = dataclass_to_dict_with_enum(self.args)
        with open(training_args_save_path, "w") as f:
            json.dump(args_dict, f, indent=4)

    def save_logging(self, filename, logs):
        # Save logging
        logs_save_path = os.path.join(self.args.output_dir, filename)
        with open(logs_save_path, "w") as f:
            writer = csv.writer(f)
            writer.writerow(["n", "loss"])
            for item in logs:
                n = f"{item[0]}"
                loss = f"{item[1]:.4f}"
                writer.writerow([n, loss])

    def train(
        self,
        resume_from_checkpoint: Optional[str] = None,
        **kwargs,
    ):
        args = self.args

        self.prepare_output_dir()
        self.save_training_args()

        global_step = 0
        best_vloss = 1_000_000.0

        # TODO: use SummaryWriter() (tensorboard)
        # TODO: Only saving loss (tensorboard)
        eval_logging = []
        train_logging = []

        # TODO: Save optimzer, lr_scheduler from Trainer

        if args.eval_on_start and args.do_eval:
            avg_vloss = self.evaluate()
            eval_logging += [[0, avg_vloss]]

        self.model.model.train(True)
        for epoch in range(args.num_epochs):
            epoch_loss = 0.0
            progress_bar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{args.num_epochs} | Step {global_step} | Loss 0.0000",
            )

            for step, (images, labels) in enumerate(progress_bar):
                inputs, labs = images.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model.model(inputs)
                loss = self.compute_loss_func(outputs, labs)
                loss.backward()
                self.optimizer.step()
                if self.lr_scheduler:
                    self.lr_scheduler.step()

                step_loss = loss.item()
                epoch_loss += step_loss
                global_step += 1

                # TQDM Description
                if global_step % args.tqdm_steps == 0:
                    progress_bar.set_description(
                        f"Epoch {epoch + 1}/{args.num_epochs} | Step {global_step} | Loss {step_loss:.4f}"
                    )

                # Evaluation (steps)
                if (
                    args.eval_strategy == EvaluationStrategy.STEPS
                    and global_step % args.eval_steps == 0
                ):
                    avg_vloss = self.evaluate()
                    eval_logging += [[global_step, avg_vloss]]
                    self.model.model.train(True)

                # Checkpoint Saving (steps)
                if (
                    args.save_strategy == SaveStrategy.STEPS
                    and global_step % args.save_steps == 0
                ):
                    self.save_checkpoint(global_step)

                # Logging (steps)
                if (
                    args.logging_strategy == LoggingStrategy.STEPS
                    and global_step % args.logging_steps == 0
                ):
                    train_logging += [[global_step, step_loss]]

            # Epoch-level logging (epoch)
            if args.logging_strategy == LoggingStrategy.EPOCH:
                avg_epoch_loss = epoch_loss / len(self.train_loader)
                train_logging += [[epoch + 1, avg_epoch_loss]]

            # Epoch-level evaluation (epoch)
            if args.eval_strategy == EvaluationStrategy.EPOCH and args.do_eval:
                avg_vloss = self.evaluate()
                eval_logging += [[epoch + 1, avg_vloss]]
                self.model.model.train(True)

            # Epoch-level checkpoint saving
            if args.save_strategy == SaveStrategy.EPOCH:
                self.save_checkpoint(epoch + 1)
            elif args.save_strategy == SaveStrategy.BEST:
                if not (
                    args.eval_strategy == EvaluationStrategy.EPOCH and args.do_eval
                ):
                    avg_vloss = self.evaluate()
                    eval_logging += [[epoch + 1, avg_vloss]]
                    self.model.model.train(True)

                if avg_vloss < best_vloss:
                    self.save_checkpoint(epoch + 1)
                    best_vloss = avg_vloss

        # Finish training
        self.model.model.train(False)

        # Final evaluation
        if args.do_eval:
            avg_vloss = self.evaluate()
            eval_logging += [[epoch + 1, avg_vloss]]

        # Save logging
        self.save_logging(self.TRAIN_LOG_FILENAME, train_logging)
        self.save_logging(self.EVAL_LOG_FILENAME, eval_logging)

    def evaluate(self):
        self.model.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for images, labels in self.valid_loader:
                inputs, labs = images.to(self.device), labels.to(self.device)
                outputs = self.model.model(inputs)
                loss = self.compute_loss_func(outputs, labs)
                total_loss += loss.item()

        avg_vloss = total_loss / len(self.valid_loader)
        logger.info(f"Eval loss: {avg_vloss:.4f}")
        return avg_vloss

    def save_checkpoint(self, step):
        ckpt_name = f"checkpoint-{step}.pt"
        ckpt_path = os.path.join(self.args.output_dir, ckpt_name)
        logger.info(f"Saving checkpoint to {ckpt_path}")
        torch.save(self.model.model.state_dict(), ckpt_path)
