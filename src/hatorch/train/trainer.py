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
    EVAL_LOSS_LOG_FILENAME = "eval_loss_log.csv"
    EVAL_TOP1_LOG_FILENAME = "eval_top1_log.csv"
    EVAL_TOP5_LOG_FILENAME = "eval_top5_log.csv"
    TRAIN_LOSS_LOG_FILENAME = "train_loss_log.csv"

    def __init__(
        self,
        model: Model,
        device: torch.device,
        train_loader,
        valid_loader,
        optimizer: torch.optim.Optimizer,
        compute_loss_func: Optional[Callable],
        args: TrainingArguments = None,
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

    def save_logging(self, filename, logs, header):
        # Save logging
        logs_save_path = os.path.join(self.args.output_dir, filename)
        with open(logs_save_path, "w") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for item in logs:
                row = []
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
        eval_loss_logging = []
        eval_top1_logging = []
        eval_top5logging = []
        train_loss_logging = []

        # TODO: Save optimzer, lr_scheduler from Trainer

        if args.eval_on_start and args.do_eval:
            avg_vloss, top1_acc, top5_acc = self.evaluate()
            eval_loss_logging += [[global_step, avg_vloss]]
            eval_top1_logging += [[global_step, top1_acc]]
            eval_top5logging += [[global_step, top5_acc]]

        self.model.model.train(True)

        if args.amp:
            logger.info("Using Automatic Mixed Precision")
        scaler = torch.GradScaler(device=self.device, enabled=args.amp)

        for epoch in range(args.num_epochs):
            epoch_loss = 0.0
            progress_bar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{args.num_epochs} | Step {global_step} | Loss 0.0000",
            )

            for step, (input, target) in enumerate(progress_bar):
                self.optimizer.zero_grad()

                # Enables autocasting for the forward pass (model + loss)
                with torch.autocast(device_type=self.device, enabled=args.amp):
                    input = input.to(self.device)
                    target = target.to(self.device)
                    output = self.model.model(input)
                    loss = self.compute_loss_func(output, target)

                # Exits the context manager before backward()
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()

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

                # TODO: Refactor .STEPS below
                # Evaluation (steps)
                if (
                    args.eval_strategy == EvaluationStrategy.STEPS
                    and global_step % args.eval_steps == 0
                ):
                    avg_vloss, top1_acc, top5_acc = self.evaluate()
                    eval_loss_logging += [[global_step, avg_vloss]]
                    eval_top1_logging += [[global_step, top1_acc]]
                    eval_top5logging += [[global_step, top5_acc]]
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
                    train_loss_logging += [[global_step, step_loss]]

            # TODO: Refactor .EPOCH below
            # Epoch-level logging (epoch)
            if args.logging_strategy == LoggingStrategy.EPOCH:
                avg_epoch_loss = epoch_loss / len(self.train_loader)
                train_loss_logging += [[epoch + 1, avg_epoch_loss]]

            # Epoch-level evaluation (epoch)
            if args.eval_strategy == EvaluationStrategy.EPOCH and args.do_eval:
                avg_vloss, top1_acc, top5_acc = self.evaluate()
                eval_loss_logging += [[epoch + 1, avg_vloss]]
                eval_top1_logging += [[epoch + 1, top1_acc]]
                eval_top5logging += [[epoch + 1, top5_acc]]
                self.model.model.train(True)

            # Epoch-level checkpoint saving
            if args.save_strategy == SaveStrategy.EPOCH:
                self.save_checkpoint(epoch + 1)
            elif args.save_strategy == SaveStrategy.BEST:
                if not (
                    args.eval_strategy == EvaluationStrategy.EPOCH and args.do_eval
                ):
                    avg_vloss, top1_acc, top5_acc = self.evaluate()
                    eval_loss_logging += [[epoch + 1, avg_vloss]]
                    eval_top1_logging += [[epoch + 1, top1_acc]]
                    eval_top5logging += [[epoch + 1, top5_acc]]
                    self.model.model.train(True)

                if avg_vloss < best_vloss:
                    self.save_checkpoint(epoch + 1)
                    best_vloss = avg_vloss

        # Finish training
        self.model.model.train(False)

        # Final evaluation
        if args.do_eval:
            avg_vloss, top1_acc, top5_acc = self.evaluate()
            eval_loss_logging += [[epoch + 1, avg_vloss]]
            eval_top1_logging += [[epoch + 1, top1_acc]]
            eval_top5logging += [[epoch + 1, top5_acc]]

        # Save logging
        # TODO: ugly
        if not args.logging_strategy.NO:
            self.save_logging(
                self.TRAIN_LOSS_LOG_FILENAME, train_loss_logging, ["n", "loss"]
            )
            self.save_logging(
                self.EVAL_LOSS_LOG_FILENAME, eval_loss_logging, ["n", "loss"]
            )
            self.save_logging(
                self.EVAL_TOP1_LOG_FILENAME, eval_top1_logging, ["n", "top1"]
            )
            self.save_logging(
                self.EVAL_TOP5_LOG_FILENAME, eval_top5logging, ["n", "top5"]
            )

    def evaluate(self):
        self.model.model.eval()
        total_loss = 0.0
        top1_correct = 0
        top5_correct = 0
        total = 0
        with torch.inference_mode():
            for input, target in self.valid_loader:
                # Enables autocasting for the forward pass (model + loss)
                with torch.autocast(device_type=self.device, enabled=self.args.amp):
                    input = input.to(self.device)
                    target = target.to(self.device)
                    output = self.model.model(input)

                # Top-1
                _, top1_prediction = torch.max(output, dim=1)
                top1_correct += (top1_prediction == target).sum().item()

                # Top-5
                # outputs.topk(k=5) returns a tuple (values, indices)
                _, top5_prediction = output.topk(k=5, dim=1, largest=True, sorted=True)
                # Check if the correct label is among the top 5 predictions for each sample
                top5_correct += (
                    (
                        top5_prediction.eq(
                            target.view(-1, 1).expand_as(top5_prediction)
                        ).sum(dim=1)
                        > 0
                    )
                    .sum()
                    .item()
                )

                # Loss
                loss = self.compute_loss_func(output, target)
                total_loss += loss.item()

                # Total
                total += target.size(0)

        top1_accuracy = 100 * top1_correct / total
        top5_accuracy = 100 * top5_correct / total
        avg_vloss = total_loss / len(self.valid_loader)

        logger.info(f"Top-1: {top1_accuracy:.2f}% | Top-5: {top5_accuracy:.2f}%")
        # logger.info(f"Eval loss: {avg_vloss:.4f}")
        return avg_vloss, top1_accuracy, top5_accuracy

    def save_checkpoint(self, step):
        ckpt_name = f"checkpoint-{step}.pt"
        ckpt_path = os.path.join(self.args.output_dir, ckpt_name)
        logger.info(f"Saving checkpoint to {ckpt_path}")
        torch.save(self.model.model.state_dict(), ckpt_path)
