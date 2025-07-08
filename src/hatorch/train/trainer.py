# The class Trainer is simplified from:
# https://github.com/huggingface/transformers/blob/main/src/transformers/trainer.py

import json
import os
from typing import Optional, Callable, List
import shutil

import torch
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LRScheduler
from tqdm import tqdm

from hatorch.models import Model
from hatorch.utils.logger import logger

from .trainer_state import TrainerState
from .trainer_control import TrainerControl
from .training_args import TrainingArguments
from .callbacks import (
    TrainerCallback,
    LogParametersHistogramCallback,
)
from .utils import (
    enable_full_determinism,
    set_seed,
    EvaluationStrategy,
    SaveStrategy,
    LoggingStrategy,
)

DEFAULT_CALLBACKS = []


class Trainer:
    OPTIMIZER_PARAM_FILENAME = "optimizer_param.json"
    LR_SCHEDULER_PARAM_FILENAME = "lr_scheduler_param.json"
    TRAIN_ARGS_FILENAME = "training_args.json"

    def __init__(
        self,
        model: Model,
        device: torch.device,
        train_loader,
        valid_loader,
        optimizer: torch.optim.Optimizer,
        compute_loss_func: Optional[Callable],
        args: TrainingArguments = None,
        lr_scheduler: Optional[LRScheduler] = None,
        callbacks: Optional[List[TrainerCallback]] = None,
    ):
        if args is None:
            logger.info("No `TrainingArguments`. Using default")
            args = TrainingArguments()

        self.model = model
        self.device = device
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.optimizer = optimizer
        self.compute_loss_func = compute_loss_func
        self.args = args
        self.lr_scheduler = lr_scheduler

        if callbacks is None:
            self.callbacks = DEFAULT_CALLBACKS
        else:
            self.callbacks = DEFAULT_CALLBACKS + callbacks

        self.state = TrainerState()
        self.control = TrainerControl()

        # Create output directory before `SummaryWriter` init
        self._create_output_dir()

        # Setup loggers
        self.summary_writer = SummaryWriter(self.args.output_dir)

        # Seed
        if self.args.full_determinism:
            enable_full_determinism(self.args.seed)
        else:
            set_seed(self.args.seed)

        # Callback "on_init_end"
        self._call_callbacks("on_init_end")

    def _create_output_dir(self):
        args = self.args
        if os.path.isdir(args.output_dir):
            logger.info("Output directory '%s' already exists.", args.output_dir)

            # Overwriting logic
            if args.overwrite_output_dir:
                logger.warning("Overwriting output directory '%s'.", args.output_dir)
                shutil.rmtree(args.output_dir)
                os.makedirs(args.output_dir, exist_ok=False)
            else:
                error_msg = (
                    f"Output directory '{args.output_dir}' already exists and "
                    f"`overwrite_output_dir` is False."
                )
                logger.error(error_msg)
                raise FileExistsError(error_msg)
        else:
            logger.info("Creating output directory '%s'.", args.output_dir)
            os.makedirs(args.output_dir, exist_ok=False)

    def save_training_args(self):
        training_args_save_path = os.path.join(
            self.args.output_dir, self.TRAIN_ARGS_FILENAME
        )
        with open(training_args_save_path, "w") as f:
            f.write(self.args.to_json_string())

    # save optimizer state dict as text file and checkpoint file
    def save_optimizer(self):
        optimizer_save_path = os.path.join(
            self.args.output_dir, self.OPTIMIZER_PARAM_FILENAME
        )
        optimizer_state_dict = self.optimizer.state_dict()
        optimizer_param = {
            "optimizer_name": self.optimizer.__class__.__name__,
            "param_groups": optimizer_state_dict["param_groups"],
        }
        with open(optimizer_save_path, "w") as f:
            json.dump(optimizer_param, f, indent=4)

    def save_lr_scheduler(self):
        lr_scheduler_save_path = os.path.join(
            self.args.output_dir, self.LR_SCHEDULER_PARAM_FILENAME
        )
        lr_scheduler_state_dict = self.lr_scheduler.state_dict()
        lr_scheduler_dict = {
            "name": self.lr_scheduler.__class__.__name__,
            "state_dict": lr_scheduler_state_dict,
        }
        with open(lr_scheduler_save_path, "w") as f:
            json.dump(lr_scheduler_dict, f, indent=4)

    def _call_callbacks(self, event_name: str, **kwargs):
        for cb in self.callbacks:
            getattr(cb, event_name)(
                self.model,
                self.state,
                self.control,
                self.args,
                self.optimizer,
                self.lr_scheduler,
                **kwargs,
            )

    def _log(self, step: int, metrics: dict[str, float]):
        for key, value in metrics.items():
            self.summary_writer.add_scalar(key, value, step)

        # Historic
        self.state.log_history.append(metrics.copy())
        # Callback
        self._call_callbacks("on_log", logs=metrics, summary_writer=self.summary_writer)

    def train(
        self,
        resume_from_checkpoint: Optional[str] = None,
        **kwargs,
    ):
        args = self.args

        # Reset training de TrainerControl
        self.control.new_training()

        # Reset training de TrainerState
        self.state.epoch = 0
        self.state.global_step = 0

        # Reset metrics
        metrics = {}

        # AMP Initialization
        if args.amp:
            logger.info("Using Automatic Mixed Precision (AMP)")
        scaler = torch.GradScaler(device=self.device, enabled=args.amp)

        self._call_callbacks("on_train_begin")

        # TODO: in "on_train_begin"
        self.save_training_args()
        self.save_optimizer()
        if self.lr_scheduler is not None:
            self.save_lr_scheduler()

        if args.eval_on_start:
            avg_vloss, top1_acc, top5_acc = self.evaluate()
            metrics["Evaluation/Loss"] = avg_vloss
            metrics["Evaluation/Top1"] = top1_acc
            metrics["Evaluation/Top5"] = top5_acc
            self._log(self.state.epoch, summary_writer, metrics)

        for epoch in range(1, args.num_epochs + 1):
            # Reset epoch de TrainerControl
            self.control.new_epoch()

            self.state.epoch += 1

            avg_epoch_loss = self._train_one_epoch(scaler)
            metrics["Training/Loss"] = avg_epoch_loss

            # TrainerControl flags : Epoch logic
            ## evaluation
            self.control.should_evaluate = (
                args.eval_strategy == EvaluationStrategy.EPOCH
            )
            ## save
            self.control.should_save = args.save_strategy == SaveStrategy.EPOCH
            ## log
            self.control.should_log = args.logging_strategy == LoggingStrategy.EPOCH

            if self.control.should_evaluate:
                avg_vloss, top1_acc, top5_acc = self.evaluate()
                # Save validation metrics for current epoch
                metrics["Evaluation/Loss"] = avg_vloss
                metrics["Evaluation/Top1"] = top1_acc
                metrics["Evaluation/Top5"] = top5_acc

                if self.state.best_metric is None or avg_vloss < self.state.best_metric:
                    self.state.best_metric = avg_vloss
                    self.state.best_global_step = self.state.global_step
                    self.control.should_save |= args.save_strategy == SaveStrategy.BEST

            if self.control.should_log:
                self._log(self.state.epoch, summary_writer, metrics)

            if self.control.should_save:
                self._save_checkpoint(epoch)

        # TODO: Final evaluation

    def _train_one_epoch(self, scaler: torch.GradScaler):
        args = self.args
        epoch_loss = 0.0
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.state.epoch}/{args.num_epochs}",
            unit="batch",
            dynamic_ncols=True,
            colour="cyan",
        )
        progress_bar.set_postfix(step=self.state.global_step, loss=f"{0:.4f}")

        self.model.model.train(True)

        # metrics for current step
        metrics = {}
        for input, target in progress_bar:
            # Reset step of TrainerControl
            self.control.new_step()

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

            step_loss = loss.item()
            epoch_loss += step_loss

            # Save training metrics for current step
            metrics["Training/Loss"] = step_loss

            # TrainerControl flags
            ## evaluation
            self.control.should_evaluate = (
                args.eval_strategy == EvaluationStrategy.STEPS
                and self.state.global_step % args.eval_steps == 0
            )
            ## save
            self.control.should_save = (
                args.save_strategy == SaveStrategy.STEPS
                and self.state.global_step % args.save_steps == 0
            )
            ## log
            self.control.should_log = (
                args.logging_strategy == LoggingStrategy.STEPS
                and self.state.global_step % args.logging_steps == 0
            )

            # TQDM Description
            if self.state.global_step % args.tqdm_steps == 0:
                progress_bar.set_description(
                    f"Epoch {self.state.epoch}/{args.num_epochs}"
                )
                progress_bar.set_postfix(
                    step=self.state.global_step, loss=f"{step_loss:.4f}"
                )

            if self.control.should_evaluate:
                avg_vloss, top1_acc, top5_acc = self.evaluate()
                self.model.model.train(True)
                # Save validation metrics for current step
                metrics["Evaluation/Loss"] = avg_vloss
                metrics["Evaluation/Top1"] = top1_acc
                metrics["Evaluation/Top5"] = top5_acc
                # TODO: Duplicated in train()
                if self.state.best_metric is None or avg_vloss < self.state.best_metric:
                    self.state.best_metric = avg_vloss
                    self.state.best_global_step = self.state.global_step
                    self.control.should_save |= args.save_strategy == SaveStrategy.BEST

            if self.control.should_save:
                self._save_checkpoint(self.state.global_step)

            if self.control.should_log:
                self._log(self.state.global_step, metrics)

            self.state.global_step += 1

        if self.lr_scheduler:
            self.lr_scheduler.step()

        avg_epoch_loss = epoch_loss / len(self.train_loader)

        self.model.model.eval()

        return avg_epoch_loss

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

                batch_size, num_classes = output.shape
                # Top-1
                _, top1_prediction = torch.max(output, dim=1)
                top1_correct += (top1_prediction == target).sum().item()

                # Top-5
                # Top-k : min entre 5 et num_classes
                k = min(5, num_classes)
                _, topk_prediction = output.topk(k=k, dim=1, largest=True, sorted=True)
                top5_correct += (
                    topk_prediction.eq(target.view(-1, 1))
                    .sum(dim=1)
                    .clamp(max=1)
                    .sum()
                    .item()
                )

                # # outputs.topk(k=5) returns a tuple (values, indices)
                # _, top5_prediction = output.topk(k=5, dim=1, largest=True, sorted=True)
                # # Check if the correct label is among the top 5 predictions for each sample
                # top5_correct += (
                #     (
                #         top5_prediction.eq(
                #             target.view(-1, 1).expand_as(top5_prediction)
                #         ).sum(dim=1)
                #         > 0
                #     )
                #     .sum()
                #     .item()
                # )

                # Loss
                loss = self.compute_loss_func(output, target)
                total_loss += loss.item()

                # Total samples
                total += batch_size

        top1_accuracy = 100 * top1_correct / total
        top5_accuracy = 100 * top5_correct / total
        avg_vloss = total_loss / len(self.valid_loader)

        logger.info(
            "Eval (E%d|S%d) - Loss: %.4f | Top-1: %.2f%% | Top-5: %.2f%%",
            self.state.epoch,
            self.state.global_step,
            avg_vloss,
            top1_accuracy,
            top5_accuracy,
        )
        return avg_vloss, top1_accuracy, top5_accuracy

    def _save_checkpoint(self, step):
        ckpt_name = f"checkpoint-{step}.pt"
        ckpt_path = os.path.join(self.args.output_dir, ckpt_name)
        logger.info("Saving checkpoint to '%s'.", ckpt_path)
        torch.save(self.model.model.state_dict(), ckpt_path)
