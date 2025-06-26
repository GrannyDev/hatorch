# The class Trainer is simplified from:
# https://github.com/huggingface/transformers/blob/main/src/transformers/trainer.py
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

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
            self._init_args_output_dir()

        # Seed
        if self.args.full_determinism:
            enable_full_determinism(self.args.seed)
        else:
            set_seed(self.args.seed)

    def _init_args_output_dir(self):
        model_name = self.model.name
        current_time = datetime.datetime.now()
        # Format current time to HH:MM_DD-MM-YYYY
        current_time_str = current_time.strftime("%H:%M_%d-%m-%y")
        self.args.output_dir = f"{model_name}_{current_time_str}"

    def _create_output_dir(self):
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

    def train(
        self,
        resume_from_checkpoint: Optional[str] = None,
        **kwargs,
    ):
        args = self.args

        self._create_output_dir()
        self.save_training_args()
        self.save_optimizer()

        if self.lr_scheduler is not None:
            self.save_lr_scheduler()

        global_step = 0
        best_vloss = float("+inf")

        # Setup loggers
        summary_writer = SummaryWriter(log_dir=args.output_dir)

        if args.eval_on_start:
            avg_vloss, top1_acc, top5_acc = self.evaluate()
            summary_writer.add_scalar("Evaluation/Top1", top1_acc, 0)
            summary_writer.add_scalar("Evaluation/Top5", top5_acc, 0)
            summary_writer.add_scalar("Evaluation/Loss", avg_vloss, 0)

        self.model.model.train(True)

        if args.amp:
            logger.info("Using Automatic Mixed Precision (AMP)")
        scaler = torch.GradScaler(device=self.device, enabled=args.amp)

        for epoch in range(1, args.num_epochs + 1):
            global_step, avg_epoch_loss = self.train_one_epoch(
                epoch, global_step, scaler, summary_writer
            )

            # TODO: Refactor .EPOCH below
            # Epoch-level logging (epoch)
            if args.logging_strategy == LoggingStrategy.EPOCH:
                summary_writer.add_scalar("Training/Loss", avg_epoch_loss, epoch)
                self.save_histogram(summary_writer, epoch)

            # Epoch-level evaluation (epoch)
            if args.do_eval and args.eval_strategy == EvaluationStrategy.EPOCH:
                avg_vloss, top1_acc, top5_acc = self.evaluate()
                summary_writer.add_scalar("Evaluation/Top1", top1_acc, epoch)
                summary_writer.add_scalar("Evaluation/Top5", top5_acc, epoch)
                summary_writer.add_scalar("Evaluation/Loss", avg_vloss, epoch)

                self.model.model.train(True)

            # Epoch-level checkpoint saving
            if args.save_strategy == SaveStrategy.EPOCH:
                self.save_checkpoint(epoch)
            elif args.save_strategy == SaveStrategy.BEST:
                if not (
                    args.eval_strategy == EvaluationStrategy.EPOCH and args.do_eval
                ):
                    avg_vloss, top1_acc, top5_acc = self.evaluate()
                    summary_writer.add_scalar("Evaluation/Top1", top1_acc, epoch)
                    summary_writer.add_scalar("Evaluation/Top5", top5_acc, epoch)
                    summary_writer.add_scalar("Evaluation/Loss", avg_vloss, epoch)
                    self.model.model.train(True)

                if avg_vloss < best_vloss:
                    self.save_checkpoint(epoch)
                    best_vloss = avg_vloss

        # Finish training
        self.model.model.train(False)

        # Final evaluation
        if args.do_eval and not args.eval_strategy == EvaluationStrategy.EPOCH:
            avg_vloss, top1_acc, top5_acc = self.evaluate()
            summary_writer.add_scalar("Evaluation/Top1", top1_acc, epoch)
            summary_writer.add_scalar("Evaluation/Top5", top5_acc, epoch)
            summary_writer.add_scalar("Evaluation/Loss", avg_vloss, epoch)

    def train_one_epoch(
        self, epoch: int, global_step: int, scaler, summary_writer: SummaryWriter
    ):
        args = self.args
        epoch_loss = 0.0
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}/{args.num_epochs} | Step {global_step}",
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

            step_loss = loss.item()
            epoch_loss += step_loss
            global_step += 1

            # TQDM Description
            if global_step % args.tqdm_steps == 0:
                progress_bar.set_description(
                    f"Epoch {epoch}/{args.num_epochs} | Step {global_step} | Loss {step_loss:.4f}"
                )

            # TODO: Refactor .STEPS below
            # Evaluation (steps)
            if (
                args.eval_strategy == EvaluationStrategy.STEPS
                and global_step % args.eval_steps == 0
            ):
                avg_vloss, top1_acc, top5_acc = self.evaluate()
                summary_writer.add_scalar("Evaluation/Top1", top1_acc, global_step)
                summary_writer.add_scalar("Evaluation/Top5", top5_acc, global_step)
                summary_writer.add_scalar("Evaluation/Loss", avg_vloss, global_step)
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
                summary_writer.add_scalar("Training/Loss", avg_epoch_loss, global_step)
                self.save_histogram(summary_writer, global_step)

        if self.lr_scheduler:
            self.lr_scheduler.step()

        avg_epoch_loss = epoch_loss / len(self.train_loader)
        return global_step, avg_epoch_loss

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

        logger.info(
            f"Avg-vloss: {avg_vloss:.4f} | Top-1: {top1_accuracy:.2f}% | Top-5: {top5_accuracy:.2f}%"
        )
        return avg_vloss, top1_accuracy, top5_accuracy

    def save_checkpoint(self, step):
        ckpt_name = f"checkpoint-{step}.pt"
        ckpt_path = os.path.join(self.args.output_dir, ckpt_name)
        logger.info(f"Saving checkpoint to {ckpt_path}")
        torch.save(self.model.model.state_dict(), ckpt_path)

    def save_histogram(self, summary_writer, step: int):
        if self.args.log_parameters:
            for layer_name, layer in self.model.model.named_modules():
                layer_name = layer_name.replace(".", "/")
                # TODO: Refactor
                if hasattr(layer, "qweight") and layer.Qw is not None:
                    qweight = layer.qweight()
                    self._save_quantized_params(
                        layer_name + "/qweight",
                        qweight,
                        summary_writer,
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
                        layer_name + "/qbias",
                        qbias,
                        summary_writer,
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
        self, tag: str, qparam, summary_writer: SummaryWriter, step: int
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
