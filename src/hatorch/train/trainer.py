# The class Trainer is simplified from:
# https://github.com/huggingface/transformers/blob/main/src/transformers/trainer.py


from hatorch.models import Model
from hatorch.utils.logger import logger

from .training_args import TrainingArguments
from .utils import *

import json
from typing import Callable, Optional
from tqdm import tqdm


class Trainer:
    """
    A "step" (also called "training step" or "optimization step") is a single forward pass + backward pass through the model.
    """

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

        # Seed
        if self.args.full_determinism:
            enable_full_determinism(self.args.seed)
        else:
            set_seed(self.args.seed)

    def save_training_args(self):
        train_args_filename = "training_args.json"
        # Save training args
        training_args_save_path = os.path.join(
            self.args.output_dir, train_args_filename
        )
        args_dict = dataclass_to_dict_with_enum(self.args)
        with open(training_args_save_path, "w") as f:
            json.dump(args_dict, f, indent=4)

    def train(
        self,
        resume_from_checkpoint: Optional[str] = None,
        **kwargs,
    ):
        args = self.args

        # Prepare output_dir
        if os.path.exists(args.output_dir):
            logger.warn(f"Output directory {args.output_dir} already exists")
            # TODO: Handle overwrite logic
        else:
            logger.info(f"Creating output directory {args.output_dir}")
            os.makedirs(args.output_dir, exist_ok=False)

        self.save_training_args()

        global_step = 0

        # TODO: Save optimzer, lr_scheduler from Trainer

        if args.eval_on_start and args.do_eval:
            # TODO: evaluate
            # TODO: log ?
            pass

        self.model.model.train(True)
        for epoch in range(args.num_epochs):
            epoch_loss = 0.0
            progress_bar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{args.num_epochs}",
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

                # Logging
                if (
                    args.logging_strategy.value == "steps"
                    and global_step % args.logging_steps == 0
                ):
                    logger.info(f"Step {global_step}: loss = {step_loss:.4f}")

                # Evaluation
                if (
                    args.eval_strategy.value == "steps"
                    and global_step % args.eval_steps == 0
                ):
                    self.evaluate(step=global_step)

                # Checkpoint Saving
                if (
                    args.save_strategy.value == "steps"
                    and global_step % args.save_steps == 0
                ):
                    self.save_checkpoint(global_step)

                # TQDM Description
                if global_step % args.tqdm_steps == 0:
                    progress_bar.set_description(
                        f"Epoch {epoch + 1}/{args.num_epochs} | Step {global_step} | Loss {step_loss:.4f}"
                    )

            # Epoch-level logging
            if args.logging_strategy.value == "epoch":
                avg_epoch_loss = epoch_loss / len(self.train_loader)
                logger.info(
                    f"Epoch {epoch + 1} completed. Average Loss: {avg_epoch_loss:.4f}"
                )

            # Epoch-level evaluation
            if args.eval_strategy.value == "epoch" and args.do_eval:
                self.evaluate(step=global_step)

            # Epoch-level checkpoint saving
            if args.save_strategy.value == "epoch":
                self.save_checkpoint(global_step)

        # Final evaluation
        if args.do_eval:
            self.evaluate(step=global_step)

    def evaluate(self, step=None):
        logger.info(f"Running evaluation at step {step if step else 'final'}")
        self.model.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for images, labels in self.valid_loader:
                inputs, labs = images.to(self.device), labels.to(self.device)
                outputs = self.model.model(inputs)
                loss = self.compute_loss_func(outputs, labs)
                total_loss += loss.item()

        avg_loss = total_loss / len(self.valid_loader)
        logger.info(f"Eval loss: {avg_loss:.4f}")
        self.model.model.train(True)

    def save_checkpoint(self, step):
        ckpt_name = f"checkpoint-{step}.pt"
        ckpt_path = os.path.join(self.args.output_dir, ckpt_name)
        logger.info(f"Saving checkpoint to {ckpt_path}")
        torch.save(self.model.model.state_dict(), ckpt_path)
