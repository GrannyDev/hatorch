# The class Trainer is simplified from:
# https://github.com/huggingface/transformers/blob/main/src/transformers/trainer.py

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
    LogMetricsCallback,
    SaveTrainingArgsCallback,
    SaveOptimizerCallback,
    SaveLRSchedulerCallback,
)
from .utils import (
    enable_full_determinism,
    set_seed,
    EvaluationStrategy,
    SaveStrategy,
    LoggingStrategy,
)

DEFAULT_CALLBACKS = [
    SaveTrainingArgsCallback(),
    SaveOptimizerCallback(),
    SaveLRSchedulerCallback(),
    LogMetricsCallback(),
]


class Trainer:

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

    def _log(self, last_metrics: dict[str, float]):
        # Historic
        self.state.log_history.append(last_metrics.copy())
        # Callback
        self._call_callbacks(
            "on_log", last_metrics=last_metrics, summary_writer=self.summary_writer
        )

    # TODO: resume_from_checkpoint is not used
    def train(
        self,
        resume_from_checkpoint: Optional[str] = None,
        **kwargs,
    ):
        args = self.args

        # Reset TrainerControl
        self.control.new_training()

        # Reset TrainerState
        self.state.epoch = 0
        self.state.global_step = 0

        # Reset metrics
        epoch_metrics = {}

        # AMP Initialization
        if args.amp:
            logger.info("Using Automatic Mixed Precision (AMP)")
        scaler = torch.GradScaler(device=self.device, enabled=args.amp)

        self._call_callbacks("on_train_begin")

        if args.eval_on_start:
            avg_vloss, top1_acc, top5_acc = self.evaluate()
            self._update_metrics(epoch_metrics, avg_vloss, top1_acc, top5_acc)
            self._log_evaluation_metrics(0, epoch_metrics)
            self._update_best_metric(avg_vloss)

        # TODO: no early-stopping mechanism
        for epoch in range(1, args.num_epochs + 1):
            # Reset metrics
            epoch_metrics = {}

            # Epoch reset of TrainerControl
            self.control.new_epoch()

            self.state.epoch = epoch

            avg_epoch_loss = self._train_one_epoch(scaler)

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
                self._update_metrics(epoch_metrics, avg_vloss, top1_acc, top5_acc)
                self._log_evaluation_metrics(self.state.epoch, epoch_metrics)
                self._update_best_metric(avg_vloss)

            if self.control.should_log:
                epoch_metrics["Training/Loss"] = avg_epoch_loss
                self._log_training_metrics(self.state.epoch, epoch_metrics)
                self._log(epoch_metrics)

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

        for input, target in progress_bar:
            # metrics for current step
            step_metrics = {}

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
                self._update_metrics(step_metrics, avg_vloss, top1_acc, top5_acc)
                self._log_evaluation_metrics(self.state.global_step, step_metrics)
                self._update_best_metric(avg_vloss)

            if self.control.should_save:
                self._save_checkpoint(self.state.global_step)

            if self.control.should_log:
                step_metrics["Training/Loss"] = step_loss
                self._log_training_metrics(self.state.global_step, step_metrics)
                self._log(step_metrics)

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
                # TODO: user should give metrics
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

    def calibrate(self, num_batches: int = 10):
        """
        Calibrate activation and weight quantizers by running a few batches through the model.
        This is used to initialize the scale parameters of LSQ quantizers.
        
        Args:
            num_batches: Number of batches to use for calibration (default: 10)
        """
        from hatorch.utils import QuantizedConv2d, QuantizedLinear
        from hatorch.quantizers.activations.lsq_uniform_activations import LsqUniformActivations
        from hatorch.quantizers.weights.lsq_uniform_weights import LsqUniformWeights
        
        logger.info(f"Starting calibration with {num_batches} batches...")
        
        self.model.model.eval()
        
        with torch.inference_mode():
            for i, (input, target) in enumerate(self.train_loader):
                if i >= num_batches:
                    break
                    
                input = input.to(self.device)
                _ = self.model.model(input)
                
                if (i + 1) % max(1, num_batches // 5) == 0:
                    logger.info(f"Calibration progress: {i + 1}/{num_batches} batches")
        
        # End calibration and update scale parameters
        logger.info("Ending calibration and updating scale parameters...")
        calibrated_activations = 0
        calibrated_weights = 0
        
        for name, module in self.model.model.named_modules():
            if isinstance(module, (QuantizedConv2d, QuantizedLinear)):
                # Calibrate activation quantizers
                if (hasattr(module, '_activation_quantizer_config') and 
                    module._activation_quantizer_config is not None and
                    'layer_id' in module._quant_activations_params):
                    
                    quant_config = module._activation_quantizer_config
                    layer_id = module._quant_activations_params['layer_id']
                    
                    # Check if it's an LsqUniformActivations with end_calibration method
                    if isinstance(quant_config, LsqUniformActivations) and hasattr(quant_config, 'end_calibration'):
                        # Call end_calibration with layer_id to get the learned scale
                        learned_scale = quant_config.end_calibration(layer_id)
                        
                        # Update the scale parameter in the layer
                        if "scale" in module._quant_activations_params:
                            with torch.no_grad():
                                module._quant_activations_params["scale"].copy_(learned_scale)
                            
                            logger.info(f"Calibrated {name} activation: scale = {learned_scale.item():.6f}")
                            calibrated_activations += 1
                
                # Calibrate weight quantizers
                if (hasattr(module, '_weight_quantizer_config') and 
                    module._weight_quantizer_config is not None and
                    'layer_id' in module._quant_weights_params):
                    
                    quant_config = module._weight_quantizer_config
                    layer_id = module._quant_weights_params['layer_id']
                    
                    # Check if it's an LsqUniformWeights with end_calibration method
                    if isinstance(quant_config, LsqUniformWeights) and hasattr(quant_config, 'end_calibration'):
                        # Call end_calibration with layer_id to get the learned scale
                        learned_scale = quant_config.end_calibration(layer_id)
                        
                        # Update the scale parameter in the layer
                        if "scale" in module._quant_weights_params:
                            with torch.no_grad():
                                module._quant_weights_params["scale"].copy_(learned_scale)
                            
                            logger.info(f"Calibrated {name} weight: scale = {learned_scale.item():.6f}")
                            calibrated_weights += 1
        
        # Now globally end calibration mode and update all quantizers
        for name, module in self.model.model.named_modules():
            if isinstance(module, (QuantizedConv2d, QuantizedLinear)):
                # Update activation quantizers
                if hasattr(module, '_activation_quantizer_config') and module._activation_quantizer_config is not None:
                    quant_config = module._activation_quantizer_config
                    
                    if isinstance(quant_config, LsqUniformActivations):
                        # End calibration mode globally
                        quant_config.end_all_calibration()
                        
                        # Update the quantizer function to use LSQ instead of calibrator
                        object.__setattr__(module, '_activation_quantizer', quant_config.quantizer.apply)
                
                # Update weight quantizers
                if hasattr(module, '_weight_quantizer_config') and module._weight_quantizer_config is not None:
                    quant_config = module._weight_quantizer_config
                    
                    if isinstance(quant_config, LsqUniformWeights):
                        # End calibration mode globally
                        quant_config.end_all_calibration()
                        
                        # Update the quantizer function to use LSQ instead of calibrator
                        object.__setattr__(module, '_weight_quantizer', quant_config.quantizer.apply)
        
        logger.info(f"Calibration complete. Updated {calibrated_activations} activation quantizers and {calibrated_weights} weight quantizers.")
        
        # Set model back to train mode
        self.model.model.train()

    def _save_checkpoint(self, step):
        ckpt_name = f"checkpoint-{step}.pt"
        ckpt_path = os.path.join(self.args.output_dir, ckpt_name)
        logger.info("Saving checkpoint to '%s'.", ckpt_path)
        torch.save(self.model.model.state_dict(), ckpt_path)

    def _update_metrics(self, metrics, avg_vloss, top1_acc, top5_acc):
        # Save evaluation metrics for current step
        metrics["Evaluation/Loss"] = avg_vloss
        metrics["Evaluation/Top1"] = top1_acc
        metrics["Evaluation/Top5"] = top5_acc

    def _update_best_metric(self, avg_vloss):
        if self.state.best_metric is None or avg_vloss < self.state.best_metric:
            self.state.best_metric = avg_vloss
            self.state.best_global_step = self.state.global_step
            # TODO: bit ugly
            self.control.should_save |= self.args.save_strategy == SaveStrategy.BEST

    def _log_evaluation_metrics(self, step, metrics):
        for key in ["Evaluation/Loss", "Evaluation/Top1", "Evaluation/Top5"]:
            value = metrics[key]
            self.summary_writer.add_scalar(key, value, step)

    def _log_training_metrics(self, step, metrics):
        key = "Training/Loss"
        self.summary_writer.add_scalar(key, metrics[key], step)
