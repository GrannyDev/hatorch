"""Callback for logging BatchNorm2d parameters to TensorBoard.

This callback provides comprehensive monitoring of BatchNorm2d layers during training.
It logs both running statistics and learnable parameters to help track batch normalization
behavior and identify potential training issues.

The callback automatically detects and logs parameters from:
1. Regular nn.BatchNorm2d layers
2. BatchNorm2d layers integrated within QuantizedConv2d modules (via bn_layer attribute)

For QuantizedConv2d layers with integrated BatchNorm, the logs are tagged with 
"/bn_layer" suffix to distinguish them from standalone BatchNorm2d layers.

Logged parameters for each BatchNorm2d layer:

Histograms:
- running_mean: Running mean values accumulated during training
- running_var: Running variance values accumulated during training  
- std_dev: Computed standard deviation (sqrt(running_var + eps))
- weight_gamma: Learnable scale parameter (gamma)
- bias_beta: Learnable shift parameter (beta)

Scalar Statistics:
- running_mean_mean/std: Mean and std of the running_mean tensor
- running_var_mean/std: Mean and std of the running_var tensor
- std_dev_mean: Mean of the computed standard deviation
- weight_gamma_mean/std: Mean and std of the gamma parameter
- bias_beta_mean/std: Mean and std of the beta parameter
- num_batches_tracked: Number of batches processed by this BN layer
- eps: Small constant added to variance for numerical stability
- momentum: Momentum factor for running statistics updates

Usage:
    callback = LogBatchNormCallback()
    trainer.add_callback(callback)

The callback integrates with the existing trainer callback system and logs
during the on_log events based on the configured logging strategy.
"""

from typing import Dict, Optional

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LRScheduler

from hatorch.models import Model
from hatorch.train.trainer_state import TrainerState
from hatorch.train.trainer_control import TrainerControl
from hatorch.train.training_args import TrainingArguments
from hatorch.train.utils import LoggingStrategy
from hatorch.utils import QuantizedConv2d

from .trainer_callback import TrainerCallback


class LogBatchNormCallback(TrainerCallback):
    """
    Logs BatchNorm2d parameters (running_mean, running_var, weight/gamma, bias/beta) to TensorBoard.
    
    This callback monitors BatchNorm layers by logging:
    - running_mean and running_var statistics
    - learnable weight (gamma) and bias (beta) parameters
    - computed standard deviation (sqrt(running_var + eps))
    
    Supports both:
    - Standalone nn.BatchNorm2d layers
    - BatchNorm2d layers integrated within QuantizedConv2d modules
    """

    def _log_batchnorm_params(
        self,
        model: Model,
        writer: SummaryWriter,
        step: int,
    ):
        """
        Log BatchNorm2d parameters for all BatchNorm layers in the model.
        
        Args:
            model: The model containing BatchNorm layers
            writer: TensorBoard SummaryWriter
            step: Current step/epoch for logging
        """
        for module_name, module in model.model.named_modules():
            bn_module = None
            clean_name = None
            
            if isinstance(module, nn.BatchNorm2d):
                # Direct BatchNorm2d layer
                bn_module = module
                clean_name = module_name.replace(".", "/") or "root"
            elif isinstance(module, QuantizedConv2d) and module.bn_layer is not None:
                # QuantizedConv2d with integrated BatchNorm
                bn_module = module.bn_layer
                clean_name = f"{module_name.replace('.', '/')}/bn_layer" if module_name else "root/bn_layer"
            
            if bn_module is not None:
                # Log running statistics
                if bn_module.running_mean is not None:
                    writer.add_histogram(
                        f"{clean_name}/running_mean",
                        bn_module.running_mean.detach().cpu().numpy(),
                        global_step=step
                    )
                    # Log scalar statistics for running_mean
                    writer.add_scalar(
                        f"{clean_name}/running_mean_mean",
                        bn_module.running_mean.mean().item(),
                        global_step=step
                    )
                    writer.add_scalar(
                        f"{clean_name}/running_mean_std",
                        bn_module.running_mean.std().item(),
                        global_step=step
                    )
                
                if bn_module.running_var is not None:
                    writer.add_histogram(
                        f"{clean_name}/running_var",
                        bn_module.running_var.detach().cpu().numpy(),
                        global_step=step
                    )
                    # Log scalar statistics for running_var
                    writer.add_scalar(
                        f"{clean_name}/running_var_mean",
                        bn_module.running_var.mean().item(),
                        global_step=step
                    )
                    writer.add_scalar(
                        f"{clean_name}/running_var_std",
                        bn_module.running_var.std().item(),
                        global_step=step
                    )
                    
                    # Log computed standard deviation
                    std_dev = torch.sqrt(bn_module.running_var + bn_module.eps)
                    writer.add_histogram(
                        f"{clean_name}/std_dev",
                        std_dev.detach().cpu().numpy(),
                        global_step=step
                    )
                    writer.add_scalar(
                        f"{clean_name}/std_dev_mean",
                        std_dev.mean().item(),
                        global_step=step
                    )
                
                # Log learnable parameters
                if bn_module.weight is not None:
                    writer.add_histogram(
                        f"{clean_name}/weight_gamma",
                        bn_module.weight.detach().cpu().numpy(),
                        global_step=step
                    )
                    # Log scalar statistics for weight/gamma
                    writer.add_scalar(
                        f"{clean_name}/weight_gamma_mean",
                        bn_module.weight.mean().item(),
                        global_step=step
                    )
                    writer.add_scalar(
                        f"{clean_name}/weight_gamma_std",
                        bn_module.weight.std().item(),
                        global_step=step
                    )
                
                if bn_module.bias is not None:
                    writer.add_histogram(
                        f"{clean_name}/bias_beta",
                        bn_module.bias.detach().cpu().numpy(),
                        global_step=step
                    )
                    # Log scalar statistics for bias/beta
                    writer.add_scalar(
                        f"{clean_name}/bias_beta_mean",
                        bn_module.bias.mean().item(),
                        global_step=step
                    )
                    writer.add_scalar(
                        f"{clean_name}/bias_beta_std",
                        bn_module.bias.std().item(),
                        global_step=step
                    )
                
                # Log additional useful metrics
                writer.add_scalar(
                    f"{clean_name}/num_batches_tracked",
                    bn_module.num_batches_tracked.item() if bn_module.num_batches_tracked is not None else 0,
                    global_step=step
                )
                
                writer.add_scalar(
                    f"{clean_name}/eps",
                    bn_module.eps,
                    global_step=step
                )
                
                writer.add_scalar(
                    f"{clean_name}/momentum",
                    bn_module.momentum if bn_module.momentum is not None else 0.1,
                    global_step=step
                )

    def on_log(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
        # Specific to `on_log`:
        last_metrics: Dict[str, float],
        summary_writer: SummaryWriter,
    ):
        """
        Log BatchNorm2d parameters when logging event occurs.
        """
        step = (
            state.global_step
            if args.logging_strategy == LoggingStrategy.STEPS
            else state.epoch
        )

        self._log_batchnorm_params(model, summary_writer, step)
