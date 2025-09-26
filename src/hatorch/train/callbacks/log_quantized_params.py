"""
Callback that logs quantized parameters (w_q, b_q) and activation parameters
from QuantizedConv2d layers to TensorBoard.
"""

from typing import Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LRScheduler

from hatorch.models import Model
from hatorch.train.trainer_state import TrainerState
from hatorch.train.trainer_control import TrainerControl
from hatorch.train.training_args import TrainingArguments
from hatorch.train.utils import LoggingStrategy
from hatorch.utils.quantized_conv2d import QuantizedConv2d

from .trainer_callback import TrainerCallback


class LogQuantizedParametersCallback(TrainerCallback):
    """
    Logs quantized weights (w_q), quantized biases (b_q), and quantized activations
    from QuantizedConv2d layers to TensorBoard.
    
    This callback specifically targets the quantized parameters computed during
    the forward pass of QuantizedConv2d layers, providing insights into the
    actual quantized values used in computation.
    """
    
    def __init__(self):
        super().__init__()
        self._activation_cache = {}
        self._hooks = []

    def _register_activation_hooks(self, model: Model):
        """
        Register forward hooks to capture quantized activations.
        """
        # Clear existing hooks
        self._clear_hooks()
        
        def make_hook(module_name):
            def hook(module, input, output):
                if isinstance(module, QuantizedConv2d) and module._activation_quantizer is not None:
                    # Capture the input to the layer (which will be quantized inside forward())
                    try:
                        input_tensor = input[0] if isinstance(input, tuple) else input
                        if isinstance(input_tensor, torch.Tensor) and input_tensor.size(0) > 0:
                            # Take a sample from the first batch item to reduce memory usage
                            first_sample = input_tensor[0]  # Shape: [C, H, W]
                            sample_size = min(1000, first_sample.numel())
                            if first_sample.numel() > sample_size:
                                # Randomly sample from the flattened tensor
                                flat_tensor = first_sample.flatten()
                                indices = torch.randperm(flat_tensor.size(0))[:sample_size]
                                sample = flat_tensor[indices]
                            else:
                                sample = first_sample.flatten()
                            
                            # Store the raw input activations - we'll quantize them later during logging
                            self._activation_cache[f"{module_name}_input"] = sample.detach().clone()
                    except Exception as e:
                        pass  # Silently ignore errors during training
            return hook
        
        # Register hooks for all QuantizedConv2d modules
        for module_name, module in model.model.named_modules():
            if isinstance(module, QuantizedConv2d):
                hook = module.register_forward_hook(make_hook(module_name))
                self._hooks.append(hook)
    
    def _clear_hooks(self):
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._activation_cache.clear()

    def _get_quantized_weights(self, module: QuantizedConv2d) -> Tensor:
        """
        Extract quantized weights (w_q) from a QuantizedConv2d module.
        
        Args:
            module: The QuantizedConv2d module
            
        Returns:
            Tensor: Quantized weights tensor
        """
        if module.bn_layer is not None:
            # With batch normalization: compute folded weights then quantize
            sigma = torch.sqrt(module.bn_layer.running_var + module.bn_layer.eps)
            gamma_over_sigma_det = (module.bn_layer.weight / sigma).view(-1, 1, 1, 1).detach()
            w_fold = module.weight * gamma_over_sigma_det
            
            if module._weight_quantizer is not None:
                w_q = module._weight_quantizer(w_fold, *module._quant_weights_params.values())
            else:
                w_q = w_fold
        else:
            # Without batch normalization: quantize weights directly
            if module._weight_quantizer is not None:
                w_q = module._weight_quantizer(module.weight, *module._quant_weights_params.values())
            else:
                w_q = module.weight
                
        return w_q

    def _get_quantized_biases(self, module: QuantizedConv2d) -> Optional[Tensor]:
        """
        Extract quantized biases (b_q) from a QuantizedConv2d module.
        
        Args:
            module: The QuantizedConv2d module
            
        Returns:
            Optional[Tensor]: Quantized biases tensor or None if no bias
        """
        if module.bias is None:
            return None
            
        if module.bn_layer is not None:
            # With batch normalization: compute folded bias then quantize
            sigma = torch.sqrt(module.bn_layer.running_var + module.bn_layer.eps)
            gamma_over_sigma = module.bn_layer.weight / sigma
            running_mean_det = module.bn_layer.running_mean.detach()
            beta_det = module.bn_layer.bias.detach()
            
            b_fold = ((module.bias - running_mean_det) * gamma_over_sigma.detach()) + beta_det
            
            if module._bias_quantizer is not None:
                b_q = module._bias_quantizer(b_fold, *module._quant_biases_params.values())
            else:
                b_q = b_fold
        else:
            # Without batch normalization: quantize bias directly
            if module._bias_quantizer is not None:
                b_q = module._bias_quantizer(module.bias, *module._quant_biases_params.values())
            else:
                b_q = module.bias
                
        return b_q

    def _add_quantized_histogram(
        self,
        writer: SummaryWriter,
        tag: str,
        qparam: Tensor,
        step: int,
    ):
        """
        Plot a bar chart of unique quantized levels vs. their counts,
        then add it as a TensorBoard figure.
        """
        arr = qparam.detach().cpu().numpy().ravel()
        levels, counts = np.unique(arr, return_counts=True)
        gaps = np.diff(levels)
        min_gap = float(np.min(gaps)) if gaps.size else 1.0

        fig, ax = plt.subplots()
        ax.bar(levels, counts, width=min_gap * 0.5)
        ax.set_xlabel("Quantized Value")
        ax.set_ylabel("Count")
        ax.set_title(f"Quantized Parameter Distribution: {tag}")
        fig.tight_layout()

        writer.add_figure(tag, fig, global_step=step)
        plt.close(fig)

    def _log_quantized_activation_params(
        self, 
        module: QuantizedConv2d, 
        writer: SummaryWriter, 
        step: int, 
        module_name: str
    ):
        """
        Log quantization parameters for activations and cached activation values.
        """
        # Log quantization parameters (scale, zero_point, etc.)
        if module._activation_quantizer is not None:
            for param_name, param_value in module._quant_activations_params.items():
                if isinstance(param_value, Tensor):
                    tag = f"{module_name}/activation_quant_{param_name}"
                    writer.add_histogram(
                        tag, param_value.detach().cpu().numpy(), global_step=step
                    )
        
        # Log quantized activation values by applying quantizer to cached input activations
        input_cache_key = f"{module_name}_input"
        if input_cache_key in self._activation_cache and module._activation_quantizer is not None:
            try:
                cached_input = self._activation_cache[input_cache_key]
                # Apply quantizer to the cached input to get quantized values
                # Reshape to add batch dimension for quantizer
                input_for_quant = cached_input.unsqueeze(0)  # Add batch dimension
                quantized_activation = module._activation_quantizer(
                    input_for_quant, *module._quant_activations_params.values()
                )
                quantized_flat = quantized_activation.flatten()
                
                tag = f"{module_name}/quantized_activations"
                self._add_quantized_histogram(writer, tag, quantized_flat, step)
            except Exception as e:
                pass  # Silently ignore errors during logging

    def _log_quantized_weight_params(
        self, 
        module: QuantizedConv2d, 
        writer: SummaryWriter, 
        step: int, 
        module_name: str
    ):
        """
        Log quantization parameters for weights (scale, zero_point, etc.)
        """
        if module._weight_quantizer is not None:
            for param_name, param_value in module._quant_weights_params.items():
                if isinstance(param_value, Tensor):
                    tag = f"{module_name}/weight_quant_{param_name}"
                    writer.add_histogram(
                        tag, param_value.detach().cpu().numpy(), global_step=step
                    )

    def _log_quantized_bias_params(
        self, 
        module: QuantizedConv2d, 
        writer: SummaryWriter, 
        step: int, 
        module_name: str
    ):
        """
        Log quantization parameters for biases (scale, zero_point, etc.)
        """
        if module._bias_quantizer is not None:
            for param_name, param_value in module._quant_biases_params.items():
                if isinstance(param_value, Tensor):
                    tag = f"{module_name}/bias_quant_{param_name}"
                    writer.add_histogram(
                        tag, param_value.detach().cpu().numpy(), global_step=step
                    )

    def _save_quantized_histograms(self, model: Model, writer: SummaryWriter, step: int):
        """
        Save histograms for all quantized parameters in QuantizedConv2d layers.
        """        
        # Log parameters for all QuantizedConv2d modules
        for module_name, module in model.model.named_modules():
            if isinstance(module, QuantizedConv2d):
                # Replace dots with slashes for TensorBoard hierarchy
                module_name = module_name.replace(".", "/") or "root"
                
                # Log quantized weights (w_q)
                try:
                    w_q = self._get_quantized_weights(module)
                    tag = f"{module_name}/w_q"
                    self._add_quantized_histogram(writer, tag, w_q, step)
                except Exception as e:
                    print(f"Warning: Could not log quantized weights for {module_name}: {e}")
                
                # Log quantized biases (b_q) if they exist
                try:
                    b_q = self._get_quantized_biases(module)
                    if b_q is not None:
                        tag = f"{module_name}/b_q"
                        self._add_quantized_histogram(writer, tag, b_q, step)
                except Exception as e:
                    print(f"Warning: Could not log quantized biases for {module_name}: {e}")
                
                # Log quantization parameters for activations, weights, and biases
                self._log_quantized_activation_params(module, writer, step, module_name)
                self._log_quantized_weight_params(module, writer, step, module_name)
                self._log_quantized_bias_params(module, writer, step, module_name)

    def on_train_begin(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
    ):
        """Register hooks at the beginning of training."""
        self._register_activation_hooks(model)

    def on_train_end(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
    ):
        """Clean up hooks at the end of training."""
        self._clear_hooks()

    def __del__(self):
        """Cleanup hooks when the callback is destroyed."""
        try:
            self._clear_hooks()
        except:
            pass  # Ignore errors during cleanup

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
        step = (
            state.global_step
            if args.logging_strategy == LoggingStrategy.STEPS
            else state.epoch
        )

        self._save_quantized_histograms(model, summary_writer, step)