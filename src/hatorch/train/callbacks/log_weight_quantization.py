"""
Optimized callback that logs WEIGHTS-ONLY pre-quantization distributions using KDE
with minimal GPU-CPU transfers for performance.
"""

from typing import Dict, Optional
import torch
import numpy as np
from scipy.stats import gaussian_kde
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LRScheduler

from hatorch.models import Model
from hatorch.train.trainer_state import TrainerState
from hatorch.train.trainer_control import TrainerControl
from hatorch.train.training_args import TrainingArguments
from hatorch.train.utils import LoggingStrategy
from hatorch.utils.quantized_conv2d import QuantizedConv2d
from hatorch.utils.quantized_linear import QuantizedLinear

from .trainer_callback import TrainerCallback


def _get_pre_quantization_weights(module):
    """Get pre-quantization weights from a quantized module."""
    if isinstance(module, QuantizedConv2d):
        if module.bn_layer is not None:
            # For batch norm fused layers, get the folded weights before quantization
            sigma = torch.sqrt(module.bn_layer.running_var + module.bn_layer.eps)
            gamma_over_sigma_det = (module.bn_layer.weight / sigma).view(-1, 1, 1, 1).detach()
            return module.weight * gamma_over_sigma_det
        else:
            return module.weight
    elif isinstance(module, QuantizedLinear):
        return module.weight
    return None


def _extract_quantization_params(quant_params_dict):
    """Extract qn, qp, and bits from quantization parameters."""
    qn = quant_params_dict.get('qn')
    qp = quant_params_dict.get('qp')
    bits = None

    if qn is not None and qp is not None:
        if isinstance(qn, (int, float)) and isinstance(qp, (int, float)):
            if qn == 0:
                bits = int(np.log2(qp + 1))
            else:
                bits = int(np.log2(-qn)) + 1

    return qn, qp, bits


def _compute_quantized_histogram(samples: Tensor, scale: float, qn: int, qp: int) -> tuple:
    """Compute histogram of quantized integer values."""
    with torch.no_grad():
        # Quantization simulation on GPU
        scaled = samples / scale
        clamped = torch.clamp(scaled, qn, qp)
        quantized = torch.round(clamped).int()

        # Get unique values and counts on GPU
        unique_vals, counts = torch.unique(quantized, return_counts=True)

        # Convert to CPU only for final result
        unique_vals_cpu = unique_vals.cpu().numpy()
        counts_cpu = counts.cpu().numpy()
        percentages = (counts_cpu / len(samples)) * 100.0

    return unique_vals_cpu, counts_cpu, percentages


class LogWeightQuantizationCallback(TrainerCallback):
    """
    Optimized callback for logging WEIGHTS-ONLY quantization distributions using KDE.
    
    Key optimizations:
    1. Only logs weights (no activations/biases) for performance
    2. Uses Kernel Density Estimation for smooth distribution representation  
    3. Minimizes GPU-CPU transfers by computing statistics on GPU when possible
    4. Efficient sampling strategies to reduce memory overhead
    
    Distribution Estimation Method:
    - Uses PyTorch's KDE implementation or falls back to histogram binning
    - Samples weight tensors intelligently based on size
    - Computes statistics (mean, std, quantiles) on GPU before transfer
    - Estimates distribution parameters that can reconstruct the shape
    """
    
    def __init__(
        self, 
        log_kde_distribution: bool = True,
        log_quantization_mapping: bool = True, 
        kde_bandwidth: float = 0.01,
        max_samples: int = 10000,
        n_kde_points: int = 200
    ):
        """
        Args:
            log_kde_distribution: Whether to log KDE-estimated distributions
            log_quantization_mapping: Whether to log quantized integer mapping
            kde_bandwidth: Bandwidth for KDE (smaller = more detailed, larger = smoother)
            max_samples: Maximum samples to use for KDE estimation
            n_kde_points: Number of points to evaluate KDE at for smooth curves
        """
        super().__init__()
        self.log_kde_distribution = log_kde_distribution
        self.log_quantization_mapping = log_quantization_mapping
        self.kde_bandwidth = kde_bandwidth
        self.max_samples = max_samples
        self.n_kde_points = n_kde_points

    def _sample_tensor_efficiently(self, tensor: Tensor) -> Tensor:
        """Efficiently sample tensor on GPU."""
        with torch.no_grad():
            flat = tensor.flatten()
            if flat.numel() <= self.max_samples:
                return flat
            else:
                # Random sampling on GPU
                indices = torch.randperm(flat.numel(), device=flat.device)[:self.max_samples]
                return flat[indices]

    def _estimate_kde_distribution(self, samples: Tensor, qmin_real: float, qmax_real: float) -> tuple:
        """
        Estimate distribution using KDE and return points for visualization.
        
        Returns:
            tuple: (x_points, kde_density, clipped_mask) where:
                - x_points: numpy array of x values
                - kde_density: numpy array of density values  
                - clipped_mask: boolean mask indicating clipped regions
        """
        samples_cpu = samples.cpu().numpy()
        
        # Create evaluation points focused around the data range
        data_min, data_max = samples_cpu.min(), samples_cpu.max()
        
        # Extend range slightly beyond data for better visualization
        range_ext = (data_max - data_min) * 0.1
        x_min = min(data_min - range_ext, qmin_real - abs(qmin_real) * 0.1)  
        x_max = max(data_max + range_ext, qmax_real + abs(qmax_real) * 0.1)
        
        x_points = np.linspace(x_min, x_max, self.n_kde_points)

        kde = gaussian_kde(samples_cpu, bw_method=self.kde_bandwidth)
        kde_density = kde(x_points)

        # Create mask for clipped regions
        clipped_mask = (x_points < qmin_real) | (x_points > qmax_real)
        
        return x_points, kde_density, clipped_mask

    def _log_weight_distribution_and_quantization(
        self,
        tensor: Tensor,
        scale: Tensor,
        qn: int,
        qp: int,
        bits: int,
        tag_prefix: str,
        writer: SummaryWriter,
        step: int
    ):
        """Log optimized weight distribution with KDE and quantization analysis."""
        if tensor is None or scale is None:
            return
        
        # Get scale value
        scale_value = float(scale.cpu().item())
        writer.add_scalar(f"{tag_prefix}_scale", scale_value, step)
        
        # Compute quantization bounds
        qmin_real = qn * scale_value
        qmax_real = qp * scale_value
        
        writer.add_scalar(f"{tag_prefix}_quant_bounds/qmin_real", qmin_real, step)
        writer.add_scalar(f"{tag_prefix}_quant_bounds/qmax_real", qmax_real, step)
        writer.add_scalar(f"{tag_prefix}_quant_bounds/qn", float(qn), step)
        writer.add_scalar(f"{tag_prefix}_quant_bounds/qp", float(qp), step)
        writer.add_scalar(f"{tag_prefix}_quant_bounds/bits", float(bits), step)
        
        # Efficient sampling for detailed analysis
        samples = self._sample_tensor_efficiently(tensor)
        
        # Compute clipping statistics on sampled data
        samples_cpu = samples.cpu().numpy()
        clipped_low = np.sum(samples_cpu < qmin_real)
        clipped_high = np.sum(samples_cpu > qmax_real)
        total_samples = len(samples_cpu)
        
        clipped_low_pct = (clipped_low / total_samples) * 100.0
        clipped_high_pct = (clipped_high / total_samples) * 100.0
        clipped_total_pct = ((clipped_low + clipped_high) / total_samples) * 100.0
        
        writer.add_scalar(f"{tag_prefix}_clipping/clipped_low_percent", clipped_low_pct, step)
        writer.add_scalar(f"{tag_prefix}_clipping/clipped_high_percent", clipped_high_pct, step)
        writer.add_scalar(f"{tag_prefix}_clipping/clipped_total_percent", clipped_total_pct, step)
        
        # Log KDE distribution data for interactive visualization
        if self.log_kde_distribution:
            x_points, kde_density, clipped_mask = self._estimate_kde_distribution(samples, qmin_real, qmax_real)
            
            # Log KDE points as structured data (for interactive viz)
            writer.add_scalars(f"{tag_prefix}_kde/distribution_data", {
                f"x_{i:03d}": x_val for i, x_val in enumerate(x_points)
            }, step)
            writer.add_scalars(f"{tag_prefix}_kde/density_data", {
                f"density_{i:03d}": density_val for i, density_val in enumerate(kde_density)
            }, step)
            writer.add_scalars(f"{tag_prefix}_kde/clipped_mask", {
                f"clipped_{i:03d}": float(clipped_val) for i, clipped_val in enumerate(clipped_mask)
            }, step)
        
        # Log quantized integer mapping
        if self.log_quantization_mapping:
            unique_ints, counts, percentages = _compute_quantized_histogram(samples, scale_value, qn, qp)
            
            # Log integer mapping data
            for int_val, count, pct in zip(unique_ints, counts, percentages):
                if abs(int_val) <= 100:  # Reasonable range
                    writer.add_scalar(f"{tag_prefix}_int_mapping/count_int_{int_val}", count, step)
                    writer.add_scalar(f"{tag_prefix}_int_mapping/percent_int_{int_val}", pct, step)
            
            # Log quantized histogram data for visualization
            writer.add_scalars(f"{tag_prefix}_quantized_hist/integers", {
                f"int_{int_val}": pct for int_val, pct in zip(unique_ints, percentages)
            }, step)

    def on_log(
        self,
        model: Model,
        state: TrainerState,
        control: TrainerControl,
        args: TrainingArguments,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[LRScheduler],
        last_metrics: Dict[str, float],
        summary_writer: SummaryWriter,
    ):
        step = (
            state.global_step
            if args.logging_strategy == LoggingStrategy.STEPS
            else state.epoch
        )

        # Log WEIGHTS ONLY for all quantized modules
        for module_name, module in model.model.named_modules():
            if isinstance(module, (QuantizedConv2d, QuantizedLinear)):
                # Only process weights (no activations or biases)
                if hasattr(module, '_weight_quantizer') and module._weight_quantizer is not None:
                    module_name_clean = module_name.replace(".", "/") or "root"
                    
                    pre_quant_weights = _get_pre_quantization_weights(module)
                    weight_params = getattr(module, '_quant_weights_params', {})
                    weight_scale = weight_params.get('scale')
                    weight_qn, weight_qp, weight_bits = _extract_quantization_params(weight_params)
                    
                    if pre_quant_weights is not None and weight_scale is not None:
                        self._log_weight_distribution_and_quantization(
                            pre_quant_weights,
                            weight_scale,
                            weight_qn,
                            weight_qp,
                            weight_bits,
                            f"{module_name_clean}/weights",
                            summary_writer,
                            step
                        )
