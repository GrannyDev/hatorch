#!/usr/bin/env python3
"""
Advanced quantization analysis and visualization script.

This script reads TensorBoard logs from the LogQuantizationDistributionsCallback
and creates rich visualizations showing:
1. Pre-quantization distributions with clipping regions highlighted
2. Integer mapping analysis (how FP32 values map to quantized integers)  
3. Clipping statistics over training
4. Scale evolution and its impact on quantization

Usage:
    python quantization_analyzer.py --logdir path/to/tensorboard/logs [options]
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from collections import defaultdict

# Optional imports
try:
    import seaborn as sns
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
except ImportError:
    # Use matplotlib defaults if seaborn not available
    plt.style.use('default')

try:
    import pandas as pd
except ImportError:
    pd = None

class QuantizationAnalyzer:
    """Analyzer for quantization distribution data from TensorBoard logs."""
    
    def __init__(self, logdir: str):
        self.logdir = logdir
        self.ea = EventAccumulator(logdir)
        self.ea.Reload()
        
        # Get all available tags
        self.scalar_tags = self.ea.Tags()['scalars']
        self.histogram_tags = self.ea.Tags()['histograms']
        
        # Filter quantization-related tags
        self.quant_tags = self._find_quantization_tags()
        
    def _find_quantization_tags(self):
        """Find all quantization-related tags organized by layer and type."""
        quant_tags = defaultdict(lambda: defaultdict(list))
        
        for tag in self.scalar_tags:
            if 'pre_quant' in tag:
                parts = tag.split('/')
                if len(parts) >= 3:
                    layer = '/'.join(parts[:-2])
                    tensor_type = parts[-2]
                    metric = parts[-1]
                    quant_tags[layer][tensor_type].append(tag)
                    
        return dict(quant_tags)
    
    def get_layer_names(self):
        """Get list of all quantized layer names."""
        return list(self.quant_tags.keys())
        
    def get_tensor_types_for_layer(self, layer: str):
        """Get tensor types (weights, activations, biases) for a layer."""
        return list(self.quant_tags.get(layer, {}).keys())
    
    def get_scalar_data(self, tag: str):
        """Get scalar data for a tag."""
        if tag not in self.scalar_tags:
            return None
        events = self.ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        return steps, values
        
    def get_histogram_data(self, tag: str, step: int = -1):
        """Get histogram data for a tag at a specific step (default: latest)."""
        if tag not in self.histogram_tags:
            return None
        events = self.ea.Histograms(tag)
        if not events:
            return None
        event = events[step]  # Get latest by default
        return event.histogram_value

    def plot_distribution_with_quantization_analysis(self, layer: str, tensor_type: str, step: int = -1, save_path: str = None):
        """Create comprehensive quantization analysis plot for a layer and tensor type."""
        
        base_tag = f"{layer}/pre_quant_{tensor_type}"
        
        # Get distribution histogram
        hist_tag = f"{base_tag}_distribution"
        hist_data = self.get_histogram_data(hist_tag, step)
        
        if hist_data is None:
            print(f"No histogram data found for {hist_tag}")
            return None
            
        # Get quantization parameters
        scale_tag = f"{base_tag}_scale"
        qmin_tag = f"{base_tag}_quant_bounds/qmin_real" 
        qmax_tag = f"{base_tag}_quant_bounds/qmax_real"
        qn_tag = f"{base_tag}_quant_bounds/qn"
        qp_tag = f"{base_tag}_quant_bounds/qp"
        bits_tag = f"{base_tag}_quant_bounds/bits"
        
        # Get clipping statistics
        clipped_low_pct_tag = f"{base_tag}_clipping/clipped_low_percent"
        clipped_high_pct_tag = f"{base_tag}_clipping/clipped_high_percent"
        clipped_total_pct_tag = f"{base_tag}_clipping/clipped_total_percent"
        
        # Extract values
        scale_steps, scale_values = self.get_scalar_data(scale_tag) or ([], [])
        qmin_steps, qmin_values = self.get_scalar_data(qmin_tag) or ([], [])
        qmax_steps, qmax_values = self.get_scalar_data(qmax_tag) or ([], [])
        qn_steps, qn_values = self.get_scalar_data(qn_tag) or ([], [])
        qp_steps, qp_values = self.get_scalar_data(qp_tag) or ([], [])
        bits_steps, bits_values = self.get_scalar_data(bits_tag) or ([], [])
        
        clip_low_steps, clip_low_values = self.get_scalar_data(clipped_low_pct_tag) or ([], [])
        clip_high_steps, clip_high_values = self.get_scalar_data(clipped_high_pct_tag) or ([], [])
        clip_total_steps, clip_total_values = self.get_scalar_data(clipped_total_pct_tag) or ([], [])
        
        if not scale_values or not qmin_values or not qmax_values:
            print(f"Missing quantization parameter data for {layer}/{tensor_type}")
            return None
            
        # Get values for the requested step
        step_idx = step if step >= 0 else -1
        scale_val = scale_values[step_idx] if scale_values else None
        qmin_val = qmin_values[step_idx] if qmin_values else None
        qmax_val = qmax_values[step_idx] if qmax_values else None
        qn_val = qn_values[step_idx] if qn_values else None
        qp_val = qp_values[step_idx] if qp_values else None
        bits_val = bits_values[step_idx] if bits_values else None
        
        clip_low_pct = clip_low_values[step_idx] if clip_low_values else 0
        clip_high_pct = clip_high_values[step_idx] if clip_high_values else 0
        clip_total_pct = clip_total_values[step_idx] if clip_total_values else 0
        
        # Create subplot figure
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Quantization Analysis: {layer} - {tensor_type.replace("_", " ").title()}', fontsize=16)
        
        # 1. Distribution with quantization bounds
        self._plot_distribution_with_bounds(ax1, hist_data, qmin_val, qmax_val, 
                                          f"{tensor_type.title()} Distribution", 
                                          clip_low_pct, clip_high_pct)
        
        # 2. Integer mapping analysis  
        self._plot_integer_mapping(ax2, layer, tensor_type, step)
        
        # 3. Clipping statistics over time
        self._plot_clipping_evolution(ax3, clip_low_steps, clip_low_values, 
                                    clip_high_steps, clip_high_values,
                                    clip_total_steps, clip_total_values)
        
        # 4. Quantization parameters summary
        self._plot_quantization_summary(ax4, scale_val, qmin_val, qmax_val, 
                                      qn_val, qp_val, bits_val, clip_total_pct)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        else:
            plt.show()
            
        return fig
    
    def _plot_distribution_with_bounds(self, ax, hist_data, qmin_val, qmax_val, title, clip_low_pct, clip_high_pct):
        """Plot distribution histogram with quantization bounds highlighted."""
        
        # Extract histogram data - TensorBoard histogram format
        try:
            # TensorBoard histogram has bucket_limit and bucket arrays
            bins = hist_data.bucket_limit[:-1]  # Remove last edge (inf)
            counts = hist_data.bucket[:-1]      # Remove last bucket
        except AttributeError:
            # Fallback for different histogram formats
            try:
                bins = [bucket.edge for bucket in hist_data.bucket[:-1]]
                counts = [bucket.bucket for bucket in hist_data.bucket[:-1]]
            except:
                ax.text(0.5, 0.5, 'Error parsing histogram data', 
                       ha='center', va='center', transform=ax.transAxes)
                return
        
        bins = np.array(bins)
        counts = np.array(counts)
        
        # Plot histogram bars
        width = bins[1] - bins[0] if len(bins) > 1 else 1
        bars = ax.bar(bins, counts, width=width, alpha=0.7, color='lightblue', edgecolor='black')
        
        # Color clipped regions in red
        if qmin_val is not None and qmax_val is not None:
            for i, (bin_val, bar) in enumerate(zip(bins, bars)):
                if bin_val < qmin_val or bin_val > qmax_val:
                    bar.set_color('red')
                    bar.set_alpha(0.6)
            
            # Add quantization boundary lines
            ax.axvline(qmin_val, color='red', linestyle='--', linewidth=2, label=f'qmin={qmin_val:.4f}')
            ax.axvline(qmax_val, color='red', linestyle='--', linewidth=2, label=f'qmax={qmax_val:.4f}')
        
        ax.set_xlabel('Tensor Value')
        ax.set_ylabel('Count')
        ax.set_title(f'{title}\nClipped: {clip_low_pct:.1f}% (low) + {clip_high_pct:.1f}% (high)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    def _plot_integer_mapping(self, ax, layer: str, tensor_type: str, step: int):
        """Plot how FP32 values map to quantized integers."""
        
        base_tag = f"{layer}/pre_quant_{tensor_type}_int_mapping"
        
        # Find all integer mapping tags
        int_mapping_tags = [tag for tag in self.scalar_tags if base_tag in tag and 'percent_int_' in tag]
        
        if not int_mapping_tags:
            ax.text(0.5, 0.5, 'No integer mapping data available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Integer Mapping')
            return
        
        # Extract integer values and percentages
        int_values = []
        percentages = []
        
        for tag in int_mapping_tags:
            try:
                int_val = int(tag.split('_int_')[-1])
                steps, values = self.get_scalar_data(tag)
                if values:
                    step_idx = step if step >= 0 else -1
                    pct = values[step_idx]
                    int_values.append(int_val)
                    percentages.append(pct)
            except (ValueError, IndexError):
                continue
        
        if not int_values:
            ax.text(0.5, 0.5, 'No valid integer mapping data', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Integer Mapping')
            return
        
        # Sort by integer value
        sorted_pairs = sorted(zip(int_values, percentages))
        int_values, percentages = zip(*sorted_pairs)
        
        # Create bar plot
        bars = ax.bar(int_values, percentages, alpha=0.7, color='green')
        
        # Color bars by percentage for visual impact
        max_pct = max(percentages)
        for bar, pct in zip(bars, percentages):
            # Color intensity based on percentage
            intensity = pct / max_pct
            bar.set_color(plt.cm.viridis(intensity))
        
        ax.set_xlabel('Quantized Integer Value')
        ax.set_ylabel('Percentage of FP32 Values (%)')
        ax.set_title('FP32 → Integer Mapping')
        ax.grid(True, alpha=0.3)
        
        # Rotate x-axis labels if too many integers
        if len(int_values) > 10:
            ax.tick_params(axis='x', rotation=45)
    
    def _plot_clipping_evolution(self, ax, clip_low_steps, clip_low_values,
                               clip_high_steps, clip_high_values, 
                               clip_total_steps, clip_total_values):
        """Plot evolution of clipping percentages over training."""
        
        if not clip_total_steps:
            ax.text(0.5, 0.5, 'No clipping data available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Clipping Evolution')
            return
        
        # Plot clipping percentages over time
        if clip_low_steps and clip_low_values:
            ax.plot(clip_low_steps, clip_low_values, 'b-', label='Low Clipping %', linewidth=2)
        if clip_high_steps and clip_high_values:
            ax.plot(clip_high_steps, clip_high_values, 'r-', label='High Clipping %', linewidth=2)
        if clip_total_steps and clip_total_values:
            ax.plot(clip_total_steps, clip_total_values, 'k--', label='Total Clipping %', linewidth=2, alpha=0.8)
        
        ax.set_xlabel('Training Step/Epoch')
        ax.set_ylabel('Clipped Values (%)')
        ax.set_title('Clipping Evolution During Training')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Set y-axis to percentage scale
        ax.set_ylim(0, max(max(clip_total_values, default=1), 1))
    
    def _plot_quantization_summary(self, ax, scale_val, qmin_val, qmax_val, 
                                 qn_val, qp_val, bits_val, clip_total_pct):
        """Plot quantization parameters summary."""
        
        ax.axis('off')  # Remove axes for text display
        
        # Create summary text
        summary_lines = []
        summary_lines.append("Quantization Parameters:")
        summary_lines.append("=" * 25)
        
        if bits_val is not None:
            summary_lines.append(f"Bit Width: {int(bits_val)} bits")
        if scale_val is not None:
            summary_lines.append(f"Scale: {scale_val:.6f}")
        if qn_val is not None and qp_val is not None:
            summary_lines.append(f"Integer Range: [{int(qn_val)}, {int(qp_val)}]")
        if qmin_val is not None and qmax_val is not None:
            summary_lines.append(f"FP32 Range: [{qmin_val:.4f}, {qmax_val:.4f}]")
        
        summary_lines.append("")
        summary_lines.append("Clipping Statistics:")
        summary_lines.append("-" * 20)
        summary_lines.append(f"Total Clipped: {clip_total_pct:.2f}%")
        
        if qmin_val is not None and qmax_val is not None:
            range_width = qmax_val - qmin_val
            summary_lines.append(f"Effective Range: {range_width:.4f}")
            
            # Estimate utilization
            if bits_val and qn_val is not None and qp_val is not None:
                theoretical_levels = 2 ** int(bits_val)
                actual_range = int(qp_val) - int(qn_val) + 1
                utilization = (actual_range / theoretical_levels) * 100
                summary_lines.append(f"Level Utilization: {utilization:.1f}%")
        
        # Display text
        text = '\n'.join(summary_lines)
        ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10, 
               verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
               
    def create_overview_report(self, save_dir: str = None):
        """Create comprehensive overview report for all quantized layers."""
        
        if not self.quant_tags:
            print("No quantization data found in logs")
            return
        
        layers = self.get_layer_names()
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        # Create individual layer reports
        for layer in layers:
            tensor_types = self.get_tensor_types_for_layer(layer)
            
            for tensor_type in tensor_types:
                if 'weights' in tensor_type or 'activations' in tensor_type:
                    print(f"Creating analysis for {layer} - {tensor_type}")
                    
                    save_path = None
                    if save_dir:
                        safe_layer = layer.replace('/', '_')
                        save_path = os.path.join(save_dir, f"{safe_layer}_{tensor_type}_analysis.png")
                    
                    try:
                        self.plot_distribution_with_quantization_analysis(
                            layer, tensor_type, save_path=save_path
                        )
                    except Exception as e:
                        print(f"Error creating plot for {layer}/{tensor_type}: {e}")
        
        print(f"Analysis complete! {'Plots saved to ' + save_dir if save_dir else 'Plots displayed.'}")

def main():
    parser = argparse.ArgumentParser(description='Analyze quantization distributions from TensorBoard logs')
    parser.add_argument('--logdir', required=True, help='Path to TensorBoard log directory')
    parser.add_argument('--output', '-o', help='Output directory for saved plots (default: display only)')
    parser.add_argument('--layer', help='Analyze specific layer only')
    parser.add_argument('--tensor-type', choices=['weights', 'activations', 'biases'], 
                       help='Analyze specific tensor type only')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.logdir):
        print(f"Error: Log directory {args.logdir} does not exist")
        return 1
    
    analyzer = QuantizationAnalyzer(args.logdir)
    
    if args.layer and args.tensor_type:
        # Analyze single layer/tensor combination
        print(f"Analyzing {args.layer} - {args.tensor_type}")
        save_path = None
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            safe_layer = args.layer.replace('/', '_')
            save_path = os.path.join(args.output, f"{safe_layer}_{args.tensor_type}_analysis.png")
        
        analyzer.plot_distribution_with_quantization_analysis(
            args.layer, args.tensor_type, save_path=save_path
        )
    else:
        # Create full report
        analyzer.create_overview_report(args.output)
    
    return 0

if __name__ == '__main__':
    exit(main())