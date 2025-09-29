#!/usr/bin/env python3
"""
Interactive Quantization Distribution Visualizer

Creates an interactive dashboard for exploring weight quantization during training:
- Top plot: KDE distribution with clipped values in red
- Bottom plot: Histogram of quantized integer values  
- Middle panel: Quantization parameters (qn, qp, scale, etc.)
- Controls: Layer selector dropdown and epoch/step slider

Usage:
    python tools/interactive_quantization_viz.py --logdir path/to/tensorboard/logs
"""

import argparse
import os
import numpy as np
from collections import defaultdict
import json

# Check if we can use the interactive backend
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.express as px
    import dash
    from dash import dcc, html, Input, Output, callback
    INTERACTIVE_AVAILABLE = True
except ImportError:
    print("Warning: Plotly/Dash not available. Falling back to matplotlib.")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider
    import matplotlib.patches as patches
    INTERACTIVE_AVAILABLE = False

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


class InteractiveQuantizationVisualizer:
    """Interactive visualizer for weight quantization analysis."""
    
    def __init__(self, logdir: str):
        self.logdir = logdir
        self.ea = EventAccumulator(logdir)
        self.ea.Reload()
        
        self.scalar_tags = self.ea.Tags()['scalars']
        
        # Parse quantization data
        self.quantization_data = self._parse_quantization_data()
        self.layers = list(self.quantization_data.keys())
        
    def _parse_quantization_data(self):
        """Parse all quantization-related data from TensorBoard logs including KDE subdirectories."""
        data = defaultdict(lambda: defaultdict(list))
        
        # Group tags by layer from main directory
        for tag in self.scalar_tags:
            if '/weights_' in tag and any(x in tag for x in ['stats', 'scale', 'quant_bounds', 'clipping', 'kde', 'int_mapping']):
                parts = tag.split('/')
                
                # Handle different tag structures
                if 'weights_scale' in tag:
                    # Format: features/4/weights_scale
                    layer = '/'.join(parts[:-1])  # "features/4"  
                    key = 'weights_scale'
                elif 'weights_quant_bounds' in tag:
                    # Format: features/4/weights_quant_bounds/qn
                    layer = '/'.join(parts[:-2])  # "features/4"
                    key = f"weights_quant_bounds/{parts[-1]}"  # "weights_quant_bounds/qn"
                elif len(parts) >= 3:
                    # Format: features/4/weights_stats/mean
                    layer = '/'.join(parts[:-2])  # "features/4"
                    metric_type = parts[-2]       # "weights_stats"
                    metric_name = parts[-1]       # "mean"
                    key = f"{metric_type}/{metric_name}"
                else:
                    continue
                    
                # Get time series data
                events = self.ea.Scalars(tag)
                steps = [e.step for e in events]
                values = [e.value for e in events]
                
                data[layer][key] = {
                    'steps': steps,
                    'values': values
                }
        
        # Load KDE data from subdirectories (created by add_scalars)
        import glob
        kde_pattern = os.path.join(self.logdir, "*_weights_kde_*")
        kde_dirs = glob.glob(kde_pattern)
        
        print(f"Found {len(kde_dirs)} KDE subdirectories")
        
        for kde_dir in kde_dirs:
            if os.path.isdir(kde_dir):
                dir_name = os.path.basename(kde_dir)
                
                # Parse directory name: features_4_weights_kde_distribution_data_x_000
                try:
                    parts = dir_name.split('_')
                    if len(parts) >= 6:
                        layer_parts = []
                        for i, part in enumerate(parts):
                            if part == 'weights':
                                layer_parts = parts[:i]
                                break
                        
                        if layer_parts:
                            layer = '_'.join(layer_parts)  # features_4
                            layer = layer.replace('_', '/', 1)  # features/4
                            
                            # Determine data type and index
                            if 'distribution_data' in dir_name and 'x_' in dir_name:
                                data_type = 'kde_distribution'
                                idx = dir_name.split('_x_')[-1]
                            elif 'density_data' in dir_name and 'density_' in dir_name:
                                data_type = 'kde_density'
                                idx = dir_name.split('_density_')[-1]
                            elif 'clipped_mask' in dir_name and 'clipped_' in dir_name:
                                data_type = 'kde_clipped'
                                idx = dir_name.split('_clipped_')[-1]
                            else:
                                continue
                            
                            # Load data from this subdirectory
                            try:
                                sub_ea = EventAccumulator(kde_dir)
                                sub_ea.Reload()
                                
                                # Get the scalar tags from this subdirectory
                                sub_tags = sub_ea.Tags().get('scalars', [])
                                for sub_tag in sub_tags:
                                    events = sub_ea.Scalars(sub_tag)
                                    steps = [e.step for e in events]
                                    values = [e.value for e in events]
                                    
                                    # Store with structured key
                                    key = f"weights_kde/{data_type}_{idx}"
                                    data[layer][key] = {
                                        'steps': steps,
                                        'values': values
                                    }
                            except Exception as e:
                                print(f"Warning: Could not load KDE data from {kde_dir}: {e}")
                                
                except Exception as e:
                    print(f"Warning: Could not parse KDE directory name {dir_name}: {e}")
        
        return dict(data)
    
    def _get_kde_data(self, layer: str, step_idx: int = -1):
        """Extract KDE distribution data for a layer at a specific step."""
        layer_data = self.quantization_data.get(layer, {})
        
        # Find KDE x and density data
        x_data = {}
        density_data = {}
        clipped_data = {}
        
        print(f"Looking for KDE data for layer {layer}, step_idx {step_idx}")
        print(f"Available keys: {list(layer_data.keys())[:5]}...")
        
        for key, timeseries in layer_data.items():
            if 'weights_kde/kde_distribution' in key:
                point_id = key.split('_')[-1]
                if len(timeseries['values']) > abs(step_idx):
                    x_data[point_id] = timeseries['values'][step_idx]
            elif 'weights_kde/kde_density' in key:
                point_id = key.split('_')[-1] 
                if len(timeseries['values']) > abs(step_idx):
                    density_data[point_id] = timeseries['values'][step_idx]
            elif 'weights_kde/kde_clipped' in key:
                point_id = key.split('_')[-1]
                if len(timeseries['values']) > abs(step_idx):
                    clipped_data[point_id] = bool(timeseries['values'][step_idx])
        
        print(f"Found {len(x_data)} x points, {len(density_data)} density points, {len(clipped_data)} clipped points")
        
        # Sort by point ID and create arrays
        if x_data and density_data:
            common_ids = sorted(set(x_data.keys()) & set(density_data.keys()))
            x_points = np.array([x_data[pid] for pid in common_ids])
            density_points = np.array([density_data[pid] for pid in common_ids])
            clipped_mask = np.array([clipped_data.get(pid, False) for pid in common_ids])
        else:
            # Fallback: try to create a simple distribution from available stats
            stats_keys = [k for k in layer_data.keys() if 'weights_stats' in k]
            if stats_keys and len(layer_data[stats_keys[0]]['values']) > abs(step_idx):
                print("Using fallback: creating simple distribution from stats")
                # Get mean and std to create a simple gaussian
                mean_key = next((k for k in layer_data.keys() if 'weights_stats/mean' in k), None)
                std_key = next((k for k in layer_data.keys() if 'weights_stats/std' in k), None)
                
                if mean_key and std_key:
                    mean_val = layer_data[mean_key]['values'][step_idx]
                    std_val = layer_data[std_key]['values'][step_idx]
                    
                    # Create simple gaussian
                    x_points = np.linspace(mean_val - 3*std_val, mean_val + 3*std_val, 50)
                    density_points = np.exp(-0.5 * ((x_points - mean_val) / std_val) ** 2)
                    density_points /= (std_val * np.sqrt(2 * np.pi))
                    clipped_mask = np.zeros(len(x_points), dtype=bool)
                else:
                    x_points = np.array([])
                    density_points = np.array([])
                    clipped_mask = np.array([])
            else:
                x_points = np.array([])
                density_points = np.array([])
                clipped_mask = np.array([])
        
        return x_points, density_points, clipped_mask
    
    def _get_quantized_histogram_data(self, layer: str, step_idx: int = -1):
        """Extract quantized integer histogram data."""
        layer_data = self.quantization_data.get(layer, {})
        
        int_mapping = {}
        
        # Look for integer mapping data in the correct format
        for key, timeseries in layer_data.items():
            if 'weights_int_mapping/percent_int_' in key:
                try:
                    int_val = int(key.split('_int_')[-1])
                    if len(timeseries['values']) > abs(step_idx):
                        percentage = timeseries['values'][step_idx]
                        int_mapping[int_val] = percentage
                except (ValueError, IndexError):
                    continue
        
        print(f"Found histogram data for {len(int_mapping)} integer values for layer {layer}")
        
        if not int_mapping:
            return np.array([]), np.array([])
            
        sorted_ints = sorted(int_mapping.keys())
        percentages = [int_mapping[i] for i in sorted_ints]
        
        return np.array(sorted_ints), np.array(percentages)
    
    def _get_quantization_params(self, layer: str, step_idx: int = -1):
        """Get quantization parameters for a layer at a specific step."""
        layer_data = self.quantization_data.get(layer, {})
        
        params = {}
        
        # Map the expected parameter keys to the actual logged keys
        param_mapping = {
            'scale': 'weights_scale',
            'qn': 'weights_quant_bounds/qn',
            'qp': 'weights_quant_bounds/qp', 
            'bits': 'weights_quant_bounds/bits',
            'qmin_real': 'weights_quant_bounds/qmin_real',
            'qmax_real': 'weights_quant_bounds/qmax_real',
            'clipped_total_percent': 'weights_clipping/clipped_total_percent',
            'mean': 'weights_stats/mean',
            'std': 'weights_stats/std'
        }
        
        for param_name, full_key in param_mapping.items():
            if full_key in layer_data:
                values = layer_data[full_key]['values']
                if len(values) > abs(step_idx):
                    params[param_name] = values[step_idx]
                else:
                    params[param_name] = 0
            else:
                params[param_name] = 0
        

                
        return params
    
    def create_plotly_dashboard(self, port: int = 8050):
        """Create interactive Plotly/Dash dashboard."""
        if not INTERACTIVE_AVAILABLE:
            print("Plotly/Dash not available. Please install: pip install plotly dash")
            return
            
        app = dash.Dash(__name__)
        
        # Get available steps (use first layer as reference)
        if self.layers:
            first_layer_data = list(self.quantization_data[self.layers[0]].values())[0]
            available_steps = first_layer_data['steps']
        else:
            available_steps = [0]
        
        app.layout = html.Div([
            html.H1("Interactive Weight Quantization Analysis", 
                   style={'textAlign': 'center', 'marginBottom': 30}),
            
            # Controls
            html.Div([
                html.Div([
                    html.Label("Layer:"),
                    dcc.Dropdown(
                        id='layer-dropdown',
                        options=[{'label': layer, 'value': layer} for layer in self.layers],
                        value=self.layers[0] if self.layers else None,
                        style={'width': '300px'}
                    )
                ], style={'width': '45%', 'display': 'inline-block'}),
                
                html.Div([
                    html.Label("Training Step/Epoch:"),
                    dcc.Slider(
                        id='step-slider',
                        min=0,
                        max=len(available_steps) - 1,
                        value=len(available_steps) - 1,
                        marks={i: str(step) for i, step in enumerate(available_steps[::max(1, len(available_steps)//10)])},
                        tooltip={"placement": "bottom", "always_visible": True}
                    )
                ], style={'width': '45%', 'display': 'inline-block', 'marginLeft': '10%'})
            ], style={'margin': '20px'}),
            
            # Quantization parameters panel
            html.Div(id='params-panel', style={'margin': '20px', 'padding': '15px', 
                                             'border': '1px solid #ddd', 'borderRadius': '5px',
                                             'backgroundColor': '#f9f9f9'}),
            
            # Distribution plot
            dcc.Graph(id='distribution-plot', style={'height': '400px'}),
            
            # Quantized histogram plot
            dcc.Graph(id='quantized-histogram', style={'height': '350px'})
        ])
        
        @app.callback(
            [Output('distribution-plot', 'figure'),
             Output('quantized-histogram', 'figure'),
             Output('params-panel', 'children')],
            [Input('layer-dropdown', 'value'),
             Input('step-slider', 'value')]
        )
        def update_plots(selected_layer, step_idx):
            if not selected_layer or step_idx is None:
                empty_fig = go.Figure()
                return empty_fig, empty_fig, "No data available"
            
            # Get data for selected layer and step
            x_points, density_points, clipped_mask = self._get_kde_data(selected_layer, step_idx)
            int_values, int_percentages = self._get_quantized_histogram_data(selected_layer, step_idx)
            params = self._get_quantization_params(selected_layer, step_idx)
            
            # Create distribution plot
            dist_fig = go.Figure()
            
            if len(x_points) > 0 and len(density_points) > 0:
                # Get quantization boundaries
                qmin_real = params.get('qmin_real', None)
                qmax_real = params.get('qmax_real', None)
                
                # Create clipped mask based on quantization bounds
                if qmin_real is not None and qmax_real is not None:
                    clipped_mask = (x_points < qmin_real) | (x_points > qmax_real)
                
                # Plot full distribution first
                dist_fig.add_trace(go.Scatter(
                    x=x_points,
                    y=density_points,
                    mode='lines',
                    name='Weight Distribution',
                    line=dict(color='blue', width=2),
                    opacity=0.8
                ))
                
                # Overlay clipped regions in red with subtle styling
                if np.any(clipped_mask):
                    dist_fig.add_trace(go.Scatter(
                        x=x_points[clipped_mask],
                        y=density_points[clipped_mask], 
                        mode='lines',
                        name='Clipped Region',
                        line=dict(color='red', width=2),
                        fill='tonexty',
                        fillcolor='rgba(255, 0, 0, 0.15)'
                    ))
                
                # Add quantization boundary lines
                if qmin_real is not None and qmax_real is not None and qmin_real != qmax_real:
                    dist_fig.add_vline(x=qmin_real, line_dash="dash", line_color="darkred", line_width=2,
                                     annotation_text=f"qmin={qmin_real:.4f}")
                    dist_fig.add_vline(x=qmax_real, line_dash="dash", line_color="darkred", line_width=2,
                                     annotation_text=f"qmax={qmax_real:.4f}")
                
                # Add zero reference line
                dist_fig.add_vline(x=0, line_dash="dot", line_color="gray", line_width=1, opacity=0.5)
            
            dist_fig.update_layout(
                title=f"Weight Distribution (KDE) - {selected_layer}",
                xaxis_title="Weight Value",
                yaxis_title="Density",
                showlegend=True
            )
            
            # Create quantized histogram
            hist_fig = go.Figure()
            
            if len(int_values) > 0 and len(int_percentages) > 0:
                # Color bars by percentage for visual impact
                colors = px.colors.sample_colorscale("viridis", 
                                                   [p/np.max(int_percentages) for p in int_percentages])
                
                hist_fig.add_trace(go.Bar(
                    x=int_values,
                    y=int_percentages,
                    marker_color=colors,
                    name="Quantized Values"
                ))
                
                # Add zero reference line for alignment
                hist_fig.add_vline(x=0, line_dash="dot", line_color="gray", line_width=1, opacity=0.5)
                
                # Auto-scale with padding for best fit
                margin = max(1, (np.max(int_values) - np.min(int_values)) * 0.1)
                hist_fig.update_layout(
                    xaxis=dict(
                        title="Quantized Integer Value",
                        range=[np.min(int_values) - margin, np.max(int_values) + margin]
                    )
                )
            
            hist_fig.update_layout(
                title=f"Quantized Integer Mapping - {selected_layer}",
                xaxis_title="Quantized Integer Value", 
                yaxis_title="Percentage of Weights (%)"
            )
            
            # Create parameters panel
            params_content = [
                html.H3("Quantization Parameters", style={'marginBottom': '10px'}),
                html.Div([
                    html.Div([
                        html.P(f"Bits: {params.get('bits', 'N/A')}", style={'margin': '5px 0'}),
                        html.P(f"Scale: {params.get('scale', 0):.6f}", style={'margin': '5px 0'}),
                        html.P(f"Integer Range: [{params.get('qn', 0):.0f}, {params.get('qp', 0):.0f}]", style={'margin': '5px 0'}),
                    ], style={'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                    
                    html.Div([
                        html.P(f"FP32 Range: [{params.get('qmin_real', 0):.4f}, {params.get('qmax_real', 0):.4f}]", style={'margin': '5px 0'}),
                        html.P(f"Total Clipped: {params.get('clipped_total_percent', 0):.2f}%", style={'margin': '5px 0'}),
                        html.P(f"Range Width: {abs(params.get('qmax_real', 0) - params.get('qmin_real', 0)):.4f}", style={'margin': '5px 0'}),
                    ], style={'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top'}),
                    
                    html.Div([
                        html.P(f"Mean: {params.get('mean', 0):.6f}", style={'margin': '5px 0'}),
                        html.P(f"Std: {params.get('std', 0):.6f}", style={'margin': '5px 0'}),
                        html.P(f"Step: {available_steps[step_idx] if step_idx < len(available_steps) else 'N/A'}", style={'margin': '5px 0'}),
                    ], style={'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top'})
                ])
            ]
            
            return dist_fig, hist_fig, params_content
        
        print(f"Starting interactive dashboard on http://localhost:{port}")
        print(f"Found {len(self.layers)} quantized layers:")
        for layer in self.layers[:5]:  # Show first 5
            print(f"  - {layer}")
        if len(self.layers) > 5:
            print(f"  ... and {len(self.layers) - 5} more")
            
        app.run_server(debug=False, port=port, host='0.0.0.0')
    
    def create_matplotlib_dashboard(self):
        """Fallback matplotlib-based interactive visualization with proper controls."""
        print("Creating matplotlib-based interactive visualization...")
        
        if not self.layers:
            print("No quantized layers found in logs.")
            return
        
        # Import matplotlib widgets
        from matplotlib.widgets import Slider, Button
        import matplotlib.pyplot as plt
        
        # Create figure with space for controls
        fig = plt.figure(figsize=(14, 12))
        
        # Main plots
        ax1 = plt.subplot2grid((4, 4), (0, 0), colspan=4)  # Distribution plot
        ax2 = plt.subplot2grid((4, 4), (1, 0), colspan=4)  # Histogram plot
        
        # Controls area
        ax_layer_prev = plt.subplot2grid((4, 4), (2, 0))
        ax_layer_next = plt.subplot2grid((4, 4), (2, 1)) 
        ax_step_slider = plt.subplot2grid((4, 4), (3, 0), colspan=4)
        
        fig.suptitle('Interactive Weight Quantization Analysis', fontsize=16)
        
        # State variables
        current_layer_idx = 0
        current_step_idx = -1  # Latest step
        
        # Get available steps for initial layer
        def get_available_steps(layer):
            layer_data = list(self.quantization_data[layer].values())[0]
            return layer_data['steps']
        
        available_steps = get_available_steps(self.layers[current_layer_idx])
        
        def update_plots():
            ax1.clear()
            ax2.clear()
            
            layer = self.layers[current_layer_idx]
            step_idx = current_step_idx
            
            # Get data with better error handling
            try:
                x_points, density_points, clipped_mask = self._get_kde_data(layer, step_idx)
                int_values, int_percentages = self._get_quantized_histogram_data(layer, step_idx)
                params = self._get_quantization_params(layer, step_idx)
                
                # Debug print
                print(f"Plotting layer {layer}, step {step_idx}")
                print(f"KDE data points: {len(x_points)}, density points: {len(density_points)}")
                print(f"Histogram data: {len(int_values)} integers")
                
                # Plot distribution with improved clipping visualization
                if len(x_points) > 0 and len(density_points) > 0:
                    # Ensure clipped_mask has same length
                    if len(clipped_mask) != len(x_points):
                        print(f"Warning: clipped_mask length {len(clipped_mask)} != x_points length {len(x_points)}")
                        clipped_mask = np.zeros(len(x_points), dtype=bool)
                    
                    # Get quantization boundaries first
                    qmin_real = params.get('qmin_real', None)
                    qmax_real = params.get('qmax_real', None)
                    
                    # Create a mask based on quantization bounds (more accurate than logged clipped_mask)
                    if qmin_real is not None and qmax_real is not None:
                        clipped_mask = (x_points < qmin_real) | (x_points > qmax_real)
                    
                    # Plot the full distribution first
                    ax1.plot(x_points, density_points, 'b-', linewidth=2, alpha=0.8, label='Weight Distribution')
                    

                    
                    # Add qn/qp clipping boundaries as vertical lines
                    qn = params.get('qn', 0)
                    qp = params.get('qp', 0)
                    scale = params.get('scale', 1.0)
                    
                    if qn != 0 and scale > 0:
                        qn_real = qn * scale
                        ax1.axvline(qn_real, color='red', linestyle='--', alpha=0.8, 
                                   linewidth=2, label=f'qn clipping={qn_real:.4f}')
                    if qp != 0 and scale > 0 and qp != qn:
                        qp_real = qp * scale
                        ax1.axvline(qp_real, color='red', linestyle='--', alpha=0.8, 
                                   linewidth=2, label=f'qp clipping={qp_real:.4f}')
                    
                    # Add zero line for reference
                    ax1.axvline(0, color='gray', linestyle=':', alpha=0.5, linewidth=1)
                    
                else:
                    ax1.text(0.5, 0.5, 'No distribution data available', 
                            ha='center', va='center', transform=ax1.transAxes, fontsize=14)
                
                ax1.set_title(f'Weight Distribution (KDE) - {layer}')
                ax1.set_xlabel('Weight Value')
                ax1.set_ylabel('Density')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                # Center distribution plot around zero with auto-scaling
                if len(x_points) > 0:
                    data_min, data_max = np.min(x_points), np.max(x_points)
                    max_abs = max(abs(data_min), abs(data_max))
                    padding = max_abs * 0.1  # 10% padding
                    ax1.set_xlim(-max_abs - padding, max_abs + padding)
                
                # Plot quantized histogram with aligned x-axis
                if len(int_values) > 0 and len(int_percentages) > 0:
                    bars = ax2.bar(int_values, int_percentages, alpha=0.7, color='green')
                    
                    # Color bars by intensity
                    max_pct = np.max(int_percentages) if len(int_percentages) > 0 else 1
                    if max_pct > 0:
                        for bar, pct in zip(bars, int_percentages):
                            intensity = pct / max_pct
                            bar.set_color(plt.cm.viridis(intensity))
                    
                    # Add zero line for alignment with distribution plot
                    ax2.axvline(0, color='gray', linestyle=':', alpha=0.5, linewidth=1)
                    
                    # Center histogram around zero with same approach as distribution plot
                    if len(int_values) > 0:
                        int_min, int_max = np.min(int_values), np.max(int_values)
                        max_abs_int = max(abs(int_min), abs(int_max))
                        padding_int = max(1, max_abs_int * 0.1)  # At least 1 unit padding
                        ax2.set_xlim(-max_abs_int - padding_int, max_abs_int + padding_int)
                        
                        # Add secondary x-axis showing real values for reference
                        scale = params.get('scale', 1.0)
                        if scale > 0:
                            ax2_real = ax2.twiny()
                            real_min = (-max_abs_int - padding_int) * scale
                            real_max = (max_abs_int + padding_int) * scale
                            
                            ax2_real.set_xlim(real_min, real_max)
                            ax2_real.set_xlabel('Real Weight Value (scale × integer)', fontsize=10, color='gray')
                            ax2_real.tick_params(axis='x', labelcolor='gray', labelsize=9)
                        
                else:
                    ax2.text(0.5, 0.5, 'No histogram data available', 
                            ha='center', va='center', transform=ax2.transAxes, fontsize=14)
                    
                    # Still add zero line for consistency
                    ax2.axvline(0, color='gray', linestyle=':', alpha=0.5, linewidth=1)
                
                ax2.set_title(f'Quantized Integer Mapping - {layer}')
                ax2.set_xlabel('Quantized Integer Value')
                ax2.set_ylabel('Percentage of Weights (%)')
                ax2.grid(True, alpha=0.3)
                
                # Add parameters as text
                scale = params.get('scale', 0)
                bits = params.get('bits', 'N/A')
                clipped_pct = params.get('clipped_total_percent', 0)
                current_step = available_steps[step_idx] if 0 <= step_idx < len(available_steps) else 'N/A'
                
                param_text = f"Layer: {layer} | Scale: {scale:.6f} | Bits: {bits} | "
                param_text += f"Clipped: {clipped_pct:.2f}% | Step: {current_step}"
                
                fig.text(0.5, 0.02, param_text, ha='center', fontsize=11, 
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
                
            except Exception as e:
                print(f"Error plotting data: {e}")
                ax1.text(0.5, 0.5, f'Error loading data: {str(e)}', 
                        ha='center', va='center', transform=ax1.transAxes, fontsize=12, color='red')
                ax2.text(0.5, 0.5, f'Error loading data: {str(e)}', 
                        ha='center', va='center', transform=ax2.transAxes, fontsize=12, color='red')
            
            plt.tight_layout()
            plt.subplots_adjust(bottom=0.15, top=0.9)
            fig.canvas.draw()
        
        # Layer navigation functions
        def prev_layer(event):
            nonlocal current_layer_idx, available_steps, current_step_idx
            if current_layer_idx > 0:
                current_layer_idx -= 1
                available_steps = get_available_steps(self.layers[current_layer_idx])
                current_step_idx = min(current_step_idx, len(available_steps) - 1)
                step_slider.set_val(current_step_idx)
                update_plots()
        
        def next_layer(event):
            nonlocal current_layer_idx, available_steps, current_step_idx
            if current_layer_idx < len(self.layers) - 1:
                current_layer_idx += 1
                available_steps = get_available_steps(self.layers[current_layer_idx])
                current_step_idx = min(current_step_idx, len(available_steps) - 1)
                step_slider.set_val(current_step_idx)
                update_plots()
        
        def update_step(val):
            nonlocal current_step_idx
            current_step_idx = int(val)
            update_plots()
        
        # Create controls
        btn_prev = Button(ax_layer_prev, 'Prev Layer')
        btn_next = Button(ax_layer_next, 'Next Layer')
        btn_prev.on_clicked(prev_layer)
        btn_next.on_clicked(next_layer)
        
        # Step slider
        max_steps = len(available_steps) - 1
        current_step_idx = max_steps  # Start with latest
        step_slider = Slider(ax_step_slider, 'Training Step', 0, max_steps, 
                           valinit=current_step_idx, valfmt='%d', valstep=1)
        step_slider.on_changed(update_step)
        
        # Initial plot
        update_plots()
        
        # Print instructions
        print(f"\\nInteractive Controls:")
        print(f"• Use 'Prev Layer' and 'Next Layer' buttons to switch between layers")
        print(f"• Use the slider to navigate through training steps")
        print(f"• Found {len(self.layers)} quantized layers:")
        for i, layer in enumerate(self.layers):
            marker = " ← current" if i == current_layer_idx else ""
            print(f"  {i}: {layer}{marker}")
        
        print(f"\\nClose the plot window to exit.")
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Interactive Weight Quantization Analyzer')
    parser.add_argument('--logdir', required=True, help='Path to TensorBoard log directory')
    parser.add_argument('--port', type=int, default=8050, help='Port for web dashboard (default: 8050)')
    parser.add_argument('--fallback', action='store_true', help='Force matplotlib fallback')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.logdir):
        print(f"Error: Log directory {args.logdir} does not exist")
        return 1
    
    visualizer = InteractiveQuantizationVisualizer(args.logdir)
    
    if not visualizer.layers:
        print("No quantized layers found in the logs.")
        print("Make sure you're using LogWeightQuantizationCallback during training.")
        return 1
    
    if INTERACTIVE_AVAILABLE and not args.fallback:
        try:
            visualizer.create_plotly_dashboard(args.port)
        except Exception as e:
            print(f"Error with Plotly dashboard: {e}")
            print("Falling back to matplotlib...")
            visualizer.create_matplotlib_dashboard()
    else:
        visualizer.create_matplotlib_dashboard()
    
    return 0


if __name__ == '__main__':
    exit(main())