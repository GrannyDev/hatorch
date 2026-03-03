"""Evaluate auto-weight initialization quality per quantized layer.

This script quantizes a model with auto-weight codebooks, triggers weight-quantizer
initialization, and reports per-layer quantization quality metrics.

For each analyzed layer, it exports:
- MSE / MAE in dequantized (FP) domain
- MSE / MAE in projected integer domain
- Relative L2 quantization error
- Used integer levels / codebook coverage

It also saves per-layer plots:
- FP weights vs dequantized-quantized weight histograms
- FP vs dequantized scatter
- Integer level usage histogram

Typical workflow:
1) Run this script with your current init implementation (tag it, e.g. "baseline")
2) Modify your init method in `lsq.py`
3) Re-run with another tag (e.g. "new_init")
4) Compare CSV/plots across run folders
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional

import matplotlib
import numpy as np
import torch
import torch.nn as nn

from hatorch.quantizers.lsq import LsqQuantizer, ScaleApproximation
from hatorch.layers.quantized_tensor import QuantTensor
from hatorch.transforms import utils as transforms_utils
from hatorch.transforms.config import auto_weight_bits, create_model_config_with_edge_layers, manual_weight_bits
from hatorch.datasets import DatasetName
from hatorch.models import ResNet20, ResNet56
from hatorch.train.utils import enable_full_determinism

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class LayerMetrics:
    layer_name: str
    layer_type: str
    shape: str
    numel: int
    dequant_mse: float
    dequant_mae: float
    dequant_max_abs: float
    relative_l2_error: float
    integer_mse: float
    integer_mae: float
    q_int_min: float
    q_int_max: float
    used_integer_levels: int
    codebook_levels: int
    scale_min: float
    scale_max: float
    auto_bits: int
    target_min: int
    target_max: int
    per_channel: bool
    learnable_codebook: bool
    codebook_integer_levels: str
    codebook_usage_pct: str


@dataclass
class FirstForwardCapture:
    weight_input: torch.Tensor
    q_int: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-weight init evaluator")
    parser.add_argument("--model-name", type=str, default="resnet20_cifar100")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--no-pretrained", action="store_false", dest="pretrained")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["cifar10", "cifar100"],
        help="Used when init-source=train-loader; inferred from model-name when omitted.",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default=None, help="Optional run tag for output folder")
    parser.add_argument("--output-root", type=str, default="results/auto_weight_init_eval")

    parser.add_argument(
        "--weight-mode",
        type=str,
        default="auto",
        choices=["auto", "manual-int", "manual-nu"],
        help="Weight quantization mode to evaluate.",
    )
    parser.add_argument("--codebook-bits", type=int, default=4)
    parser.add_argument("--target-min", type=int, default=-64)
    parser.add_argument("--target-max", type=int, default=63)
    parser.add_argument("--learnable-codebook", action="store_true")
    parser.add_argument("--manual-int-bits", type=int, default=4)
    parser.add_argument(
        "--manual-nu-steps",
        type=float,
        nargs="+",
        default=[-10, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 11],
        help="Used when --weight-mode manual-nu.",
    )
    parser.add_argument("--per-channel-weights", action="store_true")
    parser.add_argument("--activation-bits", type=int, default=4)
    parser.add_argument("--first-layer-weight-bits", type=int, default=8)
    parser.add_argument("--first-layer-activation-bits", type=int, default=8)
    parser.add_argument("--last-layer-weight-bits", type=int, default=8)
    parser.add_argument("--last-layer-activation-bits", type=int, default=8)

    parser.add_argument(
        "--include-non-auto",
        action="store_true",
        help="Include all weight quantizers (default: only auto-weight quantizers).",
    )
    parser.add_argument(
        "--layer-regex",
        type=str,
        default=None,
        help="Optional regex to filter layer names.",
    )
    parser.add_argument("--max-plot-layers", type=int, default=30)
    parser.add_argument("--scatter-samples", type=int, default=4096)
    parser.add_argument(
        "--init-input-shape",
        type=int,
        nargs=3,
        default=[3, 32, 32],
        metavar=("C", "H", "W"),
        help="Dummy input shape used for one model forward init pass.",
    )
    parser.add_argument("--init-batch-size", type=int, default=128)
    parser.add_argument(
        "--init-source",
        type=str,
        default="valid-loader",
        choices=["train-loader", "valid-loader", "random"],
        help=(
            "Initialization forward source. "
            "Use train-loader+train to match training-start init, "
            "or valid-loader+eval to match evaluate-only init."
        ),
    )
    parser.add_argument(
        "--init-forward-mode",
        type=str,
        default="train",
        choices=["train", "eval"],
        help="Model mode during initialization forward.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    # Match training script determinism behavior.
    enable_full_determinism(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_model(model_name: str, pretrained: bool) -> nn.Module:
    # Uses pytorchcv naming (e.g., resnet20_cifar100, resnet56_cifar100).
    from pytorchcv.model_provider import get_model as ptcv_get_model

    return ptcv_get_model(model_name, pretrained=pretrained)


def build_quantized_model(model: nn.Module, args: argparse.Namespace) -> nn.Module:
    if args.weight_mode == "auto":
        default_weight_bits = auto_weight_bits(
            codebook_bits=args.codebook_bits,
            target_min=args.target_min,
            target_max=args.target_max,
            learnable_codebook=args.learnable_codebook,
        )
    elif args.weight_mode == "manual-int":
        default_weight_bits = manual_weight_bits(args.manual_int_bits)
    else:
        default_weight_bits = manual_weight_bits(
            torch.tensor(args.manual_nu_steps, dtype=torch.float32)
        )

    model_config = create_model_config_with_edge_layers(
        default_weight_bits=default_weight_bits,
        default_activation_bits=args.activation_bits,
        first_layer_weight_bits=args.first_layer_weight_bits,
        first_layer_activation_bits=args.first_layer_activation_bits,
        last_layer_weight_bits=args.last_layer_weight_bits,
        last_layer_activation_bits=args.last_layer_activation_bits,
        bias_bits=32,
        affine_activations=False,
        per_channel_weights=args.per_channel_weights,
        fold_batch_norm=True,
        scale_approximation=ScaleApproximation.NONE,
        fixed_point_bits=32,
    )
    return transforms_utils.quantize_model(
        model,
        model_config,
        inplace=True,
        add_quantize=True,
        add_dequantize=True,
    )


def _resolve_dataset_name(args: argparse.Namespace) -> DatasetName:
    if args.dataset == "cifar10":
        return DatasetName.CIFAR10
    if args.dataset == "cifar100":
        return DatasetName.CIFAR100
    if "cifar100" in args.model_name:
        return DatasetName.CIFAR100
    return DatasetName.CIFAR10


def load_model_and_init_batch(args: argparse.Namespace, device: torch.device) -> tuple[nn.Module, Optional[torch.Tensor]]:
    if args.init_source in {"train-loader", "valid-loader"}:
        dataset_name = _resolve_dataset_name(args)
        if "resnet20" in args.model_name:
            wrapper = ResNet20(dataset_name, batch_size=args.init_batch_size, padding=0, pretrained=args.pretrained)
        elif "resnet56" in args.model_name:
            wrapper = ResNet56(dataset_name, batch_size=args.init_batch_size, padding=0, pretrained=args.pretrained)
        else:
            raise ValueError(
                "init-source train-loader/valid-loader currently supports resnet20/resnet56 model names."
            )
        train_loader, valid_loader = wrapper.dataloader.get_train_valid_loader()
        selected_loader = train_loader if args.init_source == "train-loader" else valid_loader
        batch = next(iter(selected_loader))
        init_x = batch[0].to(device)
        return wrapper.model, init_x

    return load_model(args.model_name, args.pretrained), None


def iter_weight_layers(model: nn.Module) -> Iterable[tuple[str, nn.Module]]:
    for name, module in model.named_modules():
        if hasattr(module, "weight") and hasattr(module, "weight_quantizer"):
            weight = getattr(module, "weight")
            if isinstance(weight, torch.Tensor):
                yield name, module


def _broadcast_to_weight_shape(param: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if param.numel() == 1:
        return param.reshape([1] * weight.ndim)
    shape = [param.numel()] + [1] * (weight.ndim - 1)
    return param.reshape(shape)


def _safe_current_targets(quantizer: LsqQuantizer) -> Optional[torch.Tensor]:
    if quantizer.auto_determine_weights is None:
        return None
    if not isinstance(quantizer.bit_width, torch.Tensor):
        return None
    try:
        return quantizer._current_auto_weight_targets().detach().float()
    except Exception:
        return quantizer.bit_width.detach().float()


def initialize_quantizers_with_model_forward(
    model: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    init_x: Optional[torch.Tensor],
) -> Dict[int, FirstForwardCapture]:
    captured_inputs: Dict[int, torch.Tensor] = {}
    captured_first_forward: Dict[int, FirstForwardCapture] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _make_capture_pre_hook(qid: int):
        def _hook(_: nn.Module, hook_args: tuple[torch.Tensor, ...]) -> None:
            if qid in captured_first_forward:
                return
            if qid in captured_inputs:
                return
            if len(hook_args) == 0:
                return
            x = hook_args[0]
            if isinstance(x, torch.Tensor):
                captured_inputs[qid] = x.detach().clone()
        return _hook

    def _make_capture_forward_hook(qid: int):
        def _hook(_: nn.Module, _hook_args: tuple[torch.Tensor, ...], hook_output) -> None:
            if qid in captured_first_forward:
                return
            if qid not in captured_inputs:
                return
            if not isinstance(hook_output, QuantTensor):
                return

            zp = hook_output.zero_point
            if zp is None:
                zp_t = torch.zeros(1, device=hook_output.value.device, dtype=hook_output.value.dtype)
            elif isinstance(zp, torch.Tensor):
                zp_t = zp.detach().clone()
            else:
                zp_t = torch.tensor(float(zp), device=hook_output.value.device, dtype=hook_output.value.dtype)

            captured_first_forward[qid] = FirstForwardCapture(
                weight_input=captured_inputs[qid],
                q_int=hook_output.value.detach().clone(),
                scale=hook_output.scale.detach().clone(),
                zero_point=zp_t,
            )
            del captured_inputs[qid]

        return _hook

    for module in model.modules():
        if isinstance(module, LsqQuantizer):
            qid = id(module)
            hooks.append(module.register_forward_pre_hook(_make_capture_pre_hook(qid)))
            hooks.append(module.register_forward_hook(_make_capture_forward_hook(qid)))

    if init_x is None:
        shape = (args.init_batch_size, args.init_input_shape[0], args.init_input_shape[1], args.init_input_shape[2])
        init_x = torch.randn(shape, device=device)

    if args.init_forward_mode == "train":
        model.train()
    else:
        model.eval()
    with torch.no_grad():
        model(init_x)

    for hook in hooks:
        hook.remove()

    return captured_first_forward


def align_non_parameter_bitwidth_device(model: nn.Module, device: torch.device) -> None:
    for module in model.modules():
        if isinstance(module, LsqQuantizer):
            if isinstance(module.bit_width, torch.Tensor) and not isinstance(module.bit_width, nn.Parameter):
                module.bit_width = module.bit_width.to(device)


def compute_metrics_for_layer(
    layer_name: str,
    module: nn.Module,
    first_forward_capture: FirstForwardCapture,
) -> Optional[LayerMetrics]:
    quantizer = module.weight_quantizer
    if not isinstance(quantizer, LsqQuantizer):
        return None

    with torch.no_grad():
        weight_fp = first_forward_capture.weight_input.detach()
        q_int = first_forward_capture.q_int.detach()
        scale = first_forward_capture.scale.detach()
        zero_point = first_forward_capture.zero_point.detach()

        scale_b = _broadcast_to_weight_shape(scale, weight_fp)
        zp_b = _broadcast_to_weight_shape(zero_point, weight_fp)
        projected_fp = (weight_fp - zp_b) / scale_b
        dequant = q_int * scale_b + zp_b

        err_deq = dequant - weight_fp
        err_int = q_int - projected_fp

        weight_norm = torch.norm(weight_fp).clamp_min(1e-12)
        relative_l2_error = (torch.norm(err_deq) / weight_norm).item()

        current_targets = _safe_current_targets(quantizer)
        if current_targets is not None:
            codebook_levels_t = current_targets.reshape(-1).to(torch.float32)
        elif quantizer.is_non_uniform_bitwidth and isinstance(quantizer.bit_width, torch.Tensor):
            codebook_levels_t = quantizer.bit_width.detach().reshape(-1).to(torch.float32)
        else:
            codebook_levels_t = torch.arange(
                int(quantizer.qn),
                int(quantizer.qp) + 1,
                device=q_int.device,
                dtype=torch.float32,
            )

        codebook_levels_t = torch.unique(codebook_levels_t).sort().values
        codebook_levels = int(codebook_levels_t.numel())
        q_values = q_int.reshape(-1).to(torch.float32)

        usage_counts = []
        for level in codebook_levels_t:
            usage_counts.append(
                int(torch.isclose(q_values, level, atol=1e-6, rtol=0.0).sum().item())
            )
        usage_counts_t = torch.tensor(usage_counts, dtype=torch.float32, device=q_values.device)

        usage_pct_t = (usage_counts_t / usage_counts_t.sum().clamp_min(1.0)) * 100.0
        used_levels = int((usage_counts_t > 0).sum().item())
        codebook_levels_list = [float(v) for v in codebook_levels_t.tolist()]
        codebook_usage_pct_list = [float(v) for v in usage_pct_t.tolist()]

        return LayerMetrics(
            layer_name=layer_name,
            layer_type=module.__class__.__name__,
            shape=str(tuple(weight_fp.shape)),
            numel=int(weight_fp.numel()),
            dequant_mse=float(torch.mean(err_deq.pow(2)).item()),
            dequant_mae=float(torch.mean(err_deq.abs()).item()),
            dequant_max_abs=float(torch.max(err_deq.abs()).item()),
            relative_l2_error=float(relative_l2_error),
            integer_mse=float(torch.mean(err_int.pow(2)).item()),
            integer_mae=float(torch.mean(err_int.abs()).item()),
            q_int_min=float(torch.min(q_int).item()),
            q_int_max=float(torch.max(q_int).item()),
            used_integer_levels=used_levels,
            codebook_levels=codebook_levels,
            scale_min=float(torch.min(scale).item()),
            scale_max=float(torch.max(scale).item()),
            auto_bits=int(quantizer.auto_determine_weights) if quantizer.auto_determine_weights is not None else -1,
            target_min=int(quantizer.auto_determine_weights_min) if quantizer.auto_determine_weights_min is not None else int(quantizer.qn),
            target_max=int(quantizer.auto_determine_weights_max) if quantizer.auto_determine_weights_max is not None else int(quantizer.qp),
            per_channel=bool(quantizer.per_channel),
            learnable_codebook=bool(quantizer.auto_determine_weights_learnable_codebook),
            codebook_integer_levels=json.dumps(codebook_levels_list),
            codebook_usage_pct=json.dumps(codebook_usage_pct_list),
        )


def _sample_for_scatter(x: np.ndarray, y: np.ndarray, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
    if x.size <= sample_count:
        return x, y
    idx = np.random.choice(x.size, size=sample_count, replace=False)
    return x[idx], y[idx]


def save_layer_plot(
    out_path: Path,
    layer_name: str,
    weight_fp: torch.Tensor,
    q_int: torch.Tensor,
    dequant: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    codebook_levels: list[int],
    codebook_usage_pct: list[float],
    current_targets: Optional[torch.Tensor],
    scatter_samples: int,
) -> None:
    fp = weight_fp.detach().reshape(-1).cpu().numpy()
    dq = dequant.detach().reshape(-1).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle(layer_name, fontsize=10)

    axes[0].hist(fp, bins=80, alpha=0.6, label="FP")
    # Show code positions directly in dequantized space.
    if scale.numel() == 1 and zero_point.numel() == 1:
        s = float(scale.reshape(-1)[0].item())
        z = float(zero_point.reshape(-1)[0].item())
        dequant_code_positions = [level * s + z for level in codebook_levels]
        for idx, pos in enumerate(dequant_code_positions):
            axes[0].axvline(
                pos,
                color="tab:red",
                alpha=0.35,
                linestyle="--",
                linewidth=1.0,
                label="Code position" if idx == 0 else None,
            )
    else:
        # Per-channel case: one integer level can map to many dequantized values.
        q_flat = q_int.detach().reshape(-1).cpu().numpy()
        d_flat = dequant.detach().reshape(-1).cpu().numpy()
        for idx, level in enumerate(codebook_levels):
            mask = np.isclose(q_flat, level, atol=1e-6, rtol=0.0)
            if np.any(mask):
                mean_pos = float(np.mean(d_flat[mask]))
                axes[0].axvline(
                    mean_pos,
                    color="tab:red",
                    alpha=0.35,
                    linestyle="--",
                    linewidth=1.0,
                    label="Code mean position" if idx == 0 else None,
                )
    axes[0].set_title("Weight Distribution")
    axes[0].legend()

    x_s, y_s = _sample_for_scatter(fp, dq, scatter_samples)
    axes[1].scatter(x_s, y_s, s=4, alpha=0.3)
    mn = min(float(np.min(x_s)), float(np.min(y_s)))
    mx = max(float(np.max(x_s)), float(np.max(y_s)))
    axes[1].plot([mn, mx], [mn, mx], "r--", linewidth=1)
    axes[1].set_title("FP vs Dequantized")
    axes[1].set_xlabel("FP")
    axes[1].set_ylabel("Dequantized")

    axes[2].bar(
        np.array(codebook_levels),
        np.array(codebook_usage_pct),
        width=0.8,
        alpha=0.8,
        color="tab:blue",
        label="Used levels",
    )
    if current_targets is not None:
        levels = np.unique(np.round(current_targets.detach().reshape(-1).cpu().numpy()))
        if levels.size <= 64:
            for level in levels:
                axes[2].axvline(level, color="tab:red", alpha=0.2, linestyle="--")
    axes[2].set_title("Integer Level Usage")
    axes[2].set_xlabel("Integer level")
    axes[2].set_ylabel("Usage (%)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_summary_plots(metrics: list[LayerMetrics], out_dir: Path) -> None:
    if not metrics:
        return

    sorted_by_mse = sorted(metrics, key=lambda m: m.dequant_mse, reverse=True)
    top = sorted_by_mse[: min(30, len(sorted_by_mse))]

    names = [m.layer_name for m in top][::-1]
    mse_vals = [m.dequant_mse for m in top][::-1]
    rel_vals = [m.relative_l2_error for m in top][::-1]

    fig, ax = plt.subplots(figsize=(11, max(4, 0.35 * len(top))))
    ax.barh(names, mse_vals, color="tab:orange")
    ax.set_title("Top Layers by Dequantized MSE")
    ax.set_xlabel("MSE")
    plt.tight_layout()
    fig.savefig(out_dir / "top_layers_by_mse.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, max(4, 0.35 * len(top))))
    ax.barh(names, rel_vals, color="tab:green")
    ax.set_title("Top Layers by Relative L2 Error")
    ax.set_xlabel("Relative L2")
    plt.tight_layout()
    fig.savefig(out_dir / "top_layers_by_relative_l2.png", dpi=160)
    plt.close(fig)


def write_metrics_csv(metrics: list[LayerMetrics], out_path: Path) -> None:
    if not metrics:
        return
    keys = list(metrics[0].__dict__.keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for m in metrics:
            writer.writerow(m.__dict__)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / run_name
    plots_dir = run_dir / "layers"
    plots_dir.mkdir(parents=True, exist_ok=True)

    model, init_x = load_model_and_init_batch(args, device)
    quant_model = build_quantized_model(model, args).to(device).eval()
    align_non_parameter_bitwidth_device(quant_model, device)
    first_forward_captures = initialize_quantizers_with_model_forward(quant_model, args, device, init_x)

    layer_pattern = re.compile(args.layer_regex) if args.layer_regex else None

    metrics: list[LayerMetrics] = []
    plotted = 0
    for layer_name, module in iter_weight_layers(quant_model):
        if layer_pattern is not None and not layer_pattern.search(layer_name):
            continue
        quantizer = module.weight_quantizer
        if not isinstance(quantizer, LsqQuantizer):
            continue
        if not args.include_non_auto and args.weight_mode == "auto" and quantizer.auto_determine_weights is None:
            continue

        first_capture = first_forward_captures.get(id(quantizer))
        if first_capture is None:
            raise RuntimeError(
                f"Missing first-forward captured quantizer data for layer '{layer_name}'. "
                "This script requires first-forward captures for all reported layers."
            )
        layer_metrics = compute_metrics_for_layer(layer_name, module, first_capture)
        if layer_metrics is None:
            continue
        metrics.append(layer_metrics)

        if plotted < args.max_plot_layers:
            with torch.no_grad():
                weight_fp = first_capture.weight_input.detach()
                q_int = first_capture.q_int.detach()
                scale_b = _broadcast_to_weight_shape(first_capture.scale.detach(), weight_fp)
                zp = first_capture.zero_point.detach()
                zp_b = _broadcast_to_weight_shape(zp, weight_fp)
                dequant = q_int * scale_b + zp_b
                current_targets = _safe_current_targets(quantizer)

            safe_name = layer_name.replace(".", "__")
            save_layer_plot(
                plots_dir / f"{safe_name}.png",
                layer_name,
                weight_fp,
                q_int,
                dequant,
                first_capture.scale.detach(),
                zp,
                json.loads(layer_metrics.codebook_integer_levels),
                json.loads(layer_metrics.codebook_usage_pct),
                current_targets,
                args.scatter_samples,
            )
            plotted += 1

    metrics_in_order = metrics
    write_metrics_csv(metrics_in_order, run_dir / "layer_metrics.csv")
    save_summary_plots(metrics_in_order, run_dir)

    summary = {
        "run_name": run_name,
        "model_name": args.model_name,
        "pretrained": args.pretrained,
        "device": str(device),
        "layers_analyzed": len(metrics_in_order),
        "layers_plotted": plotted,
        "mean_dequant_mse": float(np.mean([m.dequant_mse for m in metrics_in_order])) if metrics_in_order else None,
        "mean_relative_l2_error": float(np.mean([m.relative_l2_error for m in metrics_in_order])) if metrics_in_order else None,
        "arguments": vars(args),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved results to: {run_dir}")
    if metrics_in_order:
        print("All analyzed layers (model order):")
        for rank, m in enumerate(metrics_in_order, start=1):
            levels = json.loads(m.codebook_integer_levels)
            usage_pct = json.loads(m.codebook_usage_pct)
            usage_parts = [f"{lvl:g}:{pct:.2f}%" for lvl, pct in zip(levels, usage_pct)]
            usage_str = ", ".join(usage_parts)
            print(
                f"{rank:3d}. {m.layer_name} | mse={m.dequant_mse:.6e} | "
                f"rel_l2={m.relative_l2_error:.6e} | used={m.used_integer_levels}/{m.codebook_levels} "
                f"| codebook[{usage_str}]"
            )
    else:
        print("No matching auto-weight quantized layers found.")


if __name__ == "__main__":
    main()
