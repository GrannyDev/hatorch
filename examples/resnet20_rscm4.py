"""untrained VGG11-CIFAR100 QAT with int weights & activations"""

from functools import partial
import os
import re

import matplotlib
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from hatorch.datasets import DatasetName
from hatorch.models import VGG
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.train.utils import enable_full_determinism
from hatorch.transforms import utils as transforms_utils
from hatorch.transforms.config import create_model_config_with_edge_layers, auto_weight_bits, manual_weight_bits
from hatorch.quantizers.lsq import LsqQuantizer
from hatorch.quantizers.lsq import ScaleApproximation
from hatorch.models import ResNet20, ResNet56

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPOCHS = 20
EXTRA_EPOCHS = 0
CALIBRATION_EPOCHS = 1
DEVICE = "cuda"
LR = 0.001
ETA_MIN = 0.00001
CODEBOOK_LR = 0.5
CODEBOOK_ETA_MIN = 0.001
BATCH_SIZE = 128
LSQ_BITS = 4
AUTO_WEIGHT_CODEBOOK_BITS = 4
AUTO_WEIGHT_TARGET_MIN = -32
AUTO_WEIGHT_TARGET_MAX = 31
FREEZE_SCALE_EPOCH = 30
FREEZE_BN_EPOCH = 5
DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY = False
NU_STEPS = torch.tensor([-10, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 11], dtype=torch.float).to(DEVICE)
OUTPUT_DIR = "results/RESNET20_EX/"

# First and last layer configuration
FIRST_LAYER_WEIGHT_BITS = 8  # Higher precision for first layer weights
FIRST_LAYER_ACTIVATION_BITS = 8  # Higher precision for first layer activations
LAST_LAYER_WEIGHT_BITS = 8  # Higher precision for last layer weights
LAST_LAYER_ACTIVATION_BITS = 8  # Higher precision for last layer activations


def _sanitize_layer_name(layer_name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", layer_name)
    return safe.strip("._") or "layer"


def _get_levels_for_quantizer(weight_quantizer: LsqQuantizer) -> tuple[torch.Tensor | None, str]:
    if hasattr(weight_quantizer, "_current_codebook_targets"):
        codebook = weight_quantizer._current_codebook_targets()
    else:
        codebook = None

    if codebook is not None:
        return codebook.detach(), "codebook"

    # Uniform INTX quantization path: use full integer range [qn, qp].
    if not hasattr(weight_quantizer, "qn") or not hasattr(weight_quantizer, "qp"):
        return None, ""
    if getattr(weight_quantizer, "is_non_uniform_bitwidth", False):
        return None, ""
    if getattr(weight_quantizer, "auto_determine_weights", None) is not None:
        return None, ""

    qn_i = int(round(float(weight_quantizer.qn)))
    qp_i = int(round(float(weight_quantizer.qp)))
    if qn_i > qp_i:
        return None, ""
    levels = torch.arange(qn_i, qp_i + 1, dtype=torch.float32, device=weight_quantizer.scale.device)
    return levels, "uniform_intx"


def _compute_usage_percentages(
    quantized_weight: torch.Tensor,
    codebook: torch.Tensor,
) -> tuple[list[str], torch.Tensor]:
    codebook = codebook.to(device=quantized_weight.device, dtype=quantized_weight.dtype)

    if codebook.ndim <= 1:
        flat_weight = quantized_weight.reshape(-1)
        distances = torch.abs(flat_weight.unsqueeze(1) - codebook.reshape(1, -1))
        indices = torch.argmin(distances, dim=1)
        counts = torch.bincount(indices, minlength=codebook.numel()).float()
        labels = [f"{float(v):.4g}" for v in codebook.cpu()]
    else:
        # For per-channel codebooks [C, M], aggregate usage by code index k across channels.
        channels, num_levels = codebook.shape
        weight_c_first = torch.movedim(quantized_weight, 0, 0).reshape(channels, -1)
        distances = torch.abs(weight_c_first.unsqueeze(-1) - codebook.unsqueeze(1))
        indices = torch.argmin(distances, dim=-1).reshape(-1)
        counts = torch.bincount(indices, minlength=num_levels).float()
        labels = [f"k={k}" for k in range(num_levels)]

    total = counts.sum().clamp_min(1.0)
    percentages = (counts / total) * 100.0
    return labels, percentages.cpu()


def _effective_fp_weight_for_analysis(layer: torch.nn.Module) -> torch.Tensor:
    # Match QuantConvBn2d eval-time behavior when BN is folded into the weight path.
    if hasattr(layer, "bn") and hasattr(layer.bn, "running_var") and hasattr(layer.bn, "weight"):
        running_std = torch.sqrt(layer.bn.running_var + layer.bn.eps)
        scale_factor = layer.bn.weight / running_std
        weight_shape = [layer.weight.shape[0]] + [1] * (layer.weight.ndim - 1)
        return layer.weight.detach() * scale_factor.reshape(weight_shape)
    return layer.weight.detach()


def _plot_layer_weight_histograms(
    layer_name: str,
    fp_weight: torch.Tensor,
    labels: list[str],
    percentages: torch.Tensor,
    output_dir: str,
) -> str:
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 4))

    fp_flat = fp_weight.detach().float().cpu().reshape(-1)
    ax_left.hist(fp_flat.numpy(), bins=80, color="tab:blue", alpha=0.85)
    ax_left.set_title(f"FP weights - {layer_name}")
    ax_left.set_xlabel("Weight value")
    ax_left.set_ylabel("Count")

    x = list(range(len(labels)))
    ax_right.bar(x, percentages.tolist(), color="tab:orange")
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(labels, rotation=45, ha="right")
    ax_right.set_ylabel("Usage (%)")
    ax_right.set_xlabel("Code")
    ax_right.set_title("Quantized code usage")

    fig.tight_layout()

    file_name = f"{_sanitize_layer_name(layer_name)}_code_usage.png"
    file_path = os.path.join(output_dir, file_name)
    fig.savefig(file_path, dpi=150)
    plt.close(fig)
    return file_path


def summarize_and_plot_codebook_usage(model_module: torch.nn.Module, output_root: str):
    code_usage_dir = os.path.join(output_root, "codebook_usage")
    os.makedirs(code_usage_dir, exist_ok=True)

    print("\n=== Per-layer code/level usage ===")
    found_any = False

    model_module.eval()
    with torch.no_grad():
        for layer_name, layer in model_module.named_modules():
            if not hasattr(layer, "weight") or not hasattr(layer, "weight_quantizer"):
                continue

            weight_quantizer = layer.weight_quantizer
            if not isinstance(weight_quantizer, LsqQuantizer):
                continue

            levels, quantizer_kind = _get_levels_for_quantizer(weight_quantizer)
            if levels is None:
                continue

            found_any = True
            fp_weight = _effective_fp_weight_for_analysis(layer)
            quantized_weight = weight_quantizer(fp_weight).value.detach()
            labels, percentages = _compute_usage_percentages(quantized_weight, levels)
            chart_path = _plot_layer_weight_histograms(layer_name, fp_weight, labels, percentages, code_usage_dir)

            levels_cpu = levels.detach().cpu()
            used_mask = percentages > 0.0
            used_indices = torch.nonzero(used_mask, as_tuple=False).squeeze(-1).tolist()
            print(f"\nLayer: {layer_name}")
            print(f"Quantizer mode: {quantizer_kind}")
            print(f"Levels: {levels_cpu.tolist()}")
            for idx in used_indices:
                label = labels[idx]
                pct = float(percentages[idx].item())
                print(f"  [{idx:02d}] code={label}: {pct:.2f}%")
            print(f"Histogram: {chart_path}")

    if not found_any:
        print("No quantized weight layers found.")


def main():
    # Set seed BEFORE any model operations
    enable_full_determinism(42)

    model = ResNet20(DatasetName.CIFAR100, BATCH_SIZE, 0, pretrained=True)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

    # qat config - Option 1: Using the convenience function
    model_config = create_model_config_with_edge_layers(
        default_weight_bits=auto_weight_bits(
            codebook_bits=AUTO_WEIGHT_CODEBOOK_BITS,
            target_min=AUTO_WEIGHT_TARGET_MIN,
            target_max=AUTO_WEIGHT_TARGET_MAX,
            learnable_codebook=False,
            symmetric_codebook=False,
        ),
        default_activation_bits=LSQ_BITS,
        first_layer_weight_bits=FIRST_LAYER_WEIGHT_BITS,
        first_layer_activation_bits=FIRST_LAYER_ACTIVATION_BITS,
        last_layer_weight_bits=LAST_LAYER_WEIGHT_BITS,
        last_layer_activation_bits=LAST_LAYER_ACTIVATION_BITS,
        bias_bits=32,
        affine_activations=False,
        per_channel_weights=False,
        fold_batch_norm=True,
        # Scale approximation options:
        # - ScaleApproximation.NONE: Exact scales (default, best accuracy)
        # - ScaleApproximation.POWER_OF_TWO: Round to power of 2 (hardware-friendly)
        # - ScaleApproximation.FIXED_POINT: Fixed-point with configurable precision
        scale_approximation=ScaleApproximation.NONE,
        fixed_point_bits=32,  # Only used if scale_approximation=FIXED_POINT
    )

    transforms_utils.quantize_model(model.model, model_config, inplace=True)
    # transforms_utils.print_quantization_summary(model.model)
    print(model.model)

    # Move model to device before calibration
    model.to_device(DEVICE)

    # print(model.model)
    loss_fn = torch.nn.CrossEntropyLoss()
    # codebook_params = transforms_utils.get_lsq_learnable_parameters(
    #     model.model,
    #     include_scale=False,
    #     include_codebook=True,
    #     include_zero_point=False,
    #     weights_only=True,
    # )
    # codebook_param_ids = {id(param) for param in codebook_params}
    # base_params = [param for param in model.model.parameters() if id(param) not in codebook_param_ids]

    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    # codebook_optimizer = torch.optim.SGD(codebook_params, lr=CODEBOOK_LR, momentum=0.9, weight_decay=0.0)
    cosine_scheduler = CosineAnnealingLR(optimizer, EPOCHS, eta_min=ETA_MIN)
    # codebook_scheduler = CosineAnnealingLR(codebook_optimizer, EPOCHS, eta_min=CODEBOOK_ETA_MIN)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_epochs=EPOCHS + EXTRA_EPOCHS,
        save_strategy=SaveStrategy.EPOCH,
        overwrite_output_dir=True,
        amp=False,
        tqdm_steps=50,
        epoch_calls={
            FREEZE_BN_EPOCH: partial(
                transforms_utils.freeze_batch_norm_stats,
                model.model,
            ),
            # FREEZE_SCALE_EPOCH: partial(
            #     transforms_utils.freeze_lsq_scales_and_set_power_of_two,
            #     model.model,
            # )
        },
    )

    trainer = Trainer(
        model,
        DEVICE,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        lr_scheduler=cosine_scheduler,
        # codebook_optimizer=codebook_optimizer,
        # codebook_lr_scheduler=codebook_scheduler,
        args=args,
        callbacks=[],
    )

    if DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY:
        trainer.disable_weight_decay_for_lsq_parameters(
            include_scale=True,
            include_codebook=False,
            include_zero_point=False,
            weights_only=True,
        )

    # LSQ+ requires a few calibration epochs to initialize scale and zero-point parameters
    # The calibration is ultra sensitive to learning rate at very low bit-widths
    # Prefer a very low LR for very low bit-width calibration if training diverges
    optimizer_calib = torch.optim.SGD(model.model.parameters(), lr=0.0001, momentum=0.9)
    trainer.calibrate(optimizer_calib, num_epochs=CALIBRATION_EPOCHS, tqdm_steps=50)

    # Execute training
    trainer.train()
    trainer.evaluate()
    summarize_and_plot_codebook_usage(model.model, OUTPUT_DIR)

    print(model.model)


if __name__ == "__main__":
    main()
