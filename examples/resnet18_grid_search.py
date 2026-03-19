"""Hardcoded proxy grid search for ImageNet ResNet18 4-bit QAT."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.multiprocessing as mp
from torch.distributed import destroy_process_group
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR

from hatorch.datasets import DatasetName
from hatorch.models import ResNet18
from hatorch.quantizers.lsq import ScaleApproximation
from hatorch.train import SaveStrategy, Trainer, TrainingArguments
from hatorch.train.utils import enable_full_determinism
from hatorch.transforms import utils as transforms_utils
from hatorch.transforms.config import create_model_config_with_edge_layers, manual_weight_bits
from hatorch.utils.device import ddp_setup

torch.backends.cudnn.benchmark = True

DEVICE = "cuda"
USE_DDP = True
MASTER_ADDR = "localhost"
MASTER_PORT_BASE = 12455
OUTPUT_ROOT = Path("results/RESNET18_GRID_SEARCH")
SEED = 42

# Keep the proxy run short. The goal is ranking configs, not finishing training.
PROXY_EPOCHS = 5
CALIBRATION_EPOCHS = 1
BATCH_SIZE = 128
TARGET_NUM_WORKERS = 16
PERSISTENT_WORKERS = True
PIN_MEMORY = True
PREFETCH_FACTOR = 4
MOMENTUM = 0.9
LSQ_BITS = 4
WARMUP_START_FACTOR = 0.1
FIRST_LAYER_WEIGHT_BITS = 8
FIRST_LAYER_ACTIVATION_BITS = 8
LAST_LAYER_WEIGHT_BITS = 8
LAST_LAYER_ACTIVATION_BITS = 8
DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY = True


@dataclass(frozen=True)
class TrialConfig:
    name: str
    lr: float
    weight_decay: float
    freeze_bn_epoch: int
    scheduler: str
    calibration_lr: float = 5e-4


TRIALS: list[TrialConfig] = [
    TrialConfig("lr5e-3_warmup_cosine_bn3", lr=5e-3, weight_decay=1e-4, freeze_bn_epoch=3, scheduler="warmup_cosine"),
    TrialConfig("lr1e-2_warmup_cosine_bn3", lr=1e-2, weight_decay=1e-4, freeze_bn_epoch=3, scheduler="warmup_cosine"),
    TrialConfig("lr2e-2_warmup_cosine_bn3", lr=2e-2, weight_decay=1e-4, freeze_bn_epoch=3, scheduler="warmup_cosine"),
    TrialConfig("lr5e-3_flat_cosine_bn3", lr=5e-3, weight_decay=1e-4, freeze_bn_epoch=3, scheduler="flat_cosine"),
    TrialConfig("lr1e-2_flat_cosine_bn3", lr=1e-2, weight_decay=1e-4, freeze_bn_epoch=3, scheduler="flat_cosine"),
    TrialConfig("lr1e-2_warmup_cosine_bn2", lr=1e-2, weight_decay=1e-4, freeze_bn_epoch=2, scheduler="warmup_cosine"),
    TrialConfig("lr1e-2_warmup_cosine_bn4", lr=1e-2, weight_decay=1e-4, freeze_bn_epoch=4, scheduler="warmup_cosine"),
]


def resolve_num_workers(world_size: int) -> int:
    cpu_count = os.cpu_count() or TARGET_NUM_WORKERS * max(world_size, 1)
    if world_size <= 1:
        return min(TARGET_NUM_WORKERS, max(4, cpu_count - 2))
    workers_per_rank = max(4, (cpu_count - world_size) // world_size)
    return min(TARGET_NUM_WORKERS, workers_per_rank)


def build_scheduler(optimizer: torch.optim.Optimizer, config: TrialConfig):
    if config.scheduler == "warmup_cosine":
        warmup = LinearLR(
            optimizer,
            start_factor=WARMUP_START_FACTOR,
            end_factor=1.0,
            total_iters=1,
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(PROXY_EPOCHS - 1, 1),
            eta_min=config.lr * 0.01,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[1],
        )

    if config.scheduler == "flat_cosine":
        flat_epochs = max(1, PROXY_EPOCHS // 2)
        flat = ConstantLR(
            optimizer,
            factor=1.0,
            total_iters=flat_epochs,
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(PROXY_EPOCHS - flat_epochs, 1),
            eta_min=config.lr * 0.01,
        )
        return SequentialLR(
            optimizer,
            schedulers=[flat, cosine],
            milestones=[flat_epochs],
        )

    raise ValueError(f"Unsupported scheduler: {config.scheduler}")


def build_model_config():
    return create_model_config_with_edge_layers(
        default_weight_bits=manual_weight_bits(LSQ_BITS),
        default_activation_bits=LSQ_BITS,
        first_layer_weight_bits=FIRST_LAYER_WEIGHT_BITS,
        first_layer_activation_bits=FIRST_LAYER_ACTIVATION_BITS,
        last_layer_weight_bits=LAST_LAYER_WEIGHT_BITS,
        last_layer_activation_bits=LAST_LAYER_ACTIVATION_BITS,
        bias_bits=32,
        affine_activations=True,
        per_channel_weights=True,
        fold_batch_norm=True,
        scale_approximation=ScaleApproximation.NONE,
        fixed_point_bits=32,
    )


def trial_worker(
    rank: int,
    world_size: int,
    use_ddp: bool,
    config: TrialConfig,
    output_dir: str,
    result_path: str,
    master_port: str,
):
    # enable_full_determinism(SEED)

    try:
        if use_ddp:
            ddp_setup(rank, world_size, MASTER_ADDR, master_port)
        elif DEVICE == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(0)

        device = torch.device(
            f"cuda:{rank}" if DEVICE == "cuda" and torch.cuda.is_available() else "cpu"
        )
        trainer_device = device.type
        num_workers = resolve_num_workers(world_size if use_ddp else 1)

        args = TrainingArguments(
            output_dir=output_dir,
            num_epochs=PROXY_EPOCHS,
            save_strategy=SaveStrategy.NO,
            overwrite_output_dir=True,
            amp=False,
            tqdm_steps=50,
            num_workers=num_workers,
            persistent_workers=PERSISTENT_WORKERS and num_workers > 0,
            pin_memory=PIN_MEMORY,
            prefetch_factor=PREFETCH_FACTOR if num_workers > 0 else None,
            epoch_calls={
                config.freeze_bn_epoch: (
                    lambda: transforms_utils.freeze_batch_norm_stats(model.model)
                ),
            },
        )

        model = ResNet18(
            gpu_id=rank if device.type == "cuda" else 0,
            dataset_name=DatasetName.IMAGENET1K,
            batch_size=BATCH_SIZE,
            padding=0,
            pretrained=True,
            num_workers=args.num_workers,
            persistent_workers=args.persistent_workers,
            pin_memory=args.pin_memory,
            prefetch_factor=args.prefetch_factor,
        )

        transforms_utils.quantize_model(model.model, build_model_config(), inplace=True)
        model.to_device(device)

        train_loader, valid_loader = model.dataloader.get_train_valid_loader()
        loss_fn = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(
            model.model.parameters(),
            lr=config.lr,
            momentum=MOMENTUM,
            weight_decay=config.weight_decay,
        )
        scheduler = build_scheduler(optimizer, config)

        trainer = Trainer(
            model,
            trainer_device,
            train_loader,
            valid_loader,
            optimizer,
            loss_fn,
            rank=rank,
            lr_scheduler=scheduler,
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

        optimizer_calib = torch.optim.SGD(
            model.model.parameters(),
            lr=config.calibration_lr,
            momentum=MOMENTUM,
        )
        trainer.calibrate(optimizer_calib, num_epochs=CALIBRATION_EPOCHS, tqdm_steps=50)
        trainer.train()
        val_loss, top1, top5 = trainer.evaluate()

        if rank == 0:
            payload = {
                "status": "ok",
                "trial": asdict(config),
                "metrics": {
                    "val_loss": val_loss,
                    "top1": top1,
                    "top5": top5,
                },
                "output_dir": output_dir,
            }
            Path(result_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    finally:
        if use_ddp and torch.distributed.is_initialized():
            destroy_process_group()


def load_result(result_path: Path, config: TrialConfig) -> dict:
    if result_path.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))
    return {
        "status": "failed",
        "trial": asdict(config),
        "metrics": None,
        "output_dir": None,
    }


def rank_key(result: dict) -> tuple[float, float]:
    metrics = result["metrics"]
    return metrics["top1"], -metrics["val_loss"]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    world_size = torch.cuda.device_count() if USE_DDP else 1
    use_ddp = USE_DDP and world_size > 1
    num_workers = resolve_num_workers(world_size if use_ddp else 1)

    print("ResNet18 4-bit proxy grid search")
    print("Trials: {}".format(len(TRIALS)))
    print("Proxy epochs per trial: {}".format(PROXY_EPOCHS))
    print("Calibration epochs per trial: {}".format(CALIBRATION_EPOCHS))
    print("Batch size per GPU: {}".format(BATCH_SIZE))
    print("Workers per rank: {}".format(num_workers))
    print("Prefetch factor: {}".format(PREFETCH_FACTOR))
    print("DDP enabled: {}".format(use_ddp))

    results: list[dict] = []
    for trial_idx, config in enumerate(TRIALS):
        trial_output_dir = OUTPUT_ROOT / config.name
        result_path = OUTPUT_ROOT / f"{config.name}.json"
        master_port = str(MASTER_PORT_BASE + trial_idx)

        print("\n[{}/{}] {}".format(trial_idx + 1, len(TRIALS), config.name))
        try:
            if use_ddp:
                mp.spawn(
                    trial_worker,
                    args=(
                        world_size,
                        True,
                        config,
                        str(trial_output_dir),
                        str(result_path),
                        master_port,
                    ),
                    nprocs=world_size,
                )
            else:
                trial_worker(
                    rank=0,
                    world_size=1,
                    use_ddp=False,
                    config=config,
                    output_dir=str(trial_output_dir),
                    result_path=str(result_path),
                    master_port=master_port,
                )
        except Exception as exc:
            failure_payload = {
                "status": "failed",
                "trial": asdict(config),
                "metrics": None,
                "output_dir": str(trial_output_dir),
                "error": repr(exc),
            }
            result_path.write_text(json.dumps(failure_payload, indent=2), encoding="utf-8")

        result = load_result(result_path, config)
        results.append(result)
        if result["status"] == "ok":
            metrics = result["metrics"]
            print(
                "Top-1: {:.2f} | Top-5: {:.2f} | Loss: {:.4f}".format(
                    metrics["top1"],
                    metrics["top5"],
                    metrics["val_loss"],
                )
            )
        else:
            print("Trial failed")

    successful = [result for result in results if result["status"] == "ok"]
    if not successful:
        raise RuntimeError("All grid-search trials failed.")

    best = max(successful, key=rank_key)
    summary = {
        "best": best,
        "all_results": results,
    }
    summary_path = OUTPUT_ROOT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nBest configuration")
    print(json.dumps(best, indent=2))
    print("\nFull summary written to {}".format(summary_path))


if __name__ == "__main__":
    main()
