"""ImageNet ResNet18 QAT example with LSQ 4-bit weights and activations."""

import os

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import torch.multiprocessing as mp
from torch.distributed import destroy_process_group

from hatorch.datasets import DatasetName
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.train.callbacks import LearnableCodebookEvolutionCallback
from hatorch.train.codebook_plots import summarize_and_plot_codebook_usage
from hatorch.train.utils import enable_full_determinism
from hatorch.transforms import utils as transforms_utils
from hatorch.transforms.config import create_model_config_with_edge_layers
from hatorch.quantizers.lsq import ScaleApproximation
from hatorch.models import ResNet18
from hatorch.utils.device import ddp_setup
from hatorch.transforms.config import manual_weight_bits

torch.backends.cudnn.benchmark = True  # Enable cuDNN benchmark for potential speedup with fixed input sizes

EPOCHS = 50
EXTRA_EPOCHS = 0
TOTAL_EPOCHS = EPOCHS + EXTRA_EPOCHS
CALIBRATION_EPOCHS = 1
DEVICE = "cuda"
LR = 0.01
ETA_MIN = 1e-5
WARMUP_EPOCHS = 1
WARMUP_START_FACTOR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 128  # Per-GPU batch size; on 4x GPUs this gives an effective batch of 512.
TARGET_NUM_WORKERS = 16
PERSISTENT_WORKERS = True
PIN_MEMORY = True
PREFETCH_FACTOR = 4
LSQ_BITS = 4
FREEZE_SCALE_EPOCH = 20
FREEZE_BN_EPOCH = 5
DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY = True
OUTPUT_DIR = "results/RESNET18_IMAGENET_INT4/"
PLOT_LEARNABLE_CODEBOOK_EVOLUTION = True
EVALUATE_ONLY = False
RESUME_FROM_CHECKPOINT = False
CHECKPOINT_PATH = "/home/smith/PycharmProjects/hatorch/examples/results/RESNET18_IMAGENET_INT4/checkpoint-1.pt"
LOAD_QUANTIZED_NETWORK = False
QUANTIZED_NETWORK_PATH = "/home/smith/PycharmProjects/hatorch/examples/results/RESNET18_IMAGENET_INT4/model-1.pt"

# First and last layer configuration
FIRST_LAYER_WEIGHT_BITS = 8  # Keep edge layers at higher precision for top-1 recovery.
FIRST_LAYER_ACTIVATION_BITS = 8
LAST_LAYER_WEIGHT_BITS = 8
LAST_LAYER_ACTIVATION_BITS = 8

# DDP setup
USE_DDP = True
MASTER_ADDR = "localhost"
MASTER_PORT = "12355"


def resolve_num_workers(world_size: int) -> int:
    cpu_count = os.cpu_count() or TARGET_NUM_WORKERS * max(world_size, 1)
    if world_size <= 1:
        return min(TARGET_NUM_WORKERS, max(4, cpu_count - 2))
    workers_per_rank = max(4, (cpu_count - world_size) // world_size)
    return min(TARGET_NUM_WORKERS, workers_per_rank)


def main(rank: int, world_size: int, use_ddp: bool):
    # Set seed BEFORE any model operations
    # enable_full_determinism(42)

    # Initialize process group before model creation so pretrained weight download
    # can be coordinated through distributed rank checks.
    if use_ddp:
        ddp_setup(rank, world_size, MASTER_ADDR, MASTER_PORT)
    elif DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(0)

    device = torch.device(
        f"cuda:{rank}" if DEVICE == "cuda" and torch.cuda.is_available() else "cpu"
    )
    trainer_device = device.type
    num_workers = resolve_num_workers(world_size if use_ddp else 1)

    def freeze_bn_stats() -> None:
        transforms_utils.freeze_batch_norm_stats(model.model)

    def freeze_scales_and_switch_to_pot() -> None:
        transforms_utils.freeze_lsq_scales_and_set_power_of_two(model.model)

    epoch_calls = {
        FREEZE_BN_EPOCH: freeze_bn_stats,
    }
    if FREEZE_SCALE_EPOCH is not None:
        if FREEZE_SCALE_EPOCH == FREEZE_BN_EPOCH:
            def freeze_bn_and_scales() -> None:
                freeze_bn_stats()
                freeze_scales_and_switch_to_pot()

            epoch_calls[FREEZE_SCALE_EPOCH] = freeze_bn_and_scales
        else:
            epoch_calls[FREEZE_SCALE_EPOCH] = freeze_scales_and_switch_to_pot

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_epochs=TOTAL_EPOCHS,
        save_strategy=SaveStrategy.EPOCH,
        overwrite_output_dir=False,
        amp=False,
        tqdm_steps=50,
        num_workers=num_workers,
        persistent_workers=PERSISTENT_WORKERS and num_workers > 0,
        pin_memory=PIN_MEMORY,
        prefetch_factor=PREFETCH_FACTOR if num_workers > 0 else None,
        epoch_calls=epoch_calls,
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

    # qat config - Option 1: Using the convenience function
    model_config = create_model_config_with_edge_layers(
        default_weight_bits=manual_weight_bits(
            LSQ_BITS
        ),
        default_activation_bits=LSQ_BITS,
        first_layer_weight_bits=FIRST_LAYER_WEIGHT_BITS,
        first_layer_activation_bits=FIRST_LAYER_ACTIVATION_BITS,
        last_layer_weight_bits=LAST_LAYER_WEIGHT_BITS,
        last_layer_activation_bits=LAST_LAYER_ACTIVATION_BITS,
        bias_bits=32,
        affine_activations=True,
        per_channel_weights=True,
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
    if rank == 0:
        print(model.model)

    # Move model to device before calibration
    model.to_device(device)

    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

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

    optimizer = torch.optim.SGD(
        model.model.parameters(),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )
    # codebook_optimizer = torch.optim.SGD(codebook_params, lr=CODEBOOK_LR, momentum=0.9, weight_decay=0.0)
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=WARMUP_START_FACTOR,
        end_factor=1.0,
        total_iters=WARMUP_EPOCHS,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=TOTAL_EPOCHS - WARMUP_EPOCHS,
        eta_min=ETA_MIN,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[WARMUP_EPOCHS],
    )
    # codebook_scheduler = CosineAnnealingLR(codebook_optimizer, EPOCHS, eta_min=CODEBOOK_ETA_MIN)

    code_evolution_callback = LearnableCodebookEvolutionCallback(
        output_root=OUTPUT_DIR,
        enabled=PLOT_LEARNABLE_CODEBOOK_EVOLUTION,
    )

    trainer = Trainer(
        model,
        trainer_device,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        rank=rank,
        lr_scheduler=scheduler,
        # codebook_optimizer=codebook_optimizer,
        # codebook_lr_scheduler=codebook_scheduler,
        args=args,
        callbacks=[code_evolution_callback],
    )

    if DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY:
        trainer.disable_weight_decay_for_lsq_parameters(
            include_scale=True,
            include_codebook=False,
            include_zero_point=False,
            weights_only=True,
        )

    if EVALUATE_ONLY and RESUME_FROM_CHECKPOINT:
        raise ValueError(
            "EVALUATE_ONLY and RESUME_FROM_CHECKPOINT cannot be enabled together."
        )

    if RESUME_FROM_CHECKPOINT and LOAD_QUANTIZED_NETWORK:
        raise ValueError(
            "RESUME_FROM_CHECKPOINT and LOAD_QUANTIZED_NETWORK are mutually exclusive."
        )

    resume_from_checkpoint = None
    if RESUME_FROM_CHECKPOINT:
        if not CHECKPOINT_PATH:
            raise ValueError("CHECKPOINT_PATH must be set when RESUME_FROM_CHECKPOINT=True.")
        resume_from_checkpoint = CHECKPOINT_PATH
        if rank == 0:
            print(f"Resuming training from checkpoint: {resume_from_checkpoint}")
    elif LOAD_QUANTIZED_NETWORK:
        if not QUANTIZED_NETWORK_PATH:
            raise ValueError(
                "QUANTIZED_NETWORK_PATH must be set when LOAD_QUANTIZED_NETWORK=True."
            )
        if rank == 0:
            print(f"Loading quantized network weights from: {QUANTIZED_NETWORK_PATH}")
        trainer.load_network(QUANTIZED_NETWORK_PATH)
    else:
        # LSQ+ requires a few calibration epochs to initialize scale and zero-point parameters.
        optimizer_calib = torch.optim.SGD(
            model.model.parameters(),
            lr=0.00001,
            momentum=MOMENTUM,
        )
        trainer.calibrate(optimizer_calib, num_epochs=CALIBRATION_EPOCHS, tqdm_steps=50)

    if EVALUATE_ONLY:
        if rank == 0:
            print("Evaluation-only mode enabled. Skipping training.")
        trainer.evaluate()
    else:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    if rank == 0:
        if not EVALUATE_ONLY:
            code_evolution_callback.save_plots()
            trainer.evaluate()
            base_model = model.model.module if hasattr(model.model, "module") else model.model
            summarize_and_plot_codebook_usage(base_model, OUTPUT_DIR)
        print(model.model)

    if use_ddp and torch.distributed.is_initialized():
        destroy_process_group()


if __name__ == "__main__":
    if USE_DDP:
        world_size = torch.cuda.device_count()
        num_workers = resolve_num_workers(world_size)
        print("DDP: {} GPUs".format(world_size))
        print("Batch size per GPU: {}".format(BATCH_SIZE))
        print("Total effective batch size: {}".format(BATCH_SIZE * world_size))
        print("Data loader workers per rank: {}".format(num_workers))
        print("Prefetch factor per worker: {}".format(PREFETCH_FACTOR))
        if world_size < 2:
            raise RuntimeError("USE_DDP=True requires at least 2 CUDA devices.")
        mp.spawn(main, args=(world_size, True), nprocs=world_size)
    else:
        main(rank=0, world_size=1, use_ddp=False)
