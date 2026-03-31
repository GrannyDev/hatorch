"""untrained VGG11-CIFAR100 QAT with int weights & activations"""

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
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
from hatorch.transforms.config import create_model_config_with_edge_layers, auto_weight_bits
from hatorch.quantizers.lsq import ScaleApproximation
from hatorch.models import ResNet56
from hatorch.utils.device import ddp_setup
from hatorch.transforms.config import manual_weight_bits

torch.backends.cudnn.benchmark = True  # Enable cuDNN benchmark for potential speedup with fixed input sizes

EPOCHS = 40
EXTRA_EPOCHS = 10
CALIBRATION_EPOCHS = 1
DEVICE = "cuda"
LR = 0.002
ETA_MIN = 0.00002
CODEBOOK_LR = 0.5
CODEBOOK_ETA_MIN = 0.001
BATCH_SIZE = 256  # If DDP actual batch size will be BATCH_SIZE * WORLD_SIZE
NUM_WORKERS = 4
PERSISTENT_WORKERS = True
PIN_MEMORY = True
PREFETCH_FACTOR = 4
LSQ_BITS = 4
AUTO_WEIGHT_CODEBOOK_BITS = 4
AUTO_WEIGHT_TARGET_MIN = -32
AUTO_WEIGHT_TARGET_MAX = 31
AUTO_WEIGHT_TARGET_UTILIZATION = 1
FREEZE_SCALE_EPOCH = 60
FREEZE_BN_EPOCH = 5
DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY = False
NU_STEPS = torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float)
ROUNDING_LIMITS = torch.tensor(
    [float("-inf"), -17, -10, -7, -5.5, -4, -2.5, -1.5, -0.5, 0.5, 1.5, 3, 4.5, 6, 9, 15, 20, float("inf")],
    dtype=torch.float,
)
OUTPUT_DIR = "results/RESNET56_EX_DUMP/"
PLOT_LEARNABLE_CODEBOOK_EVOLUTION = True
EVALUATE_ONLY = True
RESUME_FROM_CHECKPOINT = False
CHECKPOINT_PATH = "/home/smith/PycharmProjects/hatorch/examples/results/RESNET20_EX/checkpoint-2.pt"
LOAD_QUANTIZED_NETWORK = True
QUANTIZED_NETWORK_PATH = "/home/smith/PycharmProjects/hatorch/examples/results/RESNET56_EX/model-47.pt"

# First and last layer configuration
FIRST_LAYER_WEIGHT_BITS = 8  # Higher precision for first layer weights
FIRST_LAYER_ACTIVATION_BITS = 8  # Higher precision for first layer activations
LAST_LAYER_WEIGHT_BITS = 8  # Higher precision for last layer weights
LAST_LAYER_ACTIVATION_BITS = 8  # Higher precision for last layer activations

# DDP setup
USE_DDP = False
MASTER_ADDR = "localhost"
MASTER_PORT = "12355"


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
        num_epochs=EPOCHS + EXTRA_EPOCHS,
        save_strategy=SaveStrategy.EPOCH,
        overwrite_output_dir=False,
        amp=False,
        tqdm_steps=50,
        num_workers=NUM_WORKERS,
        persistent_workers=PERSISTENT_WORKERS,
        pin_memory=PIN_MEMORY,
        prefetch_factor=PREFETCH_FACTOR,
        epoch_calls=epoch_calls,
    )

    model = ResNet56(
        gpu_id=rank if device.type == "cuda" else 0,
        dataset_name=DatasetName.CIFAR100,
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
            NU_STEPS,
            rounding_limits=ROUNDING_LIMITS,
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

    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    # codebook_optimizer = torch.optim.SGD(codebook_params, lr=CODEBOOK_LR, momentum=0.9, weight_decay=0.0)
    cosine_scheduler = CosineAnnealingLR(optimizer, EPOCHS, eta_min=ETA_MIN)
    # codebook_scheduler = CosineAnnealingLR(codebook_optimizer, EPOCHS, eta_min=CODEBOOK_ETA_MIN)

    constant_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=ETA_MIN if LR != 0 else 0.0,
        end_factor=ETA_MIN * 0.1 / LR if LR != 0 else 0.0,
        total_iters=EXTRA_EPOCHS,
    )

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[cosine_scheduler, constant_scheduler],
        milestones=[EPOCHS],
    )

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

    if EVALUATE_ONLY and RESUME_FROM_CHECKPOINT:
        raise ValueError(
            "EVALUATE_ONLY and RESUME_FROM_CHECKPOINT cannot be enabled together."
        )

    if RESUME_FROM_CHECKPOINT and LOAD_QUANTIZED_NETWORK:
        raise ValueError(
            "RESUME_FROM_CHECKPOINT and LOAD_QUANTIZED_NETWORK are mutually exclusive."
        )

    if DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY:
        trainer.disable_weight_decay_for_lsq_parameters(
            include_scale=True,
            include_codebook=False,
            include_zero_point=False,
            weights_only=True,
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
        # LSQ+ requires a few calibration epochs to initialize scale and zero-point parameters
        # The calibration is ultra sensitive to learning rate at very low bit-widths
        # Prefer a very low LR for very low bit-width calibration if training diverges
        optimizer_calib = torch.optim.SGD(model.model.parameters(), lr=0.001, momentum=0.9)
        trainer.calibrate(optimizer_calib, num_epochs=CALIBRATION_EPOCHS, tqdm_steps=50)

    if EVALUATE_ONLY:
        if rank == 0:
            print("Evaluation-only mode enabled. Skipping training.")
    else:
        # Execute training
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    print(model.model)
    trainer.evaluate()
    transforms_utils.set_scale_approximation(model.model, ScaleApproximation.FIXED_POINT, fixed_point_bits=32)
    trainer.evaluate()
    transforms_utils.set_scale_approximation(model.model, ScaleApproximation.FIXED_POINT, fixed_point_bits=16)
    trainer.evaluate()
    transforms_utils.set_scale_approximation(model.model, ScaleApproximation.FIXED_POINT, fixed_point_bits=8)
    trainer.evaluate()
    transforms_utils.set_scale_approximation(model.model, ScaleApproximation.FIXED_POINT, fixed_point_bits=7)
    trainer.evaluate()
    transforms_utils.set_scale_approximation(model.model, ScaleApproximation.POWER_OF_TWO, fixed_point_bits=7)
    trainer.evaluate()

    if rank == 0:
        trainer.evaluate()
        if not EVALUATE_ONLY:
            code_evolution_callback.save_plots()
            base_model = model.model.module if hasattr(model.model, "module") else model.model

    if use_ddp and torch.distributed.is_initialized():
        destroy_process_group()


if __name__ == "__main__":
    if USE_DDP:
        world_size = torch.cuda.device_count()
        print("DDP: {} GPUs".format(world_size))
        print("Batch size per GPU: {}".format(BATCH_SIZE))
        print("Total effective batch size: {}".format(BATCH_SIZE * world_size))
        if world_size < 2:
            raise RuntimeError("USE_DDP=True requires at least 2 CUDA devices.")
        mp.spawn(main, args=(world_size, True), nprocs=world_size)
    else:
        main(rank=0, world_size=1, use_ddp=False)
