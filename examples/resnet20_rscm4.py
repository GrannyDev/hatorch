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
from hatorch.models import ResNet20
from hatorch.utils.device import ddp_setup
from hatorch.transforms.config import manual_weight_bits

torch.backends.cudnn.benchmark = True  # Enable cuDNN benchmark for potential speedup with fixed input sizes

EPOCHS = 20
EXTRA_EPOCHS = 0
CALIBRATION_EPOCHS = 1
DEVICE = "cuda"
LR = 0.002
ETA_MIN = 0.00002
CODEBOOK_LR = 0.01
CODEBOOK_ETA_MIN = 0.001
CODEBOOK_PROJECTION_REG = 1e-4
CODEBOOK_SPACING_REG = 1e-4
CODEBOOK_SPACING_MIN_GAP = 1.0
DEAD_CODE_REINIT = True
DEAD_CODE_EMA_DECAY = 0.95
DEAD_CODE_USAGE_THRESHOLD = 0.0025
DEAD_CODE_WARMUP_STEPS = 250
DEAD_CODE_CHECK_INTERVAL = 100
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
FREEZE_SCALE_EPOCH = 30
FREEZE_BN_EPOCH = 5
DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY = True
NU_STEPS = torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float)
OUTPUT_DIR = "results/RESNET20_EX/"
PLOT_LEARNABLE_CODEBOOK_EVOLUTION = True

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
    enable_full_determinism(42)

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

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_epochs=EPOCHS + EXTRA_EPOCHS,
        save_strategy=SaveStrategy.EPOCH,
        overwrite_output_dir=True,
        amp=False,
        tqdm_steps=50,
        num_workers=NUM_WORKERS,
        persistent_workers=PERSISTENT_WORKERS,
        pin_memory=PIN_MEMORY,
        prefetch_factor=PREFETCH_FACTOR,
        epoch_calls={
            FREEZE_BN_EPOCH: (lambda: transforms_utils.freeze_batch_norm_stats(model.model)),
            # FREEZE_SCALE_EPOCH: partial(
            #     transforms_utils.freeze_lsq_scales_and_set_power_of_two,
            #     model.model,
            # )
        },
    )

    model = ResNet20(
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
        default_weight_bits=auto_weight_bits(
            codebook_bits=LSQ_BITS,
            target_min=AUTO_WEIGHT_TARGET_MIN,
            target_max=AUTO_WEIGHT_TARGET_MAX,
            learnable_codebook=True,
            target_utilization=AUTO_WEIGHT_TARGET_UTILIZATION,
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
    transforms_utils.configure_lsq_dead_code_reinit(
        model.model,
        enabled=DEAD_CODE_REINIT,
        ema_decay=DEAD_CODE_EMA_DECAY,
        usage_threshold=DEAD_CODE_USAGE_THRESHOLD,
        warmup_steps=DEAD_CODE_WARMUP_STEPS,
        check_interval=DEAD_CODE_CHECK_INTERVAL,
        weights_only=True,
    )
    # transforms_utils.print_quantization_summary(model.model)
    if rank == 0:
        print(model.model)

    # Move model to device before calibration
    model.to_device(device)

    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

    # print(model.model)
    ce_loss = torch.nn.CrossEntropyLoss()

    def loss_fn(output, target):
        loss = ce_loss(output, target)
        if CODEBOOK_PROJECTION_REG > 0.0:
            loss = loss + transforms_utils.get_lsq_codebook_projection_regularizer(
                model.model,
                coeff=CODEBOOK_PROJECTION_REG,
                weights_only=True,
                reduction="mean",
            )
        if CODEBOOK_SPACING_REG > 0.0:
            loss = loss + transforms_utils.get_lsq_codebook_spacing_regularizer(
                model.model,
                coeff=CODEBOOK_SPACING_REG,
                min_gap=CODEBOOK_SPACING_MIN_GAP,
                weights_only=True,
                reduction="mean",
            )
        return loss

    codebook_params = transforms_utils.get_lsq_learnable_parameters(
        model.model,
        include_scale=False,
        include_codebook=True,
        include_zero_point=False,
        weights_only=True,
    )
    codebook_param_ids = {id(param) for param in codebook_params}
    base_params = [param for param in model.model.parameters() if id(param) not in codebook_param_ids]

    optimizer = torch.optim.SGD(base_params, lr=LR, momentum=0.9, weight_decay=5e-4)
    codebook_optimizer = None
    if codebook_params:
        codebook_optimizer = torch.optim.Adam(
            codebook_params,
            lr=CODEBOOK_LR,
            weight_decay=0.0,
        )
    cosine_scheduler = CosineAnnealingLR(optimizer, EPOCHS, eta_min=ETA_MIN)
    codebook_scheduler = None
    if codebook_optimizer is not None:
        codebook_scheduler = CosineAnnealingLR(codebook_optimizer, EPOCHS, eta_min=CODEBOOK_ETA_MIN)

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
        lr_scheduler=cosine_scheduler,
        codebook_optimizer=codebook_optimizer,
        codebook_lr_scheduler=codebook_scheduler,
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

    # LSQ+ requires a few calibration epochs to initialize scale and zero-point parameters
    # The calibration is ultra sensitive to learning rate at very low bit-widths
    # Prefer a very low LR for very low bit-width calibration if training diverges
    optimizer_calib = torch.optim.SGD(model.model.parameters(), lr=0.001, momentum=0.9)
    trainer.calibrate(optimizer_calib, num_epochs=CALIBRATION_EPOCHS, tqdm_steps=50)

    # Execute training
    trainer.train()

    if rank == 0:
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
        print("DDP: {} GPUs".format(world_size))
        print("Batch size per GPU: {}".format(BATCH_SIZE))
        print("Total effective batch size: {}".format(BATCH_SIZE * world_size))
        if world_size < 2:
            raise RuntimeError("USE_DDP=True requires at least 2 CUDA devices.")
        mp.spawn(main, args=(world_size, True), nprocs=world_size)
    else:
        main(rank=0, world_size=1, use_ddp=False)
