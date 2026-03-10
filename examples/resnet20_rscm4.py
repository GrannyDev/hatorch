"""untrained VGG11-CIFAR100 QAT with int weights & activations"""

from functools import partial

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.multiprocessing as mp
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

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

EPOCHS = 20
EXTRA_EPOCHS = 0
CALIBRATION_EPOCHS = 1
DEVICE = "cuda"
LR = 0.001
ETA_MIN = 0.00001
CODEBOOK_LR = 0.5
CODEBOOK_ETA_MIN = 0.001
BATCH_SIZE = 128  # If DDP actual batch size will be BATCH_SIZE * WORLD_SIZE
LSQ_BITS = 4
AUTO_WEIGHT_CODEBOOK_BITS = 4
AUTO_WEIGHT_TARGET_MIN = -32
AUTO_WEIGHT_TARGET_MAX = 31
FREEZE_SCALE_EPOCH = 30
FREEZE_BN_EPOCH = 5
DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY = False
NU_STEPS = torch.tensor([-10, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 11], dtype=torch.float)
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

    if DEVICE == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(rank if use_ddp else 0)

    device = torch.device(
        f"cuda:{rank}" if DEVICE == "cuda" and torch.cuda.is_available() else "cpu"
    )
    trainer_device = device.type
    try:
        model = ResNet20(rank if device.type == "cuda" else 0, DatasetName.CIFAR100, BATCH_SIZE, 0, pretrained=True)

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

        # Initialize process group before quantization so transforms can auto-enable SyncBatchNorm in DDP.
        if use_ddp:
            ddp_setup(rank, world_size, MASTER_ADDR, MASTER_PORT)

        transforms_utils.quantize_model(model.model, model_config, inplace=True)
        # transforms_utils.print_quantization_summary(model.model)
        print(model.model)

        # Move model to device before calibration
        model.to_device(device)
        if use_ddp:
            if device.type == "cuda":
                model.model = DDP(model.model, device_ids=[rank], output_device=rank)
            else:
                model.model = DDP(model.model)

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

        # LSQ+ requires a few calibration epochs to initialize scale and zero-point parameters
        # The calibration is ultra sensitive to learning rate at very low bit-widths
        # Prefer a very low LR for very low bit-width calibration if training diverges
        optimizer_calib = torch.optim.SGD(model.model.parameters(), lr=0.0001, momentum=0.9)
        trainer.calibrate(optimizer_calib, num_epochs=CALIBRATION_EPOCHS, tqdm_steps=50)

        # Execute training
        trainer.train()

        if rank == 0:
            code_evolution_callback.save_plots()
            trainer.evaluate()
            base_model = model.model.module if hasattr(model.model, "module") else model.model
            summarize_and_plot_codebook_usage(base_model, OUTPUT_DIR)
            print(model.model)
    finally:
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
