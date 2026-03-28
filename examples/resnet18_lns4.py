"""ImageNet ResNet18 QAT example with LNS 4-bit-style weight and activation levels."""

import argparse
import os

import torch
import torch.multiprocessing as mp
from torch.distributed import destroy_process_group
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from hatorch.datasets import DatasetName
from hatorch.models import ResNet18
from hatorch.quantizers.lsq import ScaleApproximation
from hatorch.train import SaveStrategy, Trainer, TrainingArguments
from hatorch.transforms import utils as transforms_utils
from hatorch.transforms.config import create_model_config_with_edge_layers
from hatorch.utils import lns_levels
from hatorch.utils.device import ddp_setup

torch.backends.cudnn.benchmark = True

DEFAULT_EPOCHS = 50
DEFAULT_EXTRA_EPOCHS = 0
DEFAULT_CALIBRATION_EPOCHS = 1
DEFAULT_DEVICE = "cuda"
DEFAULT_LR = 0.01
DEFAULT_ETA_MIN = 1e-5
DEFAULT_WARMUP_EPOCHS = 1
DEFAULT_WARMUP_START_FACTOR = 0.1
DEFAULT_MOMENTUM = 0.9
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_CALIBRATION_LR = 5e-4
DEFAULT_BATCH_SIZE = 128
TARGET_NUM_WORKERS = 16
DEFAULT_PERSISTENT_WORKERS = True
DEFAULT_PIN_MEMORY = True
DEFAULT_PREFETCH_FACTOR = 4
DEFAULT_FREEZE_BN_EPOCH = 5
DEFAULT_DISABLE_LSQ_SCALE_DECAY = True
DEFAULT_SCHEDULER = "warmup_cosine"
DEFAULT_SCALE_APPROXIMATION = ScaleApproximation.NONE.value
DEFAULT_FIXED_POINT_BITS = 32
DEFAULT_SAVE_STRATEGY = SaveStrategy.EPOCH.value
DEFAULT_OUTPUT_DIR = "results/RESNET18_IMAGENET_LNS4/"
DEFAULT_IMAGENET_ROOT = "/tmp/imagenet"
DEFAULT_MASTER_ADDR = "localhost"
DEFAULT_MASTER_PORT = "12355"
DEFAULT_USE_DDP = True

# Legacy LNS4 codebooks in this repo use 7 positive magnitudes plus zero.
# The pure LNS helper produces 8 non-zero magnitudes for (msb=1, lsb=-1),
# so we drop the smallest one to recover the historical 4-bit-sized codebook.
DEFAULT_LNS_BASE = 3.0
DEFAULT_LNS_EXPONENT_MSB = 1
DEFAULT_LNS_EXPONENT_LSB = -1

# First and last layer configuration
FIRST_LAYER_WEIGHT_BITS = 8
FIRST_LAYER_ACTIVATION_BITS = 8
LAST_LAYER_WEIGHT_BITS = 8
LAST_LAYER_ACTIVATION_BITS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or evaluate ResNet18 LNS4 on ImageNet-1k."
    )
    parser.add_argument(
        "--imagenet-root",
        type=str,
        default=DEFAULT_IMAGENET_ROOT,
        help="Path to the ImageNet root directory containing the train/ and val/ splits.",
    )
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--extra-epochs", type=int, default=DEFAULT_EXTRA_EPOCHS)
    parser.add_argument(
        "--calibration-epochs",
        type=int,
        default=DEFAULT_CALIBRATION_EPOCHS,
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        choices=["cpu", "cuda"],
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument(
        "--calibration-lr",
        type=float,
        default=DEFAULT_CALIBRATION_LR,
    )
    parser.add_argument("--eta-min", type=float, default=DEFAULT_ETA_MIN)
    parser.add_argument("--warmup-epochs", type=int, default=DEFAULT_WARMUP_EPOCHS)
    parser.add_argument(
        "--warmup-start-factor",
        type=float,
        default=DEFAULT_WARMUP_START_FACTOR,
    )
    parser.add_argument("--momentum", type=float, default=DEFAULT_MOMENTUM)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=DEFAULT_PREFETCH_FACTOR,
    )
    parser.add_argument(
        "--freeze-bn-epoch",
        type=int,
        default=DEFAULT_FREEZE_BN_EPOCH,
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default=DEFAULT_SCHEDULER,
        choices=["warmup_cosine"],
    )
    parser.add_argument(
        "--scale-approximation",
        type=str,
        default=DEFAULT_SCALE_APPROXIMATION,
        choices=[member.value for member in ScaleApproximation],
    )
    parser.add_argument(
        "--fixed-point-bits",
        type=int,
        default=DEFAULT_FIXED_POINT_BITS,
    )
    parser.add_argument("--lns-base", type=float, default=DEFAULT_LNS_BASE)
    parser.add_argument(
        "--lns-exponent-msb",
        type=int,
        default=DEFAULT_LNS_EXPONENT_MSB,
    )
    parser.add_argument(
        "--lns-exponent-lsb",
        type=int,
        default=DEFAULT_LNS_EXPONENT_LSB,
    )
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PERSISTENT_WORKERS,
    )
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PIN_MEMORY,
    )
    parser.add_argument(
        "--disable-lsq-scale-decay",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_DISABLE_LSQ_SCALE_DECAY,
        help="Disable weight decay on LSQ scale parameters.",
    )
    parser.add_argument(
        "--save-strategy",
        type=str,
        default=DEFAULT_SAVE_STRATEGY,
        choices=[member.value for member in SaveStrategy],
        help="Checkpoint policy during training.",
    )
    parser.add_argument(
        "--save-final-model-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable intermediate checkpoints and save only model-final.pt at the end.",
    )
    parser.add_argument(
        "--use-ddp",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_USE_DDP,
    )
    parser.add_argument("--master-addr", type=str, default=DEFAULT_MASTER_ADDR)
    parser.add_argument("--master-port", type=str, default=DEFAULT_MASTER_PORT)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Checkpoint path to resume training from.",
    )
    parser.add_argument(
        "--load-quantized-network",
        type=str,
        default=None,
        help="Model weights to load before evaluation or training.",
    )
    return parser.parse_args()


def resolve_num_workers(world_size: int) -> int:
    cpu_count = os.cpu_count() or TARGET_NUM_WORKERS * max(world_size, 1)
    if world_size <= 1:
        return min(TARGET_NUM_WORKERS, max(4, cpu_count - 2))
    workers_per_rank = max(4, (cpu_count - world_size) // world_size)
    return min(TARGET_NUM_WORKERS, workers_per_rank)


def validate_args(args: argparse.Namespace) -> None:
    total_epochs = args.epochs + args.extra_epochs
    if total_epochs < 1:
        raise ValueError("The total number of epochs must be at least 1.")
    if args.warmup_epochs < 0:
        raise ValueError("--warmup-epochs must be >= 0.")
    if args.warmup_epochs >= total_epochs:
        raise ValueError("--warmup-epochs must be strictly smaller than total epochs.")
    if args.calibration_epochs < 0:
        raise ValueError("--calibration-epochs must be >= 0.")
    if args.freeze_bn_epoch < 0:
        raise ValueError("--freeze-bn-epoch must be >= 0.")
    if args.fixed_point_bits < 1:
        raise ValueError("--fixed-point-bits must be >= 1.")
    if args.calibration_lr <= 0:
        raise ValueError("--calibration-lr must be > 0.")
    if args.lns_base <= 0:
        raise ValueError("--lns-base must be > 0.")
    if args.lns_exponent_msb < args.lns_exponent_lsb:
        raise ValueError("--lns-exponent-msb must be >= --lns-exponent-lsb.")


def build_lns_steps(args: argparse.Namespace) -> tuple[torch.Tensor, torch.Tensor]:
    activation_steps_full = lns_levels(
        base=args.lns_base,
        msb=args.lns_exponent_msb,
        lsb=args.lns_exponent_lsb,
        lns_sign_mode="positive",
        exponent_sign_mode="uint",
        include_zero=True,
    )
    if activation_steps_full.numel() < 3:
        raise ValueError(
            "The provided LNS parameters do not produce enough activation levels."
        )

    activation_steps = torch.cat(
        (activation_steps_full[:1], activation_steps_full[2:])
    )
    weight_steps = torch.cat((-activation_steps[1:].flip(0), activation_steps))
    return activation_steps, weight_steps


def resolve_scale_approximation(value: str) -> ScaleApproximation:
    return ScaleApproximation(value)


def resolve_save_strategy(args: argparse.Namespace) -> SaveStrategy:
    if args.save_final_model_only:
        return SaveStrategy.NO
    return SaveStrategy(args.save_strategy)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    total_epochs: int,
):
    if args.scheduler == "warmup_cosine":
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=args.warmup_start_factor,
            end_factor=1.0,
            total_iters=args.warmup_epochs,
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - args.warmup_epochs,
            eta_min=args.eta_min,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[args.warmup_epochs],
        )
    raise ValueError(f"Unsupported scheduler: {args.scheduler}")


def main(rank: int, world_size: int, args: argparse.Namespace):
    if args.use_ddp:
        ddp_setup(rank, world_size, args.master_addr, args.master_port)
    elif args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(0)

    device = torch.device(
        f"cuda:{rank}" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    trainer_device = device.type
    num_workers = resolve_num_workers(world_size if args.use_ddp else 1)
    total_epochs = args.epochs + args.extra_epochs

    args_training = TrainingArguments(
        output_dir=args.output_dir,
        num_epochs=total_epochs,
        save_strategy=resolve_save_strategy(args),
        overwrite_output_dir=False,
        amp=False,
        tqdm_steps=50,
        num_workers=num_workers,
        persistent_workers=args.persistent_workers and num_workers > 0,
        pin_memory=args.pin_memory,
        prefetch_factor=args.prefetch_factor if num_workers > 0 else None,
        epoch_calls={
            args.freeze_bn_epoch: (
                lambda: transforms_utils.freeze_batch_norm_stats(model.model)
            ),
        },
    )

    model = ResNet18(
        gpu_id=rank if device.type == "cuda" else 0,
        dataset_name=DatasetName.IMAGENET1K,
        batch_size=args.batch_size,
        dataset_root=args.imagenet_root,
        padding=0,
        pretrained=True,
        num_workers=args_training.num_workers,
        persistent_workers=args_training.persistent_workers,
        pin_memory=args_training.pin_memory,
        prefetch_factor=args_training.prefetch_factor,
    )

    activation_steps, weight_steps = build_lns_steps(args)

    model_config = create_model_config_with_edge_layers(
        default_weight_bits=weight_steps,
        default_activation_bits=activation_steps,
        first_layer_weight_bits=FIRST_LAYER_WEIGHT_BITS,
        first_layer_activation_bits=FIRST_LAYER_ACTIVATION_BITS,
        last_layer_weight_bits=LAST_LAYER_WEIGHT_BITS,
        last_layer_activation_bits=LAST_LAYER_ACTIVATION_BITS,
        bias_bits=32,
        affine_activations=True,
        per_channel_weights=True,
        fold_batch_norm=True,
        scale_approximation=resolve_scale_approximation(args.scale_approximation),
        fixed_point_bits=args.fixed_point_bits,
    )

    transforms_utils.quantize_model(model.model, model_config, inplace=True)
    if rank == 0:
        print(model.model)

    model.to_device(device)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(optimizer, args, total_epochs)

    trainer = Trainer(
        model,
        trainer_device,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        rank=rank,
        lr_scheduler=scheduler,
        args=args_training,
    )

    if args.disable_lsq_scale_decay:
        trainer.disable_weight_decay_for_lsq_parameters(
            include_scale=True,
            include_codebook=False,
            include_zero_point=False,
            weights_only=True,
        )

    if args.evaluate_only and args.resume_from_checkpoint is not None:
        raise ValueError(
            "--evaluate-only and --resume-from-checkpoint cannot be used together."
        )
    if (
        args.resume_from_checkpoint is not None
        and args.load_quantized_network is not None
    ):
        raise ValueError(
            "--resume-from-checkpoint and --load-quantized-network are mutually exclusive."
        )

    resume_from_checkpoint = None
    if args.resume_from_checkpoint is not None:
        resume_from_checkpoint = args.resume_from_checkpoint
        if rank == 0:
            print(f"Resuming training from checkpoint: {resume_from_checkpoint}")
    elif args.load_quantized_network is not None:
        if rank == 0:
            print(
                f"Loading quantized network weights from: {args.load_quantized_network}"
            )
        trainer.load_network(args.load_quantized_network)
    else:
        optimizer_calib = torch.optim.SGD(
            model.model.parameters(),
            lr=args.calibration_lr,
            momentum=args.momentum,
        )
        trainer.calibrate(
            optimizer_calib,
            num_epochs=args.calibration_epochs,
            tqdm_steps=50,
        )

    if args.evaluate_only:
        if rank == 0:
            print("Evaluation-only mode enabled. Skipping training.")
        trainer.evaluate()
    else:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        if rank == 0 and args.save_final_model_only:
            trainer.save_network(path=os.path.join(args.output_dir, "model-final.pt"))

    if rank == 0:
        trainer.evaluate()
        print(model.model)

    if args.use_ddp and torch.distributed.is_initialized():
        destroy_process_group()


if __name__ == "__main__":
    cli_args = parse_args()
    validate_args(cli_args)

    if cli_args.use_ddp:
        if cli_args.device != "cuda":
            raise ValueError("--use-ddp requires --device cuda.")
        world_size = torch.cuda.device_count()
        num_workers = resolve_num_workers(world_size)
        print("DDP: {}".format(world_size))
        print("Batch size per GPU: {}".format(cli_args.batch_size))
        print("Total effective batch size: {}".format(cli_args.batch_size * world_size))
        print("Data loader workers per rank: {}".format(num_workers))
        print("Prefetch factor per worker: {}".format(cli_args.prefetch_factor))
        if world_size < 2:
            raise RuntimeError("--use-ddp requires at least 2 CUDA devices.")
        mp.spawn(main, args=(world_size, cli_args), nprocs=world_size)
    else:
        main(rank=0, world_size=1, args=cli_args)
