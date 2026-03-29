"""VGG11-BN CIFAR100 QAT example with late PoT scale switching."""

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
from hatorch.transforms.config import create_model_config_with_edge_layers, manual_weight_bits
from hatorch.quantizers.lsq import ScaleApproximation

torch.backends.cudnn.benchmark = True

EPOCHS = 50
CALIBRATION_EPOCHS = 1
DEVICE = "cuda"
LR = 0.001
BATCH_SIZE = 256
NUM_WORKERS = 8
PERSISTENT_WORKERS = True
PIN_MEMORY = True
PREFETCH_FACTOR = 8
LSQ_BITS = 4
FREEZE_SCALE_EPOCH = None
FREEZE_BN_EPOCH = 20
DISABLE_LSQ_SCALE_AND_CODEBOOK_DECAY = False
NU_STEPS = torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float)

# First and last layer configuration
FIRST_LAYER_WEIGHT_BITS = 8
FIRST_LAYER_ACTIVATION_BITS = 8
LAST_LAYER_WEIGHT_BITS = 8
LAST_LAYER_ACTIVATION_BITS = 8

OUTPUT_DIR = "examples_log/VGG/11BNQATTEST_DUMP"
EVALUATE_ONLY = False
RESUME_FROM_CHECKPOINT = False
CHECKPOINT_PATH = "/home/smith/PycharmProjects/hatorch/examples/examples_log/VGG/11BNQATTEST/checkpoint-2.pt"
LOAD_QUANTIZED_NETWORK = False
QUANTIZED_NETWORK_PATH = "/home/smith/PycharmProjects/hatorch/examples/examples_log/VGG/11BNQATTEST/model-45.pt"


def main():
    # enable_full_determinism(42)

    device = torch.device(
        DEVICE if DEVICE == "cuda" and torch.cuda.is_available() else "cpu"
    )
    trainer_device = device.type

    model = VGG(
        gpu_id=0,
        batch_norm=True,
        nb_layers=11,
        dataset_name=DatasetName.CIFAR100,
        batch_size=BATCH_SIZE,
        padding=0,
        pretrained=True,
        num_workers=NUM_WORKERS,
        persistent_workers=PERSISTENT_WORKERS,
        pin_memory=PIN_MEMORY,
        prefetch_factor=PREFETCH_FACTOR,
    )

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
        num_epochs=EPOCHS,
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

    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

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
        scale_approximation=ScaleApproximation.NONE,
        fixed_point_bits=8,
    )

    print(sum(p.numel() for p in model.model.parameters()))

    transforms_utils.quantize_model(model.model, model_config, inplace=True)
    print(model.model)

    model.to_device(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    cosine_scheduler = CosineAnnealingLR(optimizer, EPOCHS)

    trainer = Trainer(
        model,
        trainer_device,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        lr_scheduler=cosine_scheduler,
        args=args,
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
        print(f"Resuming training from checkpoint: {resume_from_checkpoint}")
    elif LOAD_QUANTIZED_NETWORK:
        if not QUANTIZED_NETWORK_PATH:
            raise ValueError(
                "QUANTIZED_NETWORK_PATH must be set when LOAD_QUANTIZED_NETWORK=True."
            )
        print(f"Loading quantized network weights from: {QUANTIZED_NETWORK_PATH}")
        trainer.load_network(QUANTIZED_NETWORK_PATH)
    else:
        optimizer_calib = torch.optim.SGD(model.model.parameters(), lr=0.0001, momentum=0.9)
        trainer.calibrate(optimizer_calib, num_epochs=CALIBRATION_EPOCHS, tqdm_steps=50)

    if EVALUATE_ONLY:
        print("Evaluation-only mode enabled. Skipping training.")
        trainer.evaluate()
    else:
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


if __name__ == "__main__":
    main()
