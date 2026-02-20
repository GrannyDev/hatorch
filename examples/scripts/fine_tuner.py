"""untrained VGG11-CIFAR100 QAT with int weights & activations"""

from functools import partial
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
from hatorch.transforms.config import create_model_config_with_edge_layers
from hatorch.quantizers.lsq import ScaleApproximation
from hatorch.models import ResNet20, ResNet56

EPOCHS = 10
BATCH_SIZE = 128
DEVICE = "cuda"
OUTPUT_DIR = "results/RESNET20/"
LSQ_BITS = 4
FREEZE_SCALE_EPOCH = 32
NU_STEPS = torch.tensor([-10, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 11], dtype=torch.float).to(DEVICE)

# First and last layer configuration
FIRST_LAYER_WEIGHT_BITS = 8  # Higher precision for first layer weights
FIRST_LAYER_ACTIVATION_BITS = 8  # Higher precision for first layer activations
LAST_LAYER_WEIGHT_BITS = 8  # Higher precision for last layer weights
LAST_LAYER_ACTIVATION_BITS = 8  # Higher precision for last layer activations

def main():
    # Set seed BEFORE any model operations
    # enable_full_determinism(42)

    model = ResNet20(DatasetName.CIFAR100, BATCH_SIZE, 0, pretrained=True)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

    model_config = create_model_config_with_edge_layers(
        default_weight_bits=NU_STEPS,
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

    # Move model to device before calibration
    model.to_device(DEVICE)

    # transforms_utils.freeze_batch_norm_stats(model.model)
    transforms_utils.freeze_lsq_scales_and_set_power_of_two(model.model)

    # print(model.model)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
    constant_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.00001,
        end_factor=0.00001,
        total_iters=EPOCHS,
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.NO,
        overwrite_output_dir=False,
        amp=False,
        tqdm_steps=50,
    )

    trainer = Trainer(
        model,
        DEVICE,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        lr_scheduler=constant_scheduler,
        args=args,
    )

    trainer.load_network("/home/smith/PycharmProjects/hatorch/examples/results/RESNET20_TEST/model-39.pt")

    # Execute training
    trainer.train()
    trainer.evaluate()

if __name__ == "__main__":
    main()
