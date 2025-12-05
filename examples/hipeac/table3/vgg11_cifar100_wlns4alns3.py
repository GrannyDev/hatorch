"""untrained VGG11-CIFAR100 QAT with int weights & activations"""

import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, CosineAnnealingLR, SequentialLR

from hatorch.datasets import DatasetName
from hatorch.models import VGG
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
    LoggingStrategy
)
from hatorch.train.utils import enable_full_determinism
from hatorch.transforms import utils as transforms_utils
from hatorch.transforms.config import ModelQuantConfig, mixed_precision_config, create_model_config_with_edge_layers
from hatorch.quantizers.lsq import ScaleApproximation

EPOCHS = 100
DEVICE = "cuda"
LR = 0.005
BATCH_SIZE = 128
LSQ_BITS = 4

# LNS(2.0,1,-1) (4 bits)
# Weights
# Zero included
LNS_W = torch.tensor([-1.0000000000000000, -0.7071067690849304, -0.5000000000000000,
        -0.3535533845424652, -0.2500000000000000, -0.1767766922712326,
        -0.1250000000000000,  0.0000000000000000,  0.1250000000000000,
         0.1767766922712326,  0.2500000000000000,  0.3535533845424652,
         0.5000000000000000,  0.7071067690849304,  1.0000000000000000], dtype=torch.float).to(DEVICE)
# LNS(2.0,1,-1) (3 bits)
# Activations
# Zero included
LNS_A = torch.tensor([0.0000000000000000, 0.1250000000000000, 0.1767766922712326,
        0.2500000000000000, 0.3535533845424652, 0.5000000000000000,
        0.7071067690849304, 1.0000000000000000], dtype=torch.float).to(DEVICE)

# First and last layer configuration
FIRST_LAYER_WEIGHT_BITS = 8  # Higher precision for first layer weights
FIRST_LAYER_ACTIVATION_BITS = 8  # Higher precision for first layer activations
LAST_LAYER_WEIGHT_BITS = 8  # Higher precision for last layer weights
LAST_LAYER_ACTIVATION_BITS = 8  # Higher precision for last layer activations

def main():
    # Set seed BEFORE any model operations

    model = VGG(True, 11, DatasetName.CIFAR100, BATCH_SIZE, 0, pretrained=True)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()
    # print(model.model)

    # qat config - Option 1: Using the convenience function
    model_config = create_model_config_with_edge_layers(
        default_weight_bits=LNS_W,
        default_activation_bits=LNS_A,
        first_layer_weight_bits=FIRST_LAYER_WEIGHT_BITS,
        first_layer_activation_bits=FIRST_LAYER_ACTIVATION_BITS,
        last_layer_weight_bits=LAST_LAYER_WEIGHT_BITS,
        last_layer_activation_bits=LAST_LAYER_ACTIVATION_BITS,
        bias_bits=32,
        affine_activations=True,
        per_channel_weights=True,
        # Scale approximation options:
        # - ScaleApproximation.NONE: Exact scales (default, best accuracy)
        # - ScaleApproximation.POWER_OF_TWO: Round to power of 2 (hardware-friendly)
        # - ScaleApproximation.FIXED_POINT: Fixed-point with configurable precision
        scale_approximation=ScaleApproximation.NONE,
        fixed_point_bits=32,  # Only used if scale_approximation=FIXED_POINT
    )
    
    print(model.model)
    transforms_utils.quantize_model(model.model, model_config, inplace=True)
    # transforms_utils.print_quantization_summary(model.model)
    print(model.model)

    # Move model to device before calibration
    model.to_device(DEVICE)

    # print(model.model)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, EPOCHS)

    args = TrainingArguments(
        output_dir="examples_log/VGG/11BNQAT",
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.NO,
        overwrite_output_dir=True,
        amp=False,
        tqdm_steps=200,
    )

    trainer = Trainer(
        model,
        DEVICE,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        lr_scheduler=scheduler,
        args=args,
    )

    # LSQ+ requires a few calibration epochs to initialize scale and zero-point parameters
    # The calibration is ultra sensitive to learning rate at very low bit-widths
    # Prefer a very low LR for very low bit-width calibration if training diverges
    optimizer_calib = torch.optim.SGD(model.model.parameters(), lr=0.0001, momentum=0.9)
    trainer.calibrate(optimizer_calib, num_epochs=1, tqdm_steps=50)

    # Execute training
    trainer.train()
    trainer.evaluate()

    print(model.model)

if __name__ == "__main__":
    main()
