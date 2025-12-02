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
from hatorch.transforms.config import uniform_8bit_config, ModelQuantConfig, mixed_precision_config
from hatorch.quantizers.base import BaseQuantizer

EPOCHS = 5
DEVICE = "cuda"
LR = 0.001
BATCH_SIZE = 128
LSQ_BITS = 3

def main():
    # Set seed BEFORE any model operations
    enable_full_determinism(42)

    model = VGG(True, 11, DatasetName.CIFAR100, BATCH_SIZE, 0, pretrained=True)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()
    # print(model.model)

    # qat config
    layer_config = mixed_precision_config(
        weight_bits=LSQ_BITS,
        activation_bits=LSQ_BITS,
        quantize_bias=False,
        affine_activations=True,
        per_channel_weights=False
    )
    model_config = ModelQuantConfig(default_config=layer_config)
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
        amp=True,
        tqdm_steps=50,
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
    optimizer_calib = torch.optim.SGD(model.model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    trainer.calibrate(optimizer_calib, num_epochs=1, tqdm_steps=50)

    # Execute training
    trainer.train()
    trainer.evaluate()

    print(model.model)

if __name__ == "__main__":
    main()
