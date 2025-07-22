import torch

from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.train.callbacks import LogParametersHistogramCallback
from hatorch.quantizers import Step
from hatorch.utils import ModelQuantizer, QuantizeConfig

import constants

BASE_DIR = "NEW_RB_EXP_DATA/resnet20"
DEVICE = "cuda"
EPOCHS = 50
BATCH_SIZE = 128
LR = 0.001
OPTIMIZER_CLASS = torch.optim.SGD
CALLBACKS = [LogParametersHistogramCallback()]


def full_exp(levels: torch.Tensor, output_dir: str):
    model = ResNet20(pretrained=True, is_cifar_100=True)
    model.to_device(DEVICE)

    # CIFAR100
    dataset = CIFAR100(BATCH_SIZE, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize
    model_quantizer = ModelQuantizer(
        model,
        linear_quantizers=QuantizeConfig(weight=Step(levels=levels, device=DEVICE)),
        conv_quantizers=QuantizeConfig(weight=Step(levels=levels, device=DEVICE)),
        first_layer_quantizers=QuantizeConfig(
            weight=Step(levels=levels, device=DEVICE)
        ),
        last_layer_quantizers=QuantizeConfig(weight=Step(levels=levels, device=DEVICE)),
    )
    model_quantizer.quantize_model()

    # Hyperparameters
    optimizer = OPTIMIZER_CLASS(model.model.parameters(), lr=LR)
    lr_scheduler = None
    loss_fn = torch.nn.CrossEntropyLoss()

    # Train
    args = TrainingArguments(
        output_dir=output_dir,
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.BEST,
        overwrite_output_dir=True,
    )

    trainer = Trainer(
        model,
        DEVICE,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        args=args,
        lr_scheduler=lr_scheduler,
        callbacks=CALLBACKS,
    )

    trainer.train()


def main():
    runs = [
        (constants.LNS_2_1_1, f"{BASE_DIR}/LNS_2_1_1-SGD"),
        (constants.LNS_OPTB_1_1, f"{BASE_DIR}/LNS_OPTB_1_1-SGD"),
        (constants.CUSTOM_1, f"{BASE_DIR}/CUSTOM1-SGD"),
        (constants.SCALED_LNS_2_1_1, f"{BASE_DIR}/SCALED_LNS_2_1_1-SGD"),
    ]

    for levels, output_dir in runs:
        levels = levels.to(DEVICE)
        full_exp(levels, output_dir)


if __name__ == "__main__":
    main()
