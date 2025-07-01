import torch

from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.quantizers import LNS1, lns1_zero_emulation
from hatorch.utils import ModelQuantizer, QuantizeConfig

DEVICE = "cuda"
EPOCHS = 20
BATCH_SIZE = 256
LR = 0.001
OPTIMIZER_CLASS = torch.optim.Adam

# LNS quantization
BASE = 2.0
MSB_LNS = 1  # implicit
LSB_LNS = -1
MSB_SFIX = 1  # implicit
LSB_SFIX = -6


def main():
    model = ResNet20(pretrained=True, is_cifar_100=True)
    model.to_device(DEVICE)

    # CIFAR100
    dataset = CIFAR100(BATCH_SIZE, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize
    # LNS1(4.5198, 1, -1)
    model_quantizer = ModelQuantizer(
        model,
        linear_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(LSB_LNS, LSB_SFIX, DEVICE)
        ),
        conv_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(LSB_LNS, LSB_SFIX, DEVICE)
        ),
        first_layer_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(LSB_LNS, LSB_SFIX, DEVICE)
        ),
        last_layer_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(LSB_LNS, LSB_SFIX, DEVICE)
        ),
    )
    model_quantizer.quantize_model()

    # Hyperparameters
    optimizer = OPTIMIZER_CLASS(model.model.parameters(), lr=LR)
    lr_scheduler = None
    loss_fn = torch.nn.CrossEntropyLoss()

    # Train
    args = TrainingArguments(
        output_dir="RB_EXP_DATA/resnet20/LNS*-W4-ADAM",
        num_epochs=EPOCHS,
        eval_on_start=False,
        save_strategy=SaveStrategy.BEST,
        amp=False,
        log_parameters=True,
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
    )

    trainer.train()


if __name__ == "__main__":
    main()
