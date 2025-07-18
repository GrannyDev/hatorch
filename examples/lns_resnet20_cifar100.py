"""pre-trained ResNet20 QAT in LNS"""

import torch

from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.quantizers import lns1_zero_emulation
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.utils import ModelQuantizer, QuantizeConfig
from hatorch.train.callbacks import LogParametersHistogramCallback

EPOCHS = 20
DEVICE = "cuda"
LR = 0.001
BATCH_SIZE = 128

# List of callbacks to be used during training
# LogParametersHistogramCallback: on each log event, record histograms of model parameters
CALLBACKS = [LogParametersHistogramCallback()]


def main():
    model = ResNet20(pretrained=True, is_cifar_100=True)
    model.to_device(DEVICE)

    # CIFAR100
    dataset = CIFAR100(BATCH_SIZE, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize to LNS1(4.5198, 1, -1) (4 bits)
    lsb_lns = -1
    lsb_sfix = -6

    print(
        "Quantizing ResNet20 weights in ",
        lns1_zero_emulation(lsb_lns, lsb_sfix, DEVICE),
    )  # LNS1(4.5198, 1, -1)

    # Create a QuantizeConfig for each part of the network:
    #   - linear_quantizers: applied to fully-connected layers
    #   - conv_quantizers: applied to convolutional layers
    #   - first_layer_quantizers: applied to the input layer
    #   - last_layer_quantizers: applied to the output layer
    # In this example, only weights are quantized
    quantizer = ModelQuantizer(
        model,
        linear_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(lsb_lns, lsb_sfix, DEVICE)
        ),
        conv_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(lsb_lns, lsb_sfix, DEVICE)
        ),
        first_layer_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(lsb_lns, lsb_sfix, DEVICE)
        ),
        last_layer_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(lsb_lns, lsb_sfix, DEVICE)
        ),
    )

    # Quantize model
    quantizer.quantize_model()

    # Hyperparameters
    loss_fn = torch.nn.CrossEntropyLoss()
    # ! Create optimizer after quantizer !
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR)

    args = TrainingArguments(
        output_dir="examples_log/ResNet20/LNS-OPT",
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.BEST,
        overwrite_output_dir=True,
        amp=True,
    )

    trainer = Trainer(
        model,
        DEVICE,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        args=args,
        callbacks=CALLBACKS,
    )

    # Execute training
    trainer.train()

    # See training loss, validation loss, top-1 and top-5 accuracy during training with:
    # tensorboard --logdir examples_log/ResNet20/


if __name__ == "__main__":
    main()
