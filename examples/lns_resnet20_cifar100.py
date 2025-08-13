"""pre-trained ResNet20 QAT in LNS"""

import torch

from hatorch.datasets import DatasetName
from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.quantizers import lns1_zero_emulation
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.train.callbacks import LogParametersHistogramCallback
from hatorch.utils import ModelQuantizer, QuantizeConfig

EPOCHS = 20
DEVICE = "cuda"
LR = 0.001
BATCH_SIZE = 128

# List of callbacks to be used during training
# LogParametersHistogramCallback: on each log event, record histograms of model parameters
CALLBACKS = [LogParametersHistogramCallback()]


def main():
    model = ResNet20(DatasetName.CIFAR100, BATCH_SIZE, 0, pretrained=True)
    model.to_device(DEVICE)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

    # Quantize to LNS1(4.5198, 1, -1) (4 bits)
    lsb_lns = -1
    lsb_sfix = -6

    print(
        "Quantizing ResNet20 weights in ",
        lns1_zero_emulation(lsb_lns, lsb_sfix),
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
            weight=lns1_zero_emulation(lsb_lns, lsb_sfix)
        ),
        conv_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(lsb_lns, lsb_sfix)
        ),
        first_layer_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(lsb_lns, lsb_sfix)
        ),
        last_layer_quantizers=QuantizeConfig(
            weight=lns1_zero_emulation(lsb_lns, lsb_sfix)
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
