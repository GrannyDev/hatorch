"""Lenet QAT in LNS from scratch"""

import torch

from hatorch.datasets import MNIST
from hatorch.models import Lenet
from hatorch.quantizers import LNS1
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.utils import ModelQuantizer, QuantizeConfig
from hatorch.train.callbacks import LogParametersHistogramCallback

EPOCHS = 10
DEVICE = "cuda"
LR = 0.001
BATCH_SIZE = 256

# List of callbacks to be used during training
# LogParametersHistogramCallback: on each log event, record histograms of model parameters
CALLBACKS = [LogParametersHistogramCallback()]


def main():
    """
    Training a quantized LeNet model on MNIST using LNS quantization.

    This function performs the following steps:
      1. Instantiates the LeNet model
      2. Loads and splits the MNIST dataset into training and validation sets.
      3. Configures 4-bit Logarithmic Number System (LNS) quantizers for all layers
         (linear, convolutional, first, and last) with specified base, MSB, and LSB.
      4. Applies the quantization configuration to the model parameters.
      5. Sets up training arguments (output directory, epochs, and checkpoint strategy).
      6. Instantiates a Trainer with the model, data loaders, optimizer, loss,
         and histogram logging callback.
      7. Executes the training loop

    After training, launch TensorBoard to visualize training metrics and histograms:
        tensorboard --logdir examples_log/Lenet/
    """
    model = Lenet(pretrained=False)
    model.to_device(DEVICE)

    # Load MNIST dataset: images of handwritten digits from 0 to 9.
    # The images are normalized to have pixel values between 0 and 1.
    dataset = MNIST(BATCH_SIZE)
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize to LNS(2, 1, -1) (4 bits)
    base_lns = 2.0
    msb_lns = 1
    lsb_lns = -1

    # Create a QuantizeConfig for each part of the network:
    #   - linear_quantizers: applied to fully-connected layers
    #   - conv_quantizers: applied to convolutional layers
    #   - first_layer_quantizers: applied to the input layer
    #   - last_layer_quantizers: applied to the output layer
    # Each QuantizeConfig wraps an LNS1 quantizer instance.
    # In this example, only weights are quantized
    quantizer = ModelQuantizer(
        model,
        linear_quantizers=QuantizeConfig(
            weight=LNS1(base=base_lns, msb=msb_lns, lsb=lsb_lns, device=DEVICE)
        ),
        conv_quantizers=QuantizeConfig(
            weight=LNS1(base=base_lns, msb=msb_lns, lsb=lsb_lns, device=DEVICE)
        ),
        first_layer_quantizers=QuantizeConfig(
            weight=LNS1(base=base_lns, msb=msb_lns, lsb=lsb_lns, device=DEVICE)
        ),
        last_layer_quantizers=QuantizeConfig(
            weight=LNS1(base=base_lns, msb=msb_lns, lsb=lsb_lns, device=DEVICE)
        ),
    )

    # Quantize model
    quantizer.quantize_model()

    # Hyperparameters
    loss_fn = torch.nn.CrossEntropyLoss()
    # ! Create optimizer after quantizer !
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR)

    args = TrainingArguments(
        output_dir="examples_log/Lenet/LNS",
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
        callbacks=CALLBACKS,
    )

    # Execute training
    trainer.train()

    # See training loss, validation loss, top-1 and top-5 accuracy during training with:
    # tensorboard --logdir examples_log/Lenet/


if __name__ == "__main__":
    main()
