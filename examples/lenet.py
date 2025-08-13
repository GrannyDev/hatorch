"""Lenet training example from scratch"""

import torch

from hatorch.datasets import DatasetName
from hatorch.datasets import MNIST
from hatorch.models import Lenet
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.train.callbacks import LogGradCallback, LogParametersHistogramCallback


EPOCHS = 10
DEVICE = "cuda"
LR = 0.001
BATCH_SIZE = 256


# List of callbacks to be used during training
# LogParametersHistogramCallback: on each log event, record histograms of model parameters
# LogGradCallback: on each log event, record gradient of model parameters
CALLBACKS = [LogParametersHistogramCallback(), LogGradCallback()]


def main():
    """
    Main function to train a LeNet model on the MNIST dataset.

    This function performs the following steps:
    1. Initializes the LeNeT model.
    2. Moves the model to the GPU.
    3. Loads the MNIST dataset and splits it into training and validation loaders.
    4. Defines the optimization algorithm (Adam) and loss function (CrossEntropyLoss).
    5. Sets up training arguments including output directory, number of epochs, save strategy.
    6. Trains the model using the Trainer class from HATORCH framework.
    """
    model = Lenet(DatasetName.MNIST, BATCH_SIZE, 0, pretrained=False)
    model.to_device(DEVICE)

    # Load MNIST dataset
    # 60,000 training images and 10,000 validation images of handwritten digits from 0 to 9.
    # The images are normalized to have pixel values between 0 and 1.
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

    # Hyperparameters
    optimizer = torch.optim.Adam(model.model.parameters(), lr=LR)
    loss_fn = torch.nn.CrossEntropyLoss()

    # TrainingArguments encapsulates the training configuration. It includes:
    # - output_dir: Directory to save results during training.
    # - num_epochs: Number of times to iterate over the dataset (training loop).
    # - save_strategy: Strategy for saving model weights.
    #   Here, it's set to 'BEST' which saves only the best model found during training.
    # - overwrite_output_dir: Whether to overwrite the output directory with new results.
    args = TrainingArguments(
        output_dir="examples_log/Lenet/FP32",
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
