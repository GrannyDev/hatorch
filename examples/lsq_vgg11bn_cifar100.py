"""untrained VGG11-CIFAR100 QAT with int weights & activations"""

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from hatorch.datasets import DatasetName
from hatorch.quantizers import LsqUniformActivations
from hatorch.datasets import CIFAR100
from hatorch.models import VGG
from hatorch.quantizers import LsqUniformWeights
from hatorch.utils import ModelQuantizer, QuantizeConfig
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.train.callbacks import LogParametersHistogramCallback

EPOCHS = 20
DEVICE = "cuda"
LR = 0.01
BATCH_SIZE = 256
LSQ_BITS = 4

# List of callbacks to be used during training
# LogParametersHistogramCallback: on each log event, record histograms of model parameters
CALLBACKS = [LogParametersHistogramCallback()]

def main():
    model = VGG(True, 11, DatasetName.CIFAR10, BATCH_SIZE, 0, pretrained=True)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

    # Quantize weights and activations to INT4 and INT8 depending on layer
    quantizer = ModelQuantizer(
        model,
        QuantizeConfig(activation=LsqUniformActivations(LSQ_BITS), weight=LsqUniformWeights(LSQ_BITS)),
        QuantizeConfig(activation=LsqUniformActivations(LSQ_BITS), weight=LsqUniformWeights(LSQ_BITS)),
        QuantizeConfig(activation=LsqUniformActivations(8), weight=LsqUniformWeights(8)),
        QuantizeConfig(activation=LsqUniformActivations(8), weight=LsqUniformWeights(8))
    )
    # quantizer.quantize_model()
    # Move model after quantization to move additional buffers to the device
    model.to_device(DEVICE)

    loss_fn = torch.nn.CrossEntropyLoss()
    # ! Create optimizer after quantizer !
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR, momentum=0.67, nesterov=True)
    scheduler = CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-5)

    args = TrainingArguments(
        output_dir="examples_log/ResNet20/INTW4_INTA4",
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.BEST,
        overwrite_output_dir=True,
        amp=True,
        seed=42,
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
        callbacks=CALLBACKS,
    )

    # Execute training
    trainer.train()

    # See training loss, validation loss, top-1 and top-5 accuracy during training with:
    # tensorboard --logdir examples_log/ResNet20/

if __name__ == "__main__":
    main()
