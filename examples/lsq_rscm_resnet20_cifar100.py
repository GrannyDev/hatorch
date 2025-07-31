"""pre-trained ResNet20 QAT with int weights & activations"""

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from activations.lsq_uniform_activations import LsqUniformActivations
from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.train.callbacks import LogParametersHistogramCallback
from hatorch.utils import ModelQuantizer, QuantizeConfig
from hatorch.quantizers import LsqNonUniformWeights, LsqUniformWeights
from train.callbacks import LogLSQScaleCallback

EPOCHS = 20
DEVICE = "cuda"
LR = 0.01
BATCH_SIZE = 256
LSQ_BITS = 4
TARGETS = torch.tensor(
    [-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19],
    dtype=torch.float,
).to(DEVICE)

# List of callbacks to be used during training
# LogParametersHistogramCallback: on each log event, record histograms of model parameters
CALLBACKS = [LogParametersHistogramCallback(), LogLSQScaleCallback()]

def main():
    model = ResNet20(True, True)

    # CIFAR100
    dataset = CIFAR100(BATCH_SIZE, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize weights and activations to INT4 and INT8 depending on layer
    quantizer = ModelQuantizer(
        model,
        QuantizeConfig(activation=LsqUniformActivations(LSQ_BITS), weight=LsqNonUniformWeights(TARGETS)),
        QuantizeConfig(activation=LsqUniformActivations(LSQ_BITS), weight=LsqNonUniformWeights(TARGETS)),
        QuantizeConfig(activation=LsqUniformActivations(8), weight=LsqUniformWeights(8)),
        QuantizeConfig(activation=LsqUniformActivations(8), weight=LsqUniformWeights(8))
    )
    quantizer.quantize_model()
    # Move model after quantization to move additional buffers to the device
    model.to_device(DEVICE)

    loss_fn = torch.nn.CrossEntropyLoss()
    # ! Create optimizer after quantizer !
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR, momentum=0.67, nesterov=True)
    scheduler = CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-5)

    args = TrainingArguments(
        output_dir="examples_log/ResNet20/RSCMW4_INTA4",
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
