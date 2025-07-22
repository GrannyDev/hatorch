"""pre-trained ResNet20 QAT with chosen int weights"""

import torch

from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.quantizers import LsqWeightsRscm, LsqWeights
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.utils import ModelQuantizer, QuantizeConfig
from hatorch.train.callbacks import LogParametersHistogramCallback

EPOCHS = 20
DEVICE = "cuda"
LR = 0.01
BATCH_SIZE = 128

# List of callbacks to be used during training
# LogParametersHistogramCallback: on each log event, record histograms of model parameters
CALLBACKS = [LogParametersHistogramCallback()]


TARGETS = torch.tensor(
    [-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19],
    dtype=torch.float,
).to(DEVICE)
LSQ_BITS = 8


def main():
    model = ResNet20(pretrained=True, is_cifar_100=True)
    model.to_device(DEVICE)

    # CIFAR100
    dataset = CIFAR100(BATCH_SIZE, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize to INT8 and RSCM8
    quantizer = ModelQuantizer(
        model,
        linear_quantizers=QuantizeConfig(weight=LsqWeightsRscm(TARGETS, DEVICE)),
        conv_quantizers=QuantizeConfig(weight=LsqWeightsRscm(TARGETS, DEVICE)),
        first_layer_quantizers=QuantizeConfig(weight=LsqWeights(LSQ_BITS, DEVICE)),
        last_layer_quantizers=QuantizeConfig(weight=LsqWeights(LSQ_BITS, DEVICE)),
    )

    # Quantize model
    quantizer.quantize_model()

    loss_fn = torch.nn.CrossEntropyLoss()
    # ! Create optimizer after quantizer !
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR)

    args = TrainingArguments(
        output_dir="examples_log/ResNet20/RSCM8",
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
