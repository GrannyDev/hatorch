import torch

from hatorch.datasets import MNIST
from hatorch.models import Lenet
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.quantizers import Generic
from hatorch.utils import ModelQuantizer, QuantizeConfig

DEVICE = "cuda"
EPOCHS = 20
BATCH_SIZE = 64
LR = 0.001
OPTIMIZER_CLASS = torch.optim.SGD

# LNS quantization
LEVELS = torch.Tensor(
    [
        -1.0,
        -0.8,
        -0.4,
        -0.2,
        -0.1,
        -0.075,
        -0.050,
        -0.025,
        0,
        0.025,
        0.050,
        0.075,
        0.1,
        0.2,
        0.4,
        0.8,
    ]
).to(DEVICE)


def main():
    model = Lenet(False)
    model.to_device(DEVICE)

    # Dataset
    dataset = MNIST(BATCH_SIZE)
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize
    model_quantizer = ModelQuantizer(
        model,
        linear_quantizers=QuantizeConfig(weight=Generic(levels=LEVELS, device=DEVICE)),
        conv_quantizers=QuantizeConfig(weight=Generic(levels=LEVELS, device=DEVICE)),
        first_layer_quantizers=QuantizeConfig(
            weight=Generic(levels=LEVELS, device=DEVICE)
        ),
        last_layer_quantizers=QuantizeConfig(
            weight=Generic(levels=LEVELS, device=DEVICE)
        ),
    )
    model_quantizer.quantize_model()

    # Hyperparameters
    optimizer = OPTIMIZER_CLASS(model.model.parameters(), lr=LR)
    loss_fn = torch.nn.CrossEntropyLoss()

    # Train
    args = TrainingArguments(
        output_dir="RB_EXP_DATA/lenet/GENERIC-W4-SCRATCH-SGD",
        num_epochs=EPOCHS,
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
    )

    trainer.train()


if __name__ == "__main__":
    main()
