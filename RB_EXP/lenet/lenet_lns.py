import torch

from hatorch.datasets import MNIST
from hatorch.models import Lenet
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.quantizers import LNS1
from hatorch.utils import ModelQuantizer, QuantizeConfig

DEVICE = "cuda"
EPOCHS = 20
BATCH_SIZE = 64
LR = 0.001
OPTIMIZER_CLASS = torch.optim.Adam

# LNS quantization
BASE = 2.0
LSB = -1
MSB = 1


def main():
    model = Lenet(False)
    model.to_device(DEVICE)

    # Dataset
    dataset = MNIST(BATCH_SIZE)
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize
    model_quantizer = ModelQuantizer(
        model,
        linear_quantizers=QuantizeConfig(
            weight=LNS1(base=BASE, msb=MSB, lsb=LSB, device=DEVICE)
        ),
        conv_quantizers=QuantizeConfig(
            weight=LNS1(base=BASE, msb=MSB, lsb=LSB, device=DEVICE)
        ),
        first_layer_quantizers=QuantizeConfig(
            weight=LNS1(base=BASE, msb=MSB, lsb=LSB, device=DEVICE)
        ),
        last_layer_quantizers=QuantizeConfig(
            weight=LNS1(base=BASE, msb=MSB, lsb=LSB, device=DEVICE)
        ),
    )
    model_quantizer.quantize_model()

    # Hyperparameters
    optimizer = OPTIMIZER_CLASS(model.model.parameters(), lr=LR)
    loss_fn = torch.nn.CrossEntropyLoss()

    # Train
    args = TrainingArguments(
        output_dir="RB_EXP_DATA/lenet/LNS-W4-SCRATCH-ADAM",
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
