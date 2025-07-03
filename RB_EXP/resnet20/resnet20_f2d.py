import torch

from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.quantizers import Generic
from hatorch.utils import ModelQuantizer, QuantizeConfig

DEVICE = "cuda"
EPOCHS = 20
BATCH_SIZE = 128
LR = 0.001
OPTIMIZER_CLASS = torch.optim.SGD

NICE_GAUSSIAN = torch.Tensor(
    [
        -2.0,
        -1.6,
        -1.25,
        -0.9,
        -0.6,
        -0.4,
        -0.2,
        -0.1,
        0,
        0.1,
        0.2,
        0.4,
        0.6,
        0.9,
        1.25,
        1.6,
    ]
).to(DEVICE)


LEVELS = NICE_GAUSSIAN


def main():
    model = ResNet20(pretrained=True, is_cifar_100=True)
    model.to_device(DEVICE)

    # CIFAR100
    dataset = CIFAR100(BATCH_SIZE, (32, 32))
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
    lr_scheduler = None
    loss_fn = torch.nn.CrossEntropyLoss()

    # Train
    args = TrainingArguments(
        output_dir="RB_EXP_DATA/resnet20/GAUSSIAN-W4-SGD",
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
