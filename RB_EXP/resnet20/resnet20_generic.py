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

CUSTOM_1 = torch.Tensor(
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

# LNS1(4.5198, 1, -1)
LNS_OPT = torch.Tensor(
    [
        -1.0,
        -0.4703708407414463,
        -0.22124872781981503,
        -0.10406895011758181,
        -0.048950999561886595,
        -0.023025122819058767,
        -0.010830346378575733,
        -0.005094279131611745,
        0.0,
        0.005094279131611745,
        0.010830346378575733,
        0.023025122819058767,
        0.048950999561886595,
        0.10406895011758181,
        0.22124872781981503,
        0.4703708407414463,
        1.0,
    ]
).to(DEVICE)

# LNS1(2.0, 1, -1)
LNS = torch.Tensor(
    [
        -1.0,
        -0.7071067811865476,
        -0.5,
        -0.3535533905932738,
        -0.25,
        -0.1767766952966369,
        -0.125,
        -0.08838834764831845,
        0.0,
        0.08838834764831845,
        0.125,
        0.1767766952966369,
        0.25,
        0.3535533905932738,
        0.5,
        0.7071067811865476,
        1.0,
    ]
).to(DEVICE)

# LNS1(2.0, 1, -1) - 0.125
LNS_SHIFTED = torch.Tensor(
    [
        -1.125,
        -0.83210677,
        -0.625,
        -0.47855338,
        -0.375,
        -0.30177671,
        -0.25,
        -0.21338835,
        -0.125,
        -0.03661165,
        0.0,
        0.05177669,
        0.125,
        0.22855338,
        0.375,
        0.58210677,
        0.875,
    ]
).to(DEVICE)


LEVELS = LNS_SHIFTED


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
        output_dir="RB_EXP_DATA/resnet20/LNS-SHIFT-W4-SGD",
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
