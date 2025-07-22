import torch

from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.quantizers import Generic, Step
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.utils import ModelQuantizer, QuantizeConfig

EPOCHS = 20
DEVICE = "cuda"
LR = 0.001
BATCH_SIZE = 128
CALLBACKS = []

LEVELS = torch.tensor(
    [
        -2.0,
        -1.3,
        -0.8,
        -0.6,
        -0.5,
        -0.3,
        -0.2,
        -0.1,
        0.0,
        0.1,
        0.2,
        0.4,
        0.5,
        0.7,
        1.2,
        1.9,
    ],
    dtype=torch.float,
).to(DEVICE)



def generic_quantization():
    model = ResNet20(pretrained=True, is_cifar_100=True)
    model.to_device(DEVICE)

    # CIFAR100
    dataset = CIFAR100(BATCH_SIZE, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize with GenericQuantizer
    quantizer = ModelQuantizer(
        model,
        linear_quantizers=QuantizeConfig(weight=Generic(LEVELS, DEVICE)),
        conv_quantizers=QuantizeConfig(weight=Generic(LEVELS, DEVICE)),
        first_layer_quantizers=QuantizeConfig(weight=Generic(LEVELS, DEVICE)),
        last_layer_quantizers=QuantizeConfig(weight=Generic(LEVELS, DEVICE)),
    )

    # Quantize model
    quantizer.quantize_model()

    loss_fn = torch.nn.CrossEntropyLoss()
    # ! Create optimizer after quantizer !
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR)

    args = TrainingArguments(
        output_dir="examples_log/ResNet20/Generic",
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.NO,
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


def step_quantization():
    model = ResNet20(pretrained=True, is_cifar_100=True)
    model.to_device(DEVICE)

    # CIFAR100
    dataset = CIFAR100(BATCH_SIZE, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Quantize with GenericQuantizer
    quantizer = ModelQuantizer(
        model,
        linear_quantizers=QuantizeConfig(weight=Step(LEVELS, DEVICE)),
        conv_quantizers=QuantizeConfig(weight=Step(LEVELS, DEVICE)),
        first_layer_quantizers=QuantizeConfig(weight=Step(LEVELS, DEVICE)),
        last_layer_quantizers=QuantizeConfig(weight=Step(LEVELS, DEVICE)),
    )

    # Quantize model
    quantizer.quantize_model()

    loss_fn = torch.nn.CrossEntropyLoss()
    # ! Create optimizer after quantizer !
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR)

    args = TrainingArguments(
        output_dir="examples_log/ResNet20/Step",
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.NO,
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


if __name__ == "__main__":
    generic_quantization()
    step_quantization()

    # See training loss, validation loss, top-1 and top-5 accuracy during training with:
    # tensorboard --logdir examples_log/ResNet20/
