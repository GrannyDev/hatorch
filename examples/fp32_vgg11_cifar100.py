"""FP32 VGG11 training on CIFAR-100 (no batch norm), saves best weights."""

import torch
from torchvision import transforms
from torch.optim.lr_scheduler import CosineAnnealingLR

from hatorch.datasets import DatasetName, CIFAR100
from hatorch.models import VGG
from hatorch.train import Trainer, TrainingArguments, SaveStrategy
from hatorch.train.utils import enable_full_determinism

# Easy-to-edit hyperparameters
EPOCHS = 300
DEVICE = "cuda"
LR = 0.05
BATCH_SIZE = 128
WEIGHT_DECAY = 5e-4
MOMENTUM = 0.9


def main() -> None:
    enable_full_determinism(42)

    # Build vanilla FP32 VGG11 with batch norm
    model = VGG(
        batch_norm=True,
        nb_layers=11,
        dataset_name=DatasetName.CIFAR100,
        batch_size=BATCH_SIZE,
        padding=0,
        pretrained=False,
    )
    train_transform, valid_transform = model.dataloader.get_transforms()

    train_loader, valid_loader = model.dataloader.get_train_valid_loader(
        train_transform=train_transform, valid_transform=valid_transform
    )

    model.to_device(DEVICE)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        momentum=MOMENTUM,
    )
    scheduler = CosineAnnealingLR(optimizer, EPOCHS)
    # scheduler = None

    args = TrainingArguments(
        output_dir="examples_log/VGG/fp32_vgg11_cifar100",
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.BEST,
        overwrite_output_dir=True,
        amp=True,
        tqdm_steps=50,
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
    )

    trainer.train()
    trainer.evaluate()

    print(model.model)


if __name__ == "__main__":
    main()
