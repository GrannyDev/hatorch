from .qlenet import QLeNet

from .qresnet_imagenet import (
    QResNetImageNet,
    qresnet18_imagenet,
    qresnet34_imagenet,
    qresnet50_imagenet,
    qresnet101_imagenet,
    qresnet152_imagenet,
    qresnext50_32x4d_imagenet,
    qresnext101_32x8d_imagenet,
    qresnext101_64x4d_imagenet,
    wide_qresnet50_2_imagenet,
    wide_qresnet101_2_imagenet,
)

from .qresnet_cifar import (
    QResNetCIFAR,
    qresnet20_cifar,
    qresnet32_cifar,
    qresnet44_cifar,
    qresnet56_cifar,
    qresnet110_cifar,
    qresnet1202_cifar,
)

__all__ = [
    # LeNet
    "QLeNet",
    # ResNet CIFAR
    "QResNetCIFAR",
    "qresnet20_cifar",
    "qresnet32_cifar",
    "qresnet44_cifar",
    "qresnet56_cifar",
    "qresnet110_cifar",
    "qresnet1202_cifar",
    # ResNet Imagenet
    "QResNetImageNet",
    "qresnet18_imagenet",
    "qresnet34_imagenet",
    "qresnet50_imagenet",
    "qresnet101_imagenet",
    "qresnet152_imagenet",
    "qresnext50_32x4d_imagenet",
    "qresnext101_32x8d_imagenet",
    "qresnext101_64x4d_imagenet",
    "wide_qresnet50_2_imagenet",
    "wide_qresnet101_2_imagenet",
]
