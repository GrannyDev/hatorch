import torch

from HATorch.models import qresnet18_imagenet, qresnet20_cifar


def test_qresnet_imagenet_init():
    qresnet = qresnet18_imagenet()


def test_qresnet_cifar_init():
    qresnet = qresnet20_cifar()
