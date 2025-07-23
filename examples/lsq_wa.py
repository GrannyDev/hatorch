import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from activations.lsq_uniform_activations import LsqUniformActivations
from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.quantizers import LsqUniformWeights
from hatorch.utils import ModelQuantizer, QuantizeConfig
from hatorch.utils.device import get_device
from hatorch.utils.trainer import Trainer


def main():
    device = get_device(True) # Automatically selects GPU if available, otherwise CPU

    model = ResNet20(True, True)
    dataset = CIFAR100(256, (32, 32))

    quantizer = ModelQuantizer(
        model,
        QuantizeConfig(activation=LsqUniformActivations(4), weight=LsqUniformWeights(4)),
        QuantizeConfig(activation=LsqUniformActivations(4), weight=LsqUniformWeights(4)),
        QuantizeConfig(activation=LsqUniformActivations(8), weight=LsqUniformWeights(8)),
        QuantizeConfig(activation=LsqUniformActivations(8), weight=LsqUniformWeights(8))
    )
    quantizer.quantize_model()

    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01, momentum=0.67, nesterov=True)
    scheduler = CosineAnnealingLR(optimizer, 20, eta_min=1e-5)

    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, 42, scheduler)
    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, 20, do_file_logging=False, valid_freq=1, update_freq=100)

if __name__ == "__main__":
    main()
