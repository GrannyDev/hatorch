import torch

from datasets import ImageNet
from hatorch.datasets import CIFAR100
from hatorch.utils.device import get_device
from hatorch.models import ResNet56
from hatorch.utils.trainer import Trainer
from hatorch.quantizers import LsqWeights, LsqWeightsRscm
from hatorch.utils import ModelQuantizer, QuantizeConfig
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts

from models import AlexNet


def main():
    device = get_device(True)
    targets = torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float).to(device)
    model = AlexNet(device, True)
    quantizer = ModelQuantizer(model, QuantizeConfig(weight=LsqWeightsRscm(targets, device)), QuantizeConfig(weight=LsqWeightsRscm(targets, device)), QuantizeConfig(weight=LsqWeights(8, device)), QuantizeConfig(weight=LsqWeights(8, device)))
    quantizer.quantize_model()
    dataset = ImageNet(128)
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01)
    scheduler = CosineAnnealingLR(optimizer, 90)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, 42, scheduler)

    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, 90, do_file_logging=True, valid_freq=1, update_freq=100)

if __name__ == "__main__":
    main()