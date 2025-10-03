"""untrained VGG11-CIFAR100 QAT with int weights & activations"""

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from hatorch.datasets import DatasetName
from hatorch.quantizers import LsqUniformActivations, LsqNonUniformWeights
from hatorch.datasets import CIFAR100
from hatorch.models import VGG
from hatorch.quantizers import LsqUniformWeights
from hatorch.utils import ModelQuantizer, QuantizeConfig
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.train.callbacks import LogParametersHistogramCallback
from hatorch.train.callbacks import LogLSQScaleCallback
from hatorch.train.callbacks import LogQuantizedParametersCallback
from hatorch.train.callbacks import LogBatchNormCallback
from hatorch.train.callbacks import LogWeightQuantizationCallback

EPOCHS = 20
DEVICE = "cuda"
LR = 0.001
BATCH_SIZE = 128
LSQ_BITS = 2
TARGETS = torch.tensor(
    [-1, 0, 1, 2],
    dtype=torch.float,
).to(DEVICE)

# List of callbacks to be used during training
CALLBACKS = [
    LogParametersHistogramCallback(),
    LogLSQScaleCallback(),
    LogBatchNormCallback(),
    LogQuantizedParametersCallback(),
    LogWeightQuantizationCallback(
        log_kde_distribution = True,
        log_quantization_mapping = True,
        kde_bandwidth = 0.025,
        max_samples = 25000,
        n_kde_points = 1000,
    )
]

def main():
    torch.autograd.set_detect_anomaly(True)
    model = VGG(True, 11, DatasetName.CIFAR100, BATCH_SIZE, 0, pretrained=True)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

    # Quantize weights and activations to INT4 and INT8 depending on layer
    quantizer = ModelQuantizer(
        model,
        None,
        QuantizeConfig(activation=LsqUniformActivations(LSQ_BITS), weight=LsqUniformWeights(LSQ_BITS)),
    )
    quantizer.quantize_model()
    print(model.model)
    # Move model after quantization to move additional buffers to the device
    model.to_device(DEVICE)

    loss_fn = torch.nn.CrossEntropyLoss()
    # ! Create optimizer after quantizer !
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    #scheduler = StepLR(optimizer, step_size=30, gamma=0.5)
    scheduler = CosineAnnealingLR(optimizer, EPOCHS)

    args = TrainingArguments(
        output_dir="examples_log/VGG/TTTRSCMFuseScales",
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.EPOCH,
        overwrite_output_dir=True,
        amp=False,
        seed=42,
        tqdm_steps=100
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

    # Execute training
    trainer.train()
    trainer.evaluate()

    # See training loss, validation loss, top-1 and top-5 accuracy during training with:
    # tensorboard --logdir examples_log/ResNet20/

if __name__ == "__main__":
    main()
