"""pre-trained ResNet20 QAT with int weights & activations"""

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from activations.lsq_uniform_activations import LsqUniformActivations
from hatorch.datasets import DatasetName
from hatorch.models import ResNet20
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)
from hatorch.train.callbacks import LogParametersHistogramCallback, LogLSQScaleCallback
from hatorch.utils import ModelQuantizer, QuantizeConfig
from hatorch.quantizers import LsqNonUniformWeights, LsqUniformWeights

EPOCHS = 4 # no time for more epochs
DEVICE = "cuda" # "cuda" or "cpu"
LR = 0.01 # Learning rate
BATCH_SIZE = 256

# List of callbacks to be used during training (what to log)
# LogParametersHistogramCallback: on each log event, record histograms of model parameters
CALLBACKS = [LogParametersHistogramCallback(), LogLSQScaleCallback()]

def main():
    model = ResNet20(DatasetName.CIFAR100, BATCH_SIZE, 0, pretrained=True)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader() # prepare data

    # HATORCH QUANTIZATION SETUP ---------------------------------------------------------------------------------------
    TARGETS = torch.tensor([-7, -3, 0, 5], dtype=torch.float,).to(DEVICE)
    # Quantize weights and activations to INT4 and INT8 depending on layer
    quantizer = ModelQuantizer(
        model,
        QuantizeConfig(activation=LsqUniformActivations(2), weight=LsqNonUniformWeights(TARGETS)), # linear layers
        QuantizeConfig(activation=LsqUniformActivations(2), weight=LsqNonUniformWeights(TARGETS)), # conv layers
        QuantizeConfig(activation=LsqUniformActivations(4), weight=LsqUniformWeights(4)), # first layer
        QuantizeConfig(activation=LsqUniformActivations(4), weight=LsqUniformWeights(4)) # last layer
    )
    quantizer.quantize_model()
    # ------------------------------------------------------------------------------------------------------------------

    # Move model after quantization to move additional buffers to the device
    model.to_device(DEVICE)

    loss_fn = torch.nn.CrossEntropyLoss()
    # ! Create optimizer after quantizer !
    optimizer = torch.optim.SGD(model.model.parameters(), lr=LR, momentum=0.67, nesterov=True)
    scheduler = CosineAnnealingLR(optimizer, EPOCHS, eta_min=1e-5) # All pytroch schedulers and optimizers are supported

    args = TrainingArguments(
        output_dir="examples_log/ResNet20/holigrail/", # path to save logs and checkpoints
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.EPOCH, # save checkpoint every epoch
        overwrite_output_dir=True,
        amp=True, # Automatic Mixed Precision training
        seed=42,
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
        callbacks=CALLBACKS,
    )

    # Execute training
    trainer.train()

    # See training loss, validation loss, top-1 and top-5 accuracy during training with:
    # tensorboard --logdir examples_log/ResNet20/

if __name__ == "__main__":
    main()
