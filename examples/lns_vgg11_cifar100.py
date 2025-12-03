"""Untrained VGG11-CIFAR100 QAT using LNS quantizers."""

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path

from hatorch.datasets import DatasetName
from hatorch.layers.lns.lns_conv2d import LNSConv2d
from hatorch.layers.lns.lns_linear import LNSLinear
from hatorch.models import VGG
from hatorch.quantizers.int import IntStepQuantizer
from hatorch.quantizers.lns import LNSStepQuantizer
from hatorch.train import Trainer, TrainingArguments, SaveStrategy
from hatorch.train.utils import enable_full_determinism
from hatorch.transforms import utils as transforms_utils
from hatorch.transforms.config import LayerQuantConfig, ModelQuantConfig

EPOCHS = 10
DEVICE = "cuda"
LR = 0.01
BATCH_SIZE = 128

# LNS/Int quantizer setting
LNS_LOG_BASE = 2.0
LNS_EXP_MSB = 1
LNS_EXP_LSB = 0
LNS_SIGNED_EXP = False


def make_lns_step_quantizer(is_activation: bool) -> LNSStepQuantizer:
    return LNSStepQuantizer(
        log_base=LNS_LOG_BASE,
        exponent_msb=LNS_EXP_MSB,
        exponent_lsb=LNS_EXP_LSB,
        signed_exponent=LNS_SIGNED_EXP,
        is_activation=is_activation,
        backward="STE",
        enabled=True,
    )


def main() -> None:
    enable_full_determinism(42)

    model = VGG(True, 11, DatasetName.CIFAR100, BATCH_SIZE, 0, pretrained=False)
    # Load pretrained weights if available
    weights_path = Path(__file__).parent / "vggbn11_cifar100" / "weights.pt"
    if weights_path.is_file():
        state = torch.load(weights_path, map_location="cpu")
        model.model.load_state_dict(state, strict=False)
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()
    train_loader, valid_loader = model.dataloader.get_train_valid_loader()

    # Build a minimal config; quantizers are supplied via replacements map.
    layer_config = LayerQuantConfig()
    model_config = ModelQuantConfig(default_config=layer_config)

    # Define replacement factories for Conv2d and Linear.
    def to_lns_conv(
        conv: torch.nn.Conv2d, cfg: LayerQuantConfig, name: str, is_first: bool
    ) -> LNSConv2d:
        return LNSConv2d.from_conv2d(
            conv,
            weight_quantizer=make_lns_step_quantizer(is_activation=False),
            activation_quantizer=make_lns_step_quantizer(is_activation=True),
            bias_quantizer=make_lns_step_quantizer(is_activation=True),
            return_quant_tensor=False,
        )

    def to_lns_linear(
        linear: torch.nn.Linear, cfg: LayerQuantConfig, name: str, is_first: bool
    ) -> LNSLinear:
        return LNSLinear.from_linear(
            linear,
            weight_quantizer=make_lns_step_quantizer(is_activation=False),
            activation_quantizer=make_lns_step_quantizer(is_activation=True),
            bias_quantizer=make_lns_step_quantizer(is_activation=True),
            return_quant_tensor=False,
        )

    transforms_utils.quantize_model(
        model.model,
        model_config,
        inplace=True,
        replacements={
            torch.nn.Conv2d: to_lns_conv,
            torch.nn.Linear: to_lns_linear,
        },
    )

    model.to_device(DEVICE)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4
    )
    scheduler = CosineAnnealingLR(optimizer, EPOCHS)

    args = TrainingArguments(
        output_dir="examples_log/VGG/11BNQAT_LNS",
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.NO,
        overwrite_output_dir=True,
        amp=False,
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
