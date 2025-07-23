import argparse
import torch
import math
from activations.lsq_uniform_activations import LsqUniformActivations
from hatorch.datasets import CIFAR100
from hatorch.utils.device import get_device
from hatorch.models import ResNet20
from hatorch.quantizers import LsqUniformWeights, LsqNonUniformWeights
from hatorch.utils import ModelQuantizer, QuantizeConfig
from torch.optim.lr_scheduler import LambdaLR, LRScheduler, CosineAnnealingLR
from torch.optim import SGD, AdamW
from torch.nn import CrossEntropyLoss
from tqdm import tqdm

def main():
    device = get_device(True)

    # 1. Build and quantize model
    model = ResNet20(True, True)
    quantizer = ModelQuantizer(
        model,
        QuantizeConfig(weight=LsqUniformWeights(3), activation=LsqUniformActivations(3)),
        QuantizeConfig(weight=LsqUniformWeights(3), activation=LsqUniformActivations(3)),
        QuantizeConfig(weight=LsqUniformWeights(8), activation=LsqUniformActivations(8)),
        QuantizeConfig(weight=LsqUniformWeights(8), activation=LsqUniformActivations(8)),
    )
    quantizer.quantize_model()

    # 2. Data loaders
    dataset = CIFAR100(128, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # 4. Parameter grouping
    weight_params, step_params = [], []
    for name, param in model.model.named_parameters():
        if 'scale' in name:
            step_params.append(param)
        else:
            weight_params.append(param)

    # 5. Optimizers
    opt_w = SGD(weight_params, lr=4e-2, momentum=0.9, weight_decay=1e-4, nesterov=True)
    opt_s = AdamW(step_params, lr=4e-2, weight_decay=0)

    # 6. LR schedules
    T_total = 300
    T_warmup = 10
    base_lrs = {'w': 1e-4, 's': 4e-2}
    start_ratio = 1e-5 / base_lrs['w']

    def make_lambda(T_warmup, T_total, start_ratio):
        def lr_lambda(epoch):
            if epoch < T_warmup:
                # linear ramp: start_ratio → 1
                return start_ratio + (1.0 - start_ratio) * (epoch / T_warmup)
            else:
                # cosine decay: 1 → 0
                t = (epoch - T_warmup) / (T_total - T_warmup)
                return 0.5 * (1.0 + math.cos(math.pi * t))

        return lr_lambda

    sched_w = LambdaLR(opt_w, lr_lambda=make_lambda(T_warmup, T_total, start_ratio))
    start_ratio_s = 1e-5 / base_lrs['s']
    sched_s = LambdaLR(opt_s, lr_lambda=make_lambda(T_warmup, T_total, start_ratio_s))

    # 7. Training components
    criterion = CrossEntropyLoss()

    # 8. Training loop
    model.model.to(device)
    for epoch in range(T_total):
        train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{T_total}. Loss: {train_loss}")
        for i, (images, labels) in enumerate(progress_bar):
            inputs, labs = images.to(device), labels.to(device)
            opt_w.zero_grad(); opt_s.zero_grad()
            outputs = model.model(inputs)
            loss = criterion(outputs, labs)
            loss.backward()
            opt_w.step(); opt_s.step()

            if i % 50 == 0:
                train_loss = loss.item()
                progress_bar.set_description(f"Epoch {epoch + 1}/{T_total}. Loss: {train_loss:.4f}")

       # sched_w.step(); sched_s.step()

        # validation
        model.model.eval()
        top5_correct, top5_total = 0, 0
        correct = 0; total = 0
        val_loss = 0.0
        with torch.no_grad():
            for i, (images, labels) in enumerate(tqdm(valid_loader, desc="Validation")):
                inputs, labs = images.to(device), labels.to(device)
                outputs = model.model(inputs)

                # Top-1
                _, predicted = torch.max(outputs, dim=1)
                correct += (predicted == labs).sum().item()

                # Top-5
                # outputs.topk(k=5) returns a tuple (values, indices)
                _, top5_pred = outputs.topk(k=5, dim=1, largest=True, sorted=True)
                # Check if the correct label is among the top 5 predictions for each sample
                top5_correct += (top5_pred.eq(labs.view(-1, 1).expand_as(top5_pred)).sum(dim=1) > 0).sum().item()

                total += labels.size(0)
                val_loss += criterion(outputs, labs).item() * labels.size(0)

        acc = 100 * correct / total
        top5_acc = 100 * top5_correct / total
        val_loss /= len(valid_loader.dataset)

        print(f"Accuracy of the network on test images: {acc:.2f} %")
        print(f"Top-5 Accuracy of the network on test images: {top5_acc:.2f} %")

if __name__ == '__main__':
    main()
