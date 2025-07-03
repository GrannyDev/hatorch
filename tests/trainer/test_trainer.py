import pytest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from hatorch.models import Model
from hatorch.train import (
    Trainer,
    TrainingArguments,
    LoggingStrategy,
    EvaluationStrategy,
    SaveStrategy,
)

TEST_DEVICE = "cpu"
NUM_EPOCHS = 1
BATCH_SIZE = 2
DATASET_SIZE = 4
SEED = 0xC0FFEE


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.lin = torch.nn.Linear(BATCH_SIZE, 1)

    def forward(self, x):
        return self.lin(x)


class DummyModel(Model):
    name = "DummyModel"
    recommended_input_size = None

    def get_model(self, _pretrained: bool) -> torch.nn.Module:
        return _DummyModel()


def make_trainer(
    logging_strategy=LoggingStrategy.NO,
    eval_strategy=EvaluationStrategy.NO,
    save_strategy=SaveStrategy.NO,
    logging_steps=1,
    eval_steps=1,
    save_steps=1,
):

    # Dataset trivial x = y
    inps = torch.arange(DATASET_SIZE, dtype=torch.float32)
    tgts = torch.arange(DATASET_SIZE, dtype=torch.float32)
    dataset = TensorDataset(inps, tgts)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    model = DummyModel()
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.1)

    args = TrainingArguments(
        output_dir="test_trainer",
        num_epochs=NUM_EPOCHS,
        logging_strategy=logging_strategy,
        logging_steps=logging_steps,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_strategy=save_strategy,
        save_steps=save_steps,
        overwrite_output_dir=True,
        full_determinism=True,
        seed=SEED,
    )

    return Trainer(
        model=model,
        device=TEST_DEVICE,
        train_loader=loader,
        valid_loader=loader,
        optimizer=optimizer,
        compute_loss_func=nn.MSELoss(),
        args=args,
    )


def test_trainer_state():
    trainer = make_trainer()
    trainer.train()
    # Dataset size = 4, batch_size = 2 => 2 steps/epoch => 4 steps total
    assert trainer.state.global_step == DATASET_SIZE / BATCH_SIZE
    assert trainer.state.epoch == NUM_EPOCHS
    assert trainer.state.best_metric == None
    assert trainer.state.best_global_step == None
    assert trainer.state.log_history == []
