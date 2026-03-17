import pytest

from hatorch.train import TrainingArguments


def test_outpur_dir():
    args = TrainingArguments()

    assert args.output_dir == "trainer_output"


def test_dataloader_worker_defaults():
    args = TrainingArguments(output_dir="out")

    assert args.num_workers == 0
    assert args.persistent_workers is False


def test_persistent_workers_requires_workers():
    with pytest.raises(ValueError, match="persistent_workers=True requires num_workers > 0"):
        TrainingArguments(
            output_dir="out",
            num_workers=0,
            persistent_workers=True,
        )
