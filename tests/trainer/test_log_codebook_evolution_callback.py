from types import SimpleNamespace

import torch
from torch.utils.tensorboard import SummaryWriter

from hatorch.quantizers.lsq import LsqQuantizer
from hatorch.train.callbacks import LogCodebookEvolutionCallback
from hatorch.train.trainer_control import TrainerControl
from hatorch.train.trainer_state import TrainerState
from hatorch.train.training_args import TrainingArguments
from hatorch.train.utils import LoggingStrategy


def _build_wrapper_model(learnable_codebook: bool) -> SimpleNamespace:
    quantizer = LsqQuantizer(
        is_activation=False,
        auto_determine_weights=4,
        auto_determine_weights_min=-8,
        auto_determine_weights_max=7,
        auto_determine_weights_learnable_codebook=learnable_codebook,
    )
    module = torch.nn.Sequential(quantizer)
    return SimpleNamespace(model=module)


def _build_common_state(tmp_path):
    args = TrainingArguments(
        output_dir=str(tmp_path / "output"),
        overwrite_output_dir=True,
        logging_strategy=LoggingStrategy.EPOCH,
    )
    state = TrainerState(epoch=1, global_step=0)
    control = TrainerControl()
    return args, state, control


def test_log_codebook_evolution_callback_writes_csv_and_line_plots(tmp_path):
    wrapper = _build_wrapper_model(learnable_codebook=True)
    quantizer = wrapper.model[0]
    callback = LogCodebookEvolutionCallback(
        weights_only=True,
        learnable_only=True,
        write_tensorboard_figures=False,
    )

    args, state, control = _build_common_state(tmp_path)
    optimizer = torch.optim.SGD(wrapper.model.parameters(), lr=0.1)

    callback.on_train_begin(wrapper, state, control, args, optimizer, None)

    writer = SummaryWriter(log_dir=str(tmp_path / "tb"))
    callback.on_log(wrapper, state, control, args, optimizer, None, {}, writer)

    with torch.no_grad():
        quantizer.bit_width.add_(0.25)
    state.epoch = 2
    callback.on_log(wrapper, state, control, args, optimizer, None, {}, writer)
    writer.close()

    evolution_dir = tmp_path / "output" / "codebook_evolution"
    csv_path = evolution_dir / "codebook_evolution.csv"
    assert csv_path.exists()
    csv_rows = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_rows) > 1
    assert any(",epoch,1," in row for row in csv_rows[1:])
    assert any(",epoch,2," in row for row in csv_rows[1:])

    fp_lines = list(evolution_dir.glob("*.fp_lines.png"))
    rounded_lines = list(evolution_dir.glob("*.rounded_lines.png"))
    assert fp_lines
    assert rounded_lines


def test_log_codebook_evolution_callback_respects_learnable_only(tmp_path):
    wrapper = _build_wrapper_model(learnable_codebook=False)
    callback = LogCodebookEvolutionCallback(
        weights_only=True,
        learnable_only=True,
        write_tensorboard_figures=False,
    )

    args, state, control = _build_common_state(tmp_path)
    optimizer = torch.optim.SGD(wrapper.model.parameters(), lr=0.1)

    callback.on_train_begin(wrapper, state, control, args, optimizer, None)

    writer = SummaryWriter(log_dir=str(tmp_path / "tb"))
    callback.on_log(wrapper, state, control, args, optimizer, None, {}, writer)
    writer.close()

    evolution_dir = tmp_path / "output" / "codebook_evolution"
    csv_path = evolution_dir / "codebook_evolution.csv"
    assert csv_path.exists()
    csv_rows = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_rows) == 1
    assert not list(evolution_dir.glob("*.png"))


def test_log_codebook_evolution_callback_rounded_only_writes_only_rounded_plots(tmp_path):
    wrapper = _build_wrapper_model(learnable_codebook=True)
    callback = LogCodebookEvolutionCallback(
        weights_only=True,
        learnable_only=True,
        rounded_only=True,
        write_tensorboard_figures=False,
    )

    args, state, control = _build_common_state(tmp_path)
    optimizer = torch.optim.SGD(wrapper.model.parameters(), lr=0.1)
    callback.on_train_begin(wrapper, state, control, args, optimizer, None)

    writer = SummaryWriter(log_dir=str(tmp_path / "tb"))
    callback.on_log(wrapper, state, control, args, optimizer, None, {}, writer)
    writer.close()

    evolution_dir = tmp_path / "output" / "codebook_evolution"
    assert not list(evolution_dir.glob("*.fp_lines.png"))
    assert list(evolution_dir.glob("*.rounded_lines.png"))
