from enum import Enum, auto


class ExecutionPhase(Enum):
    """
    Execution phase of a model, orthogonal to quantization mode.
    """

    TRAINING = auto()
    OBSERVATION = auto()
    CALIBRATION = auto()
    INFERENCE = auto()
