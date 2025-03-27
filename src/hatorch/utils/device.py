import torch
from .logger import logger

def get_device(print_device: bool) -> torch.device:
    if print_device:
        if torch.cuda.is_available():
            logger.info(f"{torch.cuda.get_device_name()} with {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GB memory")
        else:
            logger.info("No Cuda enabled device found, falling back to CPU")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")