from typing import Optional, Dict, Any
import torch
from torch import Tensor

from hatorch.observers.observers import Observer


class MovingAverageMinMaxObserver(Observer):
    """
    Observer using exponential moving average of min/max values.

    Args:
        momentum: Momentum for exponential moving average (default: 0.1)
        percentile: Optional percentile for outlier rejection
    """

    def __init__(self, momentum: float = 0.1, percentile: Optional[float] = None):
        super().__init__()
        self.momentum = momentum
        self.percentile = percentile

    def observe(self, x: Tensor) -> None:
        """Update moving average of min/max statistics."""
        with torch.no_grad():
            if self.percentile is not None:
                x_flat = x.flatten()
                min_val = torch.quantile(x_flat, self.percentile)
                max_val = torch.quantile(x_flat, 1.0 - self.percentile)
            else:
                min_val = x.min()
                max_val = x.max()
            
            mean_val = x.mean()

            if self.min_val is None:
                self.min_val = min_val
                self.max_val = max_val
                self.mean_val = mean_val
            else:
                self.min_val = self.min_val * (1 - self.momentum) + min_val * self.momentum
                self.max_val = self.max_val * (1 - self.momentum) + max_val * self.momentum
                self.mean_val = self.mean_val * (1 - self.momentum) + mean_val * self.momentum

            self.count += 1

    def calculate_qparams(self) -> Dict[str, Any]:
        """Calculate scale and range based on moving average min/max."""
        if self.min_val is None or self.max_val is None:
            raise RuntimeError("Observer has not observed any data yet")

        return {
            'min_val': self.min_val,
            'max_val': self.max_val,
            'mean': self.mean_val,
        }
