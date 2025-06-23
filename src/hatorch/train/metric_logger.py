from collections import defaultdict
from typing import List, Dict, Optional
import csv
import os


class MetricLogger:
    def __init__(self):
        self.meters = defaultdict(list)

    def log(self, name: str, epoch: int, value):
        self.meters[name].append((epoch, value))

    def get(self, name: str):
        return self.meters.get(name, [])

    def all(self):
        return self.meters

    def clear(self):
        self.meters.clear()

    def save_all(
        self,
        output_dir: str,
        name_to_filename: Dict[str, str],
        headers: Optional[Dict[str, List[str]]] = None,
    ):
        """
        Saves each metric to a separate CSV file.

        Args:
            output_dir: Directory to save files.
            name_to_filename: Mapping from metric name to filename.
            headers: Optional dict mapping metric names to CSV headers (e.g. ["n", "loss"]).
        """
        os.makedirs(output_dir, exist_ok=True)

        for name, data in self.meters.items():
            if name not in name_to_filename:
                continue
            filename = os.path.join(output_dir, name_to_filename[name])
            with open(filename, "w") as f:
                writer = csv.writer(f)
                if headers and name in headers:
                    writer.writerow(headers[name])
                writer.writerows(data)
