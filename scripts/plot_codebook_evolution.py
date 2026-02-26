"""Build codebook evolution line plots from CSV exported by LogCodebookEvolutionCallback."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re

import matplotlib
import numpy as np

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402


def _safe_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name)


def _build_matrix(step_to_entries: dict[int, dict[int, float]]) -> tuple[list[int], np.ndarray]:
    steps = sorted(step_to_entries.keys())
    max_entry = -1
    for entries in step_to_entries.values():
        if entries:
            max_entry = max(max_entry, max(entries.keys()))

    if max_entry < 0:
        return steps, np.empty((0, 0), dtype=np.float32)

    matrix = np.full((len(steps), max_entry + 1), np.nan, dtype=np.float32)
    for row_idx, step in enumerate(steps):
        for entry_idx, value in step_to_entries[step].items():
            matrix[row_idx, entry_idx] = value
    return steps, matrix


def _render_lines(
    output_path: Path,
    matrix: np.ndarray,
    steps: list[int],
    step_axis: str,
    title: str,
    value_label: str,
) -> None:
    if matrix.size == 0:
        return

    _, cols = matrix.shape
    width = min(16.0, max(7.0, 6.0 + cols * 0.20))
    height = min(9.0, max(4.0, 4.0 + cols * 0.05))
    fig, ax = plt.subplots(figsize=(width, height))

    ax.set_title(title)
    ax.set_xlabel(step_axis.capitalize())
    ax.set_ylabel(value_label)

    x = np.asarray(steps, dtype=np.float32)
    num_entries = matrix.shape[1]
    colors = plt.cm.tab20(np.linspace(0.0, 1.0, max(20, num_entries)))
    for entry_idx in range(num_entries):
        y = matrix[:, entry_idx]
        valid = np.isfinite(y)
        if not np.any(valid):
            continue
        ax.plot(
            x[valid],
            y[valid],
            linewidth=1.8,
            alpha=0.95,
            color=colors[entry_idx % colors.shape[0]],
            label=f"code[{entry_idx}]",
        )

    if num_entries <= 20:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            fontsize="small",
            ncol=1,
        )

    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to codebook_evolution.csv generated during training.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where output PNGs are saved (default: <csv_dir>/plots).",
    )
    parser.add_argument(
        "--layer",
        action="append",
        default=None,
        help="Optional layer key to plot. Can be repeated.",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"CSV file not found: {args.csv}")

    output_dir = args.output_dir or (args.csv.parent / "plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    fp_rows = defaultdict(lambda: defaultdict(dict))
    rounded_rows = defaultdict(lambda: defaultdict(dict))
    step_axis_per_layer: dict[str, str] = {}

    with args.csv.open("r", newline="", encoding="utf-8") as file_obj:
        reader = csv.DictReader(file_obj)
        for row in reader:
            layer = row["layer"]
            if args.layer and layer not in args.layer:
                continue

            step = int(row["step"])
            entry_index = int(row["entry_index"])
            fp_rows[layer][step][entry_index] = float(row["value_fp"])
            rounded_rows[layer][step][entry_index] = float(row["value_rounded"])
            step_axis_per_layer[layer] = row["step_axis"]

    if not fp_rows:
        raise RuntimeError("No matching rows found in CSV.")

    for layer, step_map in fp_rows.items():
        step_axis = step_axis_per_layer.get(layer, "epoch")
        steps, fp_matrix = _build_matrix(step_map)
        _, rounded_matrix = _build_matrix(rounded_rows[layer])
        safe_name = _safe_filename(layer)

        _render_lines(
            output_path=output_dir / f"{safe_name}.fp_lines.png",
            matrix=fp_matrix,
            steps=steps,
            step_axis=step_axis,
            title=f"{layer} codebook (floating-point)",
            value_label="Code value",
        )
        _render_lines(
            output_path=output_dir / f"{safe_name}.rounded_lines.png",
            matrix=rounded_matrix,
            steps=steps,
            step_axis=step_axis,
            title=f"{layer} codebook (rounded)",
            value_label="Rounded code value",
        )

    print(f"Saved codebook evolution plots to: {output_dir}")


if __name__ == "__main__":
    main()
