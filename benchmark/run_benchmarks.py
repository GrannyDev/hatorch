#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path
import shutil
import argparse
import re

RUNS = 3

def main() -> int:
    if RUNS < 1:
        print("Runs must be >= 1.")
        return 2

    bench_dir = Path(__file__).resolve().parent
    log_dir = bench_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    journal_dir = Path("/home/smith/Documents/Thèse/train_journal")
    journal_dir.mkdir(parents=True, exist_ok=True)

    bench_files = sorted(
        path
        for path in bench_dir.glob("*.py")
        if path.name != Path(__file__).name
    )

    if not bench_files:
        print("No benchmark files found.")
        return 0

    top1_re = re.compile(r"Top-1:\s*([0-9]+(?:\.[0-9]+)?)%")

    for run_idx in range(1, RUNS + 1):
        run_dir = log_dir / f"run{run_idx}"
        run_dir.mkdir(parents=True, exist_ok=True)
        journal_run_dir = journal_dir / f"run{run_idx}"
        journal_run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Starting run {run_idx}/{RUNS}")
        for path in bench_files:
            log_path = run_dir / f"{path.stem}.log"
            print(f"Running {path.name} -> {log_path}")
            best_top1 = None
            with log_path.open("w", encoding="utf-8") as log_file:
                proc = subprocess.Popen(
                    [sys.executable, str(path)],
                    cwd=str(bench_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    match = top1_re.search(line)
                    if match:
                        value = float(match.group(1))
                        if best_top1 is None or value > best_top1:
                            best_top1 = value
                    log_file.write(line)
                    log_file.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()
                proc.wait()
                if best_top1 is None:
                    log_file.write("\nBest Top-1: N/A\n")
                else:
                    log_file.write(f"\nBest Top-1: {best_top1:.2f}%\n")
                log_file.flush()
            if proc.returncode != 0:
                print(f"{path.name} failed with exit code {proc.returncode}")
                return proc.returncode
            shutil.copy2(log_path, journal_run_dir / log_path.name)

    print("All benchmarks completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
