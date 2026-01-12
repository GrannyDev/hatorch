#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path


def main() -> int:
    bench_dir = Path(__file__).resolve().parent
    log_dir = bench_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    bench_files = sorted(
        path
        for path in bench_dir.glob("*.py")
        if path.name != Path(__file__).name
    )

    if not bench_files:
        print("No benchmark files found.")
        return 0

    for path in bench_files:
        log_path = log_dir / f"{path.stem}.log"
        print(f"Running {path.name} -> {log_path}")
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
                log_file.write(line)
                log_file.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            proc.wait()
        if proc.returncode != 0:
            print(f"{path.name} failed with exit code {proc.returncode}")
            return proc.returncode

    print("All benchmarks completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
