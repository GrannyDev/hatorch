"""Launch examples/resnet18.py at the next occurrence of a selected local time."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
import sys
import time


REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_SCRIPT = REPO_ROOT / "examples" / "resnet18.py"
SUPPORTED_TIME_FORMATS = (
    "%H:%M",
    "%H:%M:%S",
    "%I%p",
    "%I:%M%p",
    "%I:%M:%S%p",
)


def parse_selected_time(value: str) -> tuple[int, int, int]:
    normalized = value.strip().upper().replace(" ", "")
    for time_format in SUPPORTED_TIME_FORMATS:
        try:
            parsed = datetime.strptime(normalized, time_format)
            return parsed.hour, parsed.minute, parsed.second
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        "Unsupported time format. Use values like 03:00, 03:00:00, 3AM, or 3:00AM."
    )


def compute_next_launch(hour: int, minute: int, second: int) -> datetime:
    now = datetime.now().astimezone()
    launch_at = now.replace(hour=hour, minute=minute, second=second, microsecond=0)
    if launch_at <= now:
        launch_at += timedelta(days=1)
    return launch_at


def wait_until(launch_at: datetime) -> None:
    while True:
        remaining_seconds = (launch_at - datetime.now().astimezone()).total_seconds()
        if remaining_seconds <= 0:
            return
        time.sleep(min(remaining_seconds, 300))


def resolve_python_executable() -> Path:
    virtual_env = os.environ.get("VIRTUAL_ENV")
    if virtual_env:
        venv_python = Path(virtual_env) / "bin" / "python"
        if venv_python.exists():
            return venv_python
    return Path(sys.executable)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wait until a selected local time, then run examples/resnet18.py.",
    )
    parser.add_argument(
        "--time",
        required=True,
        type=parse_selected_time,
        help="Launch time in local time, for example 03:00, 03:00:00, 3AM, or 3:00AM.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the computed launch time without starting resnet18.py.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    hour, minute, second = args.time
    launch_at = compute_next_launch(hour, minute, second)
    now = datetime.now().astimezone()
    wait_seconds = int((launch_at - now).total_seconds())
    python_executable = resolve_python_executable()

    print(f"Current local time: {now.isoformat()}")
    print(f"Scheduled launch:   {launch_at.isoformat()}")
    print(f"Waiting seconds:    {wait_seconds}")
    print(f"Python executable:  {python_executable}")
    if os.environ.get('VIRTUAL_ENV'):
        print(f"Virtualenv:         {os.environ['VIRTUAL_ENV']}")

    if args.dry_run:
        return 0

    try:
        wait_until(launch_at)
    except KeyboardInterrupt:
        print("\nLaunch cancelled before start.", file=sys.stderr)
        return 130

    command = [str(python_executable), str(TARGET_SCRIPT)]
    print(f"Starting: {' '.join(command)}")
    completed = subprocess.run(command, cwd=REPO_ROOT, env=os.environ.copy())
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
