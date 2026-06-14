from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create baseline embedding artifacts.")
    parser.add_argument("--model", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--data", default="data/biomedical_contexts.json")
    parser.add_argument("--baselines", nargs="+", default=["mean", "random", "ntp"])
    parser.add_argument("--ntp-epochs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--out-root", default="checkpoints")
    args = parser.parse_args()
    for name in args.baselines:
        cmd = [
            sys.executable,
            "method/token_distill.py",
            "--model",
            args.model,
            "--data",
            args.data,
            "--method",
            name,
            "--out",
            str(Path(args.out_root) / name),
            "--lr",
            str(args.lr),
        ]
        if name == "ntp":
            cmd.extend(["--epochs", str(args.ntp_epochs)])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
