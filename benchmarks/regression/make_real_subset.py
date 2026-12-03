#!/usr/bin/env python3
import argparse
import hashlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
N_ROWS = 100_000
D = 1024
SEED = 42


def main():
    parser = argparse.ArgumentParser(
        description="Sample the real-embedding subset used by the regression benchmarks"
    )
    parser.add_argument(
        "--source", type=Path, default=REPO_ROOT / "benchmarks" / "data" / "data_mxbai.bin"
    )
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "build-regression" / "data" / "mxbai_100k.bin"
    )
    args = parser.parse_args()

    data = np.fromfile(args.source, dtype=np.float32).reshape(-1, D)
    rows = np.sort(np.random.default_rng(SEED).choice(len(data), N_ROWS, replace=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data[rows].tofile(args.output)
    print(f"{hashlib.sha256(args.output.read_bytes()).hexdigest()}  {args.output.name}")


if __name__ == "__main__":
    main()
