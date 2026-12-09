"""Print the shapes of arrays in a NumPy file."""

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to a .npy or .npz file")
    parser.add_argument(
        "--allow-pickle",
        action="store_true",
        help="Read object arrays from a trusted file, including legacy prediction metadata",
    )
    args = parser.parse_args()

    data = np.load(args.path, allow_pickle=args.allow_pickle)
    if isinstance(data, np.ndarray):
        print(f"Data shape: {data.shape}")
        return

    with data as archive:
        print(f"Loaded keys: {archive.files}")
        for key in archive.files:
            print(f"Key: {key} — shape: {archive[key].shape}")


if __name__ == "__main__":
    main()
