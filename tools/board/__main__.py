"""Run an existing deployment package on the board without compiling it."""

import argparse
from pathlib import Path

import numpy as np

from . import BoardSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--input", type=Path, required=True, help="NPZ with deployment input names")
    parser.add_argument("--host", default="192.168.42.1")
    parser.add_argument("--user", default="root")
    parser.add_argument("--sdk", default="/mnt/tpu/tpu-sdk-sg200x")
    parser.add_argument("--output", type=Path, default=Path("output/board-sessions"))
    parser.add_argument("--expected", type=Path, help="Optional NPY for exact single-output comparison")
    parser.add_argument("--output-name", help="Deployment tensor name, required with --expected")
    args = parser.parse_args()
    if args.expected is not None and args.output_name is None:
        parser.error("--expected requires --output-name")
    board = BoardSession(args.host, user=args.user, sdk=args.sdk, output=args.output)
    with board.load(args.model) as model:
        outputs = model.run(args.input)
        print("Results and logs:", model.last_run)
        for name, array in outputs.items():
            print(name, array.shape, array.dtype)
        if args.expected is not None:
            np.testing.assert_array_equal(outputs[args.output_name], np.load(args.expected))
            print("Board output matches expected values exactly")


if __name__ == "__main__":
    main()
