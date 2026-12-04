"""Prepare example ZIPs independently of the interactive app."""
import argparse
from pathlib import Path

from .catalog import DEMOS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DEMOS)
    parser.add_argument("output", type=Path, help="New ZIP archive to create")
    parser.add_argument("--unlabeled", action="store_true")
    args = parser.parse_args()
    data = DEMOS[args.dataset].archive(not args.unlabeled)
    with args.output.open("xb") as file:
        file.write(data)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
