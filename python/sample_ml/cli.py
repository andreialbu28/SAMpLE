"""
Command-line interface:  sample-ml <command> --config FILE

    preprocess   raw CSV → cleaned CSV                (sample_ml.preprocessing.run)
    split        cleaned CSV → train_stream / test_set (sample_ml.preprocessing.split)
    train        cleaned CSV → ONNX deployment artefact (sample_ml.training.train)
"""

import argparse
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="sample-ml", description="SAMpLE Python tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preprocess", help="clean and feature-engineer a raw dataset")
    p.add_argument("--config", required=True)
    p.add_argument("--no-plot", action="store_true", help="skip the diagnostic figure")

    s = sub.add_parser("split", help="chronological train/test split of the cleaned dataset")
    s.add_argument("--config", required=True, help="the preprocessing config")
    s.add_argument("--train-fraction", type=float, default=None)

    t = sub.add_parser("train", help="train a model and export a SAMpLE ONNX artefact")
    t.add_argument("--config", required=True)

    args = parser.parse_args(argv)
    if args.command == "preprocess":
        from .preprocessing import run
        run(args.config, plot=not args.no_plot)
    elif args.command == "split":
        from .preprocessing import split
        split(args.config, args.train_fraction)
    elif args.command == "train":
        from .training import train
        train(args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
