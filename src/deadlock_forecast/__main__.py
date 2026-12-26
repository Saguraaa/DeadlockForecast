"""Offline Deadlock ST A2 training."""

import argparse
from pathlib import Path


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke", help="A synthetic CPU update with the actual ST model")
    prep = commands.add_parser("prepare", help="Build a dataset from two directories of demos")
    prep.add_argument("--train", type=Path, required=True)
    prep.add_argument("--validation", type=Path, required=True)
    prep.add_argument("--epochs", type=positive, default=20)
    prep.add_argument("--out", type=Path, required=True)
    for command, help_text in (
        ("pretrain", "Learn enemy positions from training replays"),
        ("train", "Fine-tune the fourth ST block and the A2 head"),
        ("evaluate", "Score natural validation windows with a saved A2 model"),
    ):
        cmd = commands.add_parser(command, help=help_text)
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--matches", type=Path, help="Defaults to DATA/matches.csv")
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if command != "pretrain":
            cmd.add_argument("--tables", type=Path, help="Defaults to DATA")
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--window-batch-size", type=positive)
        if command != "evaluate":
            cmd.add_argument("--epochs", type=positive, default=10 if command == "pretrain" else 20)
            cmd.add_argument("--batch-size", type=positive)
        if command == "train":
            cmd.add_argument("--micro-batch-size", type=positive)

    args = parser.parse_args(argv)
    if args.command == "smoke":
        from .smoke import smoke

        return smoke()
    if args.out.exists():
        parser.error("Choose a new output directory to preserve existing results")
    if args.command == "prepare":
        from .prepare import prepare

        if args.train.resolve() == args.validation.resolve():
            parser.error("Use different directories for training and validation")
        args.out.mkdir(parents=True)
        return prepare(args)

    from .train import run

    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    cuda = args.device == "cuda"
    if args.command == "pretrain":
        args.batch_size = args.batch_size or (16 if cuda else 1)
    else:
        args.window_batch_size = args.window_batch_size or (64 if cuda else 1)
        if args.command == "train":
            args.batch_size = args.batch_size or 256
            args.micro_batch_size = args.micro_batch_size or (16 if cuda else 1)
    args.out.mkdir(parents=True)
    run(args)


if __name__ == "__main__":
    main()
