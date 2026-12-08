"""Prepare, review and run the ERS to INESC TEC segmentation benchmark."""

import argparse
from pathlib import Path

from .data import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Audit and normalize masks, fix the capsule split")
    for field in ("ers", "henry", "inesc", "output"):
        prep.add_argument(f"--{field}", required=True, type=Path)
    prep.add_argument("--exposure", action="append", required=True, type=Path,
                      help="Translator or decoder source split JSON. Repeat for each available stage.")
    prep.add_argument("--decoder-checkpoint", type=Path)
    prep.add_argument("--decoder-selection", type=Path)
    prep.add_argument("--seed", type=int, default=20261115)
    prep.set_defaults(action=prepare)

    def select(args):
        from .review import shortlist

        shortlist(args)

    subset = commands.add_parser("shortlist", help="Limit ERS donors while preserving the capsule split")
    subset.add_argument("--manifest", type=Path, required=True)
    subset.add_argument("--output", type=Path, required=True)
    subset.add_argument("--donor", action="append", required=True, help="ERS sample ID. Repeat as needed.")
    subset.set_defaults(action=select)

    def audit_translation(args):
        from .review import review

        review(args)

    def finalize_manifest(args):
        from .review import finalize

        finalize(args)

    for name, action in (("review", audit_translation), ("finalize", finalize_manifest)):
        stage = commands.add_parser(name)
        for field in ("manifest", "cache", "output"):
            stage.add_argument(f"--{field}", required=True, type=Path)
        if name == "finalize":
            stage.add_argument("--decisions", required=True, type=Path)
        stage.set_defaults(action=action)

    def run_abc(args):
        from .run import run

        run(args)

    train = commands.add_parser("run", help="Run the reviewed A/B/C experiment and write its table")
    for field in ("manifest", "cache", "output"):
        train.add_argument(f"--{field}", required=True, type=Path)
    train.add_argument("--config", type=Path, default=Path(__file__).with_name("experiment.yaml"))
    train.add_argument("--device")
    train.add_argument("--threads", type=int, default=4)
    train.add_argument("--smoke", action="store_true")
    train.set_defaults(action=run_abc)
    args = parser.parse_args()
    if args.command == "prepare" and bool(args.decoder_checkpoint) != bool(args.decoder_selection):
        parser.error("--decoder-checkpoint and --decoder-selection must be supplied together")
    args.action(args)


if __name__ == "__main__":
    main()
