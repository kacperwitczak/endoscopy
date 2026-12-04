"""Create a stratified 90/10 HyperKvasir split for CE-to-ENDO training."""

import argparse
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

from benchamarks.shared.manifest import read_manifest, write_manifest

from .paths import SRC4, output_path


def prepare(source, destination, seed):
    rows = read_manifest(source)
    classic = sorted(
        (row for row in rows if row["domain"] == "classic" and row["dataset"] == "hyperkvasir"),
        key=lambda row: row["sample_id"],
    )
    if not classic or len({row["group_id"] for row in classic}) != len(classic):
        raise ValueError("This split requires HyperKvasir with one frame per manifest group")

    classes = [Path(row["image"]).parent.name for row in classic]
    _, validation = train_test_split(
        classic, test_size=round(len(classic) * 0.10), random_state=seed, stratify=classes
    )
    validation_ids = {row["sample_id"] for row in validation}
    for row in classic:
        row["split"] = "translator_val" if row["sample_id"] in validation_ids else "translator_train"

    capsule = [row for row in rows if row["domain"] == "capsule"]
    write_manifest(output_path(destination), capsule + classic)
    return Counter(row["split"] for row in classic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SRC4 / "data/splits_exploratory.csv")
    parser.add_argument("--output", type=Path, default=SRC4 / "data/splits_hyperkvasir_90_10.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for split, count in sorted(prepare(args.source, args.output, args.seed).items()):
        print(f"{split}: {count}")


if __name__ == "__main__":
    main()
