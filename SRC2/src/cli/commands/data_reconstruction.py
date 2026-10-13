"""Create a decoder-specific group split; shared GAN splits are never modified."""

import argparse
import json

from src.data.reconstruction import coverage, reconstruction_split
from src.utils.config import PROJECT_ROOT, write_json
from src.utils.files import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/splits/splits.json")
    parser.add_argument("--output", default="data/splits/reconstruction.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    args = parser.parse_args()
    source, output = PROJECT_ROOT / args.source, PROJECT_ROOT / args.output
    if (
        not output.resolve().is_relative_to((PROJECT_ROOT / "data/splits").resolve())
        or output.resolve() == source.resolve()
    ):
        raise ValueError(
            "New reconstruction split must stay in data/splits and differ from source"
        )
    if output.exists():
        raise FileExistsError(
            "Split already exists; preserve the reproducible manifest"
        )
    if not 0 < args.validation_fraction < 0.5:
        raise ValueError("validation-fraction must be between 0 and .5")
    original = json.loads(source.read_text(encoding="utf-8"))
    splits = reconstruction_split(
        original["splits"], args.seed, args.validation_fraction
    )
    result = {
        "seed": args.seed,
        "source_sha256": file_hash(source),
        "policy": original["policy"],
        "method": "class coverage search over patient/video/pixel components; original test fixed",
        "validation_fraction_in_train_validation_pool": args.validation_fraction,
        "class_coverage": coverage(splits),
        "splits": splits,
    }
    write_json(output, result)
    print(
        json.dumps(
            {
                "output": str(output),
                "counts": {n: len(r) for n, r in splits.items()},
                "class_coverage": result["class_coverage"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
