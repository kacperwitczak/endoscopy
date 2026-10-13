"""Build an immutable train selection once; never alter source images or held-out splits."""

import argparse
import json
from datetime import datetime, timezone

from src.data.diversity import select_diverse_training, write_selection_gallery
from src.data.splits import validate_splits
from src.utils.config import PROJECT_ROOT, load_settings, write_json
from src.utils.files import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_settings(args.config)
    selection = config["train_selection"]
    output = (PROJECT_ROOT / selection["path"]).resolve()
    if not output.is_relative_to((PROJECT_ROOT / "data/protocol").resolve()):
        raise ValueError("Train selection must stay in data/protocol")
    if output.exists():
        raise FileExistsError(
            "Selection already exists; training reuses it without rebuilding"
        )
    source = PROJECT_ROOT / config["splits"]
    splits = json.loads(source.read_text(encoding="utf-8"))["splits"]
    validate_splits(splits)
    paths, reports, previews = select_diverse_training(
        splits["train"],
        selection["caps"],
        selection["thumbnail_size"],
        selection["minimum_rms_distance"],
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    gallery = PROJECT_ROOT / "outputs/data_selection" / stamp
    write_selection_gallery(previews, gallery)
    write_json(
        output,
        {
            "format": "diverse_reconstruction_train_v1",
            "source_splits_sha256": file_hash(source),
            "settings": selection,
            "selected_paths": paths,
            "class_counts": reports,
            "gallery": str(gallery),
            "created_at_utc": stamp,
            "method": "16px RGB thumbnails, round-robin video groups, farthest RMS distance within each video",
            "limitations": "Visual proxy, not a guarantee of semantic diversity or pathology equivalence; no cross-video near-duplicate filtering",
        },
    )
    print(
        json.dumps(
            {
                "manifest": str(output),
                "training_images": len(paths),
                "classes": reports,
                "gallery": str(gallery),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
