import argparse
import json

from src.data.pilot import pilot_manifest
from src.utils.config import PROJECT_ROOT, write_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-domain", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/splits/fastcut_pilot.json")
    args = parser.parse_args()
    inventory = json.loads(
        (PROJECT_ROOT / "data/manifests/inventory.json").read_text(encoding="utf-8")
    )
    target = (PROJECT_ROOT / args.output).resolve()
    if not target.is_relative_to(PROJECT_ROOT):
        raise ValueError("Pilot manifest must stay inside SRC2")
    write_json(target, pilot_manifest(inventory["records"], args.seed, args.per_domain))
    print(
        f"Training-only exploratory manifest: {target}; up to {args.per_domain} images per domain"
    )
