"""Export supplied torchvision-compatible ResNet weights, with provenance."""

import argparse
import hashlib
from pathlib import Path

import torch
from torchvision import models

from src.models.feature_encoder import ResNetFeatures
from src.utils.config import PROJECT_ROOT, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--architecture",
        choices=("resnet18", "resnet34", "resnet50"),
        default="resnet18",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="Local state_dict checkpoint, with matching architecture",
    )
    parser.add_argument(
        "--source", required=True, help="Dataset/publication/source of encoder training"
    )
    parser.add_argument("--layers", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument(
        "--embedding",
        action="store_true",
        help="Return one pooled embedding for independent evaluation",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if (
        not args.layers
        or any(i not in (1, 2, 3, 4) for i in args.layers)
        or len(set(args.layers)) != len(args.layers)
    ):
        raise ValueError("Unique feature layers 1..4 required")
    output = Path(args.output).resolve()
    if not output.is_relative_to(PROJECT_ROOT):
        raise ValueError("Export must stay within SRC2")
    network = getattr(models, args.architecture)(weights=None)
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    weights = weights.get("state_dict", weights)
    network.load_state_dict(weights, strict=True)
    wrapper = ResNetFeatures(network, args.layers, args.embedding).eval()
    for p in wrapper.parameters():
        p.requires_grad_(False)
    example = torch.rand(1, 3, 256, 256)
    exported = torch.jit.trace(
        wrapper, example, check_inputs=[(torch.rand(2, 3, 128, 128),)]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    exported.save(str(output))
    write_json(
        output.with_suffix(".json"),
        {
            "architecture": args.architecture,
            "layers": args.layers,
            "embedding": args.embedding,
            "training_source": args.source,
            "input": "RGB BCHW [0,1]; internal resize 224 and ImageNet mean/std",
            "weights_sha256": hashlib.sha256(
                Path(args.weights).read_bytes()
            ).hexdigest(),
            "torchscript_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "medical_validation": "Not established by export; document domain validation separately",
        },
    )
    print(output)


if __name__ == "__main__":
    main()
