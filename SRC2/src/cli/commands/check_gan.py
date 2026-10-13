"""Official GAN steps with synthetic RGB patterns, never a clinical benchmark."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from datetime import datetime, timezone

import numpy as np
import torch

from src.models.upstream import build_model, generator, initialize
from src.training.guards import install_guards
from src.utils.checkpoints import read_checkpoint, restore_checkpoint, save_checkpoint
from src.utils.config import PROJECT_ROOT, write_json, write_yaml
from src.utils.images import image_from_tensor
from src.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=("cut", "fastcut", "cyclegan"), default="cut"
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--edge", type=float, default=0)
    parser.add_argument("--identity", type=float, default=0)
    parser.add_argument(
        "--feature",
        type=float,
        default=0,
        help="Synthetic average-pooling fixture, not a medical encoder",
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    seed_everything(42)
    config = {
        "name": f"smoke_{args.model}_edge{args.edge}_id{args.identity}",
        "model": args.model,
        "seed": 42,
        "upstream": {"batch_size": 1, "n_epochs": 1, "n_epochs_decay": 1},
        "losses": {"lambda_edge": args.edge, "lambda_identity": args.identity},
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = PROJECT_ROOT / "outputs/smoke" / f"{config['name']}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    if args.feature:
        config["name"] += f"_feature{args.feature}"
        config["losses"]["lambda_feature"] = args.feature
        fixture = output / "feature_encoder.pt"
        torch.jit.script(torch.nn.Sequential(torch.nn.AvgPool2d(4))).save(str(fixture))
        config["feature_encoder"] = str(fixture.relative_to(PROJECT_ROOT))
    if args.steps > 3:
        config["name"] += f"_overfit{args.steps}"
    write_yaml(output / "config.yaml", config)
    coords = torch.linspace(-1, 1, 256)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    x = torch.stack((xx, yy, torch.sin(xx * 12) * torch.cos(yy * 12))).unsqueeze(0)
    y = torch.stack((yy, xx, torch.cos(xx * 12) * torch.sin(yy * 12))).unsqueeze(0)
    batch = {"A": x, "B": y, "A_paths": ["synthetic_A"], "B_paths": ["synthetic_B"]}
    model = build_model(config, args.device)
    initialize(model, batch)
    install_guards(model, 1e6)
    before = next(generator(model).parameters()).detach().clone()
    history = []
    for i in range(args.steps):
        model.set_input(batch)
        model.optimize_parameters()
        losses = model.get_current_losses()
        assert all(np.isfinite(value) for value in losses.values())
        history.append(losses)
        if i == 0 or (i + 1) % 10 == 0 or i == args.steps - 1:
            print(f"step {i + 1}: {losses}", flush=True)
    assert not torch.equal(before, next(generator(model).parameters()))
    model.eval()
    with torch.no_grad():
        expected = generator(model)(x.to(model.device))
    checkpoint = output / "checkpoint.pt"
    save_checkpoint(checkpoint, model, config, 1, args.steps)
    # A fresh model verifies lazy CUT netF initialization and state compatibility.
    fresh = build_model(config, args.device)
    initialize(fresh, batch)
    restore_checkpoint(read_checkpoint(checkpoint), fresh)
    fresh.eval()
    with torch.no_grad():
        actual = generator(fresh)(x.to(fresh.device))
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    image_from_tensor(actual[0]).save(output / "inference.png")
    image_from_tensor(x[0]).save(output / "input.png")
    # Exact next-step replay tests optimizer, feature network and CycleGAN pools.
    for net in (getattr(model, "net" + n) for n in model.model_names):
        net.train()
    for net in (getattr(fresh, "net" + n) for n in fresh.model_names):
        net.train()
    restore_checkpoint(read_checkpoint(checkpoint), model)
    model.set_input(batch)
    model.optimize_parameters()
    restore_checkpoint(read_checkpoint(checkpoint), fresh)
    fresh.set_input(batch)
    fresh.optimize_parameters()
    for key, value in generator(model).state_dict().items():
        torch.testing.assert_close(
            value, generator(fresh).state_dict()[key], rtol=0, atol=0
        )
    write_json(
        output / "result.json",
        {
            "passed": True,
            "clinical_experiment": False,
            "architecture": "author defaults, resnet_9blocks, ngf/ndf=64, 256x256",
            "config": config,
            "history": history,
            "checkpoint_roundtrip": "exact",
            "resume_step": "exact",
            "device": args.device,
            "torch": torch.__version__,
        },
    )
    print(f"PASS {output}")


if __name__ == "__main__":
    main()
