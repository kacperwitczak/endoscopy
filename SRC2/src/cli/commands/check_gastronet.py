"""Real RAE FastCUT: NCE gradients, G/F/D updates, sequential checkpoint replay."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import argparse
import gc
import hashlib
import json
import time

import torch

from src.data.preprocessing import PreprocessConfig, load_rgb, normalize, preprocess
from src.evaluation.inference import infer
from src.models.upstream import build_model, generator, initialize
from src.training.guards import current_losses, install_guards
from src.utils.checkpoints import read_checkpoint, restore_checkpoint, save_checkpoint
from src.utils.config import PROJECT_ROOT, load_settings, write_json
from src.utils.files import file_hash
from src.utils.seed import seed_everything


def weights_hash(model):
    result = hashlib.sha256()
    for name in model.model_names:
        network = getattr(model, "net" + name)
        for key, value in network.state_dict().items():
            result.update((name + ":" + key).encode())
            result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def initial_run(config, batch, checkpoint):
    model = build_model(config, config["device"])
    initialize(model, batch)
    guards = install_guards(model, config["max_loss"])
    network = generator(model)
    encoder_ids = {id(p) for p in network.encoder.parameters()}
    assert not any(
        id(p) in encoder_ids
        for group in model.optimizer_G.param_groups
        for p in group["params"]
    )
    model.optimizer_G.zero_grad(set_to_none=True)
    model.optimizer_F.zero_grad(set_to_none=True)
    model.forward()
    model.fake_B.retain_grad()
    nce = model.calculate_NCE_loss(model.real_A, model.fake_B)
    nce.backward()
    gradient = float(model.fake_B.grad.abs().sum())
    decoder_grad = sum(
        float(p.grad.abs().sum())
        for p in network.decoder.parameters()
        if p.grad is not None
    )
    assert gradient > 0 and decoder_grad > 0
    assert all(
        p.grad is None and not p.requires_grad for p in network.encoder.parameters()
    )
    model.optimize_parameters()
    assert len(guards) == len(model.optimizers) == 3
    assert any(p.grad is not None for p in model.netF.parameters())
    losses = current_losses(model)
    with torch.no_grad():
        expected_image = network(batch["A"].to(model.device)).cpu()
    save_checkpoint(
        checkpoint,
        model,
        config,
        1,
        1,
        provenance={"smoke_only": True, "encoder": network.provenance},
    )
    model.optimize_parameters()
    expected_next = weights_hash(model)
    return {
        "nce_generated_image_gradient_l1": gradient,
        "nce_decoder_gradient_l1": decoder_grad,
        "losses": losses,
        "next_state_sha256": expected_next,
    }, expected_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/experiments/fastcut_gastronet.yaml"
    )
    parser.add_argument(
        "--decoder",
        help="Explicit decoder override; otherwise use the pinned checkpoint in YAML",
    )
    args = parser.parse_args()
    config = load_settings(args.config)
    if args.decoder:
        config["generator"]["decoder_checkpoint"] = args.decoder
        config["generator"]["decoder_checkpoint_sha256"] = file_hash(
            PROJECT_ROOT / args.decoder
        )
    seed_everything(config["seed"])
    saved = json.loads((PROJECT_ROOT / config["splits"]).read_text())["splits"]["train"]
    rows = {
        d: sorted((r for r in saved if r["domain"] == d), key=lambda r: r["path"])[0]
        for d in ("CE", "ENDO")
    }
    prep = PreprocessConfig(**config["preprocessing"])
    batch = {
        key: torch.from_numpy(
            normalize(preprocess(load_rgb(rows[d]["path"]), prep)[0])
        ).unsqueeze(0)
        for key, d in (("A", "CE"), ("B", "ENDO"))
    }
    batch.update(A_paths=[rows["CE"]["path"]], B_paths=[rows["ENDO"]["path"]])
    from datetime import datetime, timezone

    root = (
        PROJECT_ROOT
        / "outputs/smoke/gastronet_rae_fastcut"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    root.mkdir(parents=True)
    path = root / "checkpoint.pt"
    started = time.monotonic()
    details, expected = initial_run(config, batch, path)
    gc.collect()
    torch.cuda.empty_cache()
    # Build sequentially: keeping two ViTXL optimizers on GPU would double memory.
    fresh = build_model(config, config["device"])
    initialize(fresh, batch)
    state = read_checkpoint(path)
    restore_checkpoint(state, fresh)
    with torch.no_grad():
        actual = generator(fresh)(batch["A"].to(fresh.device)).cpu()
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    fresh.optimize_parameters()
    assert weights_hash(fresh) == details["next_state_sha256"], (
        "Next G/F/D optimizer step differs after resume"
    )
    del fresh, state
    gc.collect()
    torch.cuda.empty_cache()
    # Independent inference constructs without the stage-1 decoder initialization.
    mapping = infer(path, [rows["CE"]], root / "inference", config["device"])
    details.update(
        passed=True,
        checkpoint_roundtrip="exact",
        next_optimizer_step="exact G/F/D",
        encoder_frozen=True,
        output=mapping["records"][0]["generated_path"],
        seconds=time.monotonic() - started,
        config=config,
    )
    write_json(root / "result.json", details)
    print(json.dumps(details, indent=2), flush=True)


if __name__ == "__main__":
    main()
