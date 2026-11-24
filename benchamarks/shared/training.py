import random
from collections import defaultdict

import numpy as np
import torch

from .metrics import evaluate, primary_metric, summarize
from .models import model_spec


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GroupSampler:
    """Sample a group uniformly, then a labelled frame within that group."""

    def __init__(self, rows, seed):
        indexed = defaultdict(list)
        for row in rows:
            indexed[row["group_id"]].append(row)
        self.groups = [indexed[k] for k in sorted(indexed)]
        self.random = random.Random(seed)

    def draw(self):
        return self.random.choice(self.random.choice(self.groups))


def train(task, native, donor, validation, translator, cfg, seed, device, threshold,
          checkpoint, domain, variant, manifest_digest):
    batch_size = int(cfg["batch_size"])
    if batch_size < 2 or batch_size % 2:
        raise ValueError("Use an even batch_size >= 2 for a 1:1 domain mixture")
    if min(cfg["epochs"], cfg["steps_per_epoch"]) < 1:
        raise ValueError("epochs and steps_per_epoch must be positive")
    set_seed(seed)
    model = task.model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
    native_sampler = GroupSampler(native, seed)
    donor_sampler = GroupSampler(donor, seed + 1) if donor else None
    history = []
    best = float("-inf")
    for epoch in range(cfg["epochs"]):
        model.train()
        for _ in range(cfg["steps_per_epoch"]):
            pairs = []
            for _ in range(batch_size // 2):
                pairs.append(task.training_pair(native_sampler.draw(), None, device))
                if donor_sampler is None:
                    pairs.append(task.training_pair(native_sampler.draw(), None, device))
                else:
                    pairs.append(task.training_pair(donor_sampler.draw(), translator, device))
            images = torch.stack([x for x, _ in pairs])
            labels = torch.stack([y for _, y in pairs]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = task.loss(task.logits(model, images), labels)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        model.eval()
        scores = evaluate(task, lambda x: task.predict(model, x), validation, device, threshold)
        metrics = summarize(task, scores)
        score = metrics[primary_metric(task)]
        if score is None:
            raise ValueError("Validation needs at least one positive group for the primary metric")
        history.append({"epoch": epoch + 1, "validation": metrics})
        print(f"{domain}/{variant} seed={seed} epoch={epoch + 1}/{cfg['epochs']} "
              f"validation_{primary_metric(task)}={score:.6f}", flush=True)
        if score > best:
            best = score
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "task": task.name, "classes": task.classes,
                        "model_spec": task.model_spec,
                        "image_size": task.size, "domain": domain, "variant": variant,
                        "seed": seed, "epoch": epoch + 1, "manifest_sha256": manifest_digest},
                       tmp)
            tmp.replace(checkpoint)
    return history


def load_expert(spec, task, domain, device, base, manifest_digest, source_only):
    if spec.get("kind", "trained") != "trained":
        raise ValueError("Unknown expert kind")
    state = torch.load(base / spec["checkpoint"], weights_only=True, map_location="cpu")
    for key, value in dict(task=task.name, classes=task.classes, domain=domain,
                           image_size=task.size, manifest_sha256=manifest_digest).items():
        if state[key] != value:
            raise ValueError(f"Expert checkpoint mismatch: {key}")
    # Checkpoints predating architecture selection always used the task's default model.
    saved_spec = state.get("model_spec", model_spec({"task": state["task"],
                                                   "image_size": state["image_size"]}))
    if saved_spec != task.model_spec:
        raise ValueError("Expert checkpoint mismatch: model_spec")
    if source_only and state["variant"] != "native":
        raise ValueError("The frozen expert must have trained only in its own domain")
    model = task.model(initialize=False).to(device).eval()
    model.load_state_dict(state["model"])
    return lambda image: task.predict(model, image)
