import hashlib
import json
import random
from collections import defaultdict

import numpy as np
import torch

from .metrics import evaluate, primary_metric, summarize
from .models import model_spec
from .polyp_metrics import select_threshold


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
        batch_digest = hashlib.sha256() if cfg.get("record_batch_digest") else None
        for _ in range(cfg["steps_per_epoch"]):
            batch = []
            for _ in range(batch_size // 2):
                batch.append((native_sampler.draw(), None))
                if donor_sampler is None:
                    batch.append((native_sampler.draw(), None))
                else:
                    batch.append((donor_sampler.draw(), translator))
            if batch_digest is not None:
                batch_digest.update(json.dumps([row["sample_id"] for row, _ in batch]).encode())
            pairs = [task.training_pair(row, transform, device) for row, transform in batch]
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
        epoch_threshold = threshold
        if task.name == "polyp":
            epoch_threshold = select_threshold(scores)
            for row in scores:
                frame = row["scores"]
                frame["predicted"] = int(frame["probabilities"][1] >= epoch_threshold)
        metrics = summarize(task, scores)
        score = metrics[primary_metric(task)]
        if score is None:
            raise ValueError("Validation needs at least one positive group for the primary metric")
        history.append({"epoch": epoch + 1, "validation": metrics})
        if task.name == "polyp":
            history[-1]["threshold"] = epoch_threshold
        if batch_digest is not None:
            history[-1]["batch_ids_sha256"] = batch_digest.hexdigest()
        print(f"{domain}/{variant} seed={seed} epoch={epoch + 1}/{cfg['epochs']} "
              f"validation_{primary_metric(task)}={score:.6f}", flush=True)
        if score > best:
            best = score
            tmp = checkpoint.with_suffix(".tmp")
            state = {"model": model.state_dict(), "task": task.name, "classes": task.classes,
                        "model_spec": task.model_spec,
                        "image_size": task.size, "domain": domain, "variant": variant,
                        "seed": seed, "epoch": epoch + 1, "manifest_sha256": manifest_digest}
            if task.name == "polyp":
                state["threshold"] = epoch_threshold
            torch.save(state, tmp)
            tmp.replace(checkpoint)
    return history


def load_expert(spec, task, domain, device, base, manifest_digest, source_only, *, with_threshold=False):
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

    def predict(image):
        return task.predict(model, image)

    return (predict, state["threshold"]) if with_threshold else predict
