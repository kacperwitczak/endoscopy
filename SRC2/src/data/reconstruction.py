"""Full-data decoder training, deterministic augmentation and group-aware validation."""

import math
import random
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.data.preprocessing import load_rgb, normalize, preprocess
from src.data.splits import validate_splits


def reconstruction_split(source, seed=42, validation_fraction=0.15, trials=2048):
    """Reassign train/validation connected groups; the original test stays untouched.

    Search rewards validation class coverage subject to retaining every class in
    train. Patient/video/pixel duplicate components are indivisible. Unknown ENDO
    patient relationships remain unknown, rather than being inferred from UUIDs.
    """
    from src.utils.validation import finite_number, integer

    integer(seed, "seed", minimum=0)
    integer(trials, "trials")
    if not 0 < finite_number(validation_fraction, "validation_fraction", 0, 0.5) < 0.5:
        raise ValueError("validation_fraction must be between 0 and .5")
    validate_splits(source)
    pool = sorted(source["train"] + source["validation"], key=lambda r: r["path"])
    parent = list(range(len(pool)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(pool):
        for key in ("patient_id", "video_id", "pixel_sha256"):
            value = row.get(key)
            if value:
                token = (key, value)
                if token in seen:
                    parent[find(i)] = find(seen[token])
                seen[token] = i
    units = defaultdict(list)
    for i, row in enumerate(pool):
        units[find(i)].append(row)
    result = {"train": [], "validation": [], "test": source["test"]}
    for domain in ("CE", "ENDO"):
        groups = [g for g in units.values() if g[0]["domain"] == domain]
        if any(any(r["domain"] != domain for r in g) for g in groups):
            raise ValueError("Cross-domain duplicate component requires manual review")
        labels = sorted({r.get("label") or "(unlabelled)" for g in groups for r in g})
        matrix = np.array(
            [
                [
                    sum((r.get("label") or "(unlabelled)") == label for r in g)
                    for label in labels
                ]
                for g in groups
            ]
        )
        total = matrix.sum(0)
        eligible = (matrix > 0).sum(0) > 1
        best, best_cost = None, math.inf
        rng = np.random.default_rng(seed + (domain == "ENDO"))
        # Image-level ENDO units can be stratified directly; CE needs group search.
        if all(len(g) == 1 for g in groups):
            chosen = []
            for j in range(len(labels)):
                ids = np.flatnonzero(matrix[:, j])
                count = (
                    min(len(ids) - 1, max(1, round(len(ids) * validation_fraction)))
                    if len(ids) > 1
                    else 0
                )
                chosen.extend(rng.choice(ids, count, replace=False).tolist())
            best = np.array(chosen, dtype=int)
        else:
            for _ in range(trials):
                order = rng.permutation(len(groups))
                target = total.sum() * validation_fraction
                cut = max(
                    1, int(np.argmin(abs(np.cumsum(matrix[order].sum(1)) - target))) + 1
                )
                # Coverage can require more groups than frame-count targeting.
                cuts = (
                    range(1, len(groups))
                    if len(groups) < 128
                    else range(max(1, cut - 8), min(len(groups), cut + 9))
                )
                cumulative = np.cumsum(matrix[order], axis=0)
                for count in cuts:
                    chosen = order[:count]
                    val = cumulative[count - 1]
                    if np.any(total - val == 0):
                        continue
                    cost = (
                        100 * sum((val == 0) & eligible)
                        + ((val.sum() - target) / target) ** 2
                    )
                    if eligible.any():
                        cost += 0.05 * np.mean(
                            (
                                (val[eligible] / total[eligible] - validation_fraction)
                                / validation_fraction
                            )
                            ** 2
                        )
                    if cost < best_cost:
                        best, best_cost = chosen, cost
            if best is None:
                raise ValueError(
                    f"No feasible {domain} validation groups retaining all train classes"
                )
        chosen = set(best.tolist())
        for i, group in enumerate(groups):
            result["validation" if i in chosen else "train"].extend(group)
    for name in ("train", "validation"):
        result[name].sort(key=lambda r: r["path"])
    validate_splits(result)
    return result


def coverage(splits):
    classes = sorted(
        {(r["domain"], r.get("label")) for rows in splits.values() for r in rows},
        key=lambda pair: (pair[0], pair[1] or ""),
    )
    counts = {
        name: Counter((r["domain"], r.get("label")) for r in rows)
        for name, rows in splits.items()
    }
    return [
        {
            "domain": d,
            "label": label,
            **{name: c[(d, label)] for name, c in counts.items()},
        }
        for d, label in classes
    ]


class ReconstructionDataset(Dataset):
    """Bounded-memory RGB loading. Augmentation seed depends on epoch and slot."""

    def __init__(
        self,
        records,
        preprocessing,
        seed,
        training=False,
        cache=None,
        *,
        vertical_flip=False,
    ):
        self.cache = cache
        self.vertical_flip = vertical_flip
        self.records, self.preprocessing, self.seed, self.training = (
            records,
            preprocessing,
            seed,
            training,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, key):
        index, epoch, slot = key if isinstance(key, tuple) else (key, 0, key)
        if not 0 <= index < len(self.records):
            raise IndexError(index)
        row = self.records[index]
        rng = random.Random(f"{self.seed}:{epoch}:{slot}")
        fixed = (
            self.preprocessing.geometry == "pad"
            and not self.preprocessing.max_crop_fraction
        )
        if self.cache is not None:
            image = self.cache.image(index)
        else:
            image, _ = preprocess(
                load_rgb(row["path"]),
                self.preprocessing,
                self.training and not fixed,
                rng,
            )
        if (
            (fixed or self.cache is not None)
            and self.training
            and self.preprocessing.horizontal_flip
            and rng.random() < 0.5
        ):
            # Apply flip to the completed target, identically with/without cache.
            image = np.fliplr(np.asarray(image))
        if self.training and self.vertical_flip and rng.random() < 0.5:
            image = np.flipud(np.asarray(image))
        return torch.from_numpy(normalize(image)), index


class ReconstructionSampler(Sampler):
    """Every image once per epoch, plus optional domain/class-balanced additions.

    Supplements improve rare-class exposure without excluding any common images.
    Tuple keys keep augmentation identical across workers and mid-epoch resume.
    """

    def __init__(
        self,
        records,
        seed,
        extra_fraction=0.0,
        epoch=0,
        start=0,
        *,
        excluded_classes=(),
    ):
        from src.utils.validation import finite_number, integer

        integer(seed, "seed", minimum=0)
        integer(epoch, "epoch", minimum=0)
        integer(start, "start", minimum=0)
        finite_number(extra_fraction, "extra_fraction", 0, 1)
        if not records or start > len(records) + round(len(records) * extra_fraction):
            raise ValueError("Invalid reconstruction sampler size or resume position")
        self.records, self.seed, self.extra_fraction = records, seed, extra_fraction
        self.epoch, self.start = epoch, start
        self.groups = defaultdict(lambda: defaultdict(list))
        for i, row in enumerate(records):
            label = row.get("label") or "(unlabelled)"
            if (row["domain"], label) not in excluded_classes:
                self.groups[row["domain"]][label].append(i)
        if extra_fraction and not self.groups:
            raise ValueError("No classes available for balanced supplements")

    @property
    def epoch_size(self):
        return len(self.records) + round(len(self.records) * self.extra_fraction)

    def __len__(self):
        return self.epoch_size - self.start

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.records)))
        domains = sorted(self.groups)
        for _ in range(self.epoch_size - len(order)):
            groups = self.groups[rng.choice(domains)]
            order.append(rng.choice(groups[rng.choice(sorted(groups))]))
        rng.shuffle(order)
        yield from (
            (index, self.epoch, slot)
            for slot, index in enumerate(order)
            if slot >= self.start
        )
