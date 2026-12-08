"""A run's manifest, trained checkpoints and output files."""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
import yaml

from .manifest import DOMAINS, read_manifest
from .metrics import evaluate, paired_effect, summarize
from .tasks import Task
from .training import load_expert, train
from .translators import build_translator, translator_provenance


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


@dataclass
class SeedRun:
    config: dict
    base: Path
    rows: list
    digest: str
    task: Task
    device: torch.device
    threshold: float
    seed: int
    folder: Path
    resume: bool = False
    _checkpoints: dict = field(default_factory=dict, init=False)
    _translators: dict = field(default_factory=dict, init=False)

    def translation(self, source, destination):
        direction = f"{source}_to_{destination}"
        if direction not in self._translators:
            spec = self.config["translator"]
            provenance = translator_provenance(spec, direction, self.rows, self.base)
            method = build_translator(spec, source, destination, self.rows, self.device, self.base)
            self._translators[direction] = method, provenance
        return self._translators[direction]

    def train_expert(self, domain, variant="native", donor_domain=None, translator=None):
        key = (domain, variant)
        if key not in self._checkpoints:
            native = self.task.select(self.rows, domain, "expert_train")
            donor = self.task.select(self.rows, donor_domain, "expert_train") if donor_domain else []
            validation = self.task.select(self.rows, domain, "expert_val")
            path = self.folder / f"{domain}_{variant}.pt"
            history_path = path.with_suffix('.validation.json')
            if self.resume and path.exists() and history_path.exists():
                history = json.loads(history_path.read_text())
                if [r['epoch'] for r in history] == list(range(1, self.config['training']['epochs']+1)):
                    state = torch.load(path, map_location='cpu', weights_only=True)
                    expected = dict(task=self.task.name, classes=self.task.classes, model_spec=self.task.model_spec,
                                    image_size=self.task.size, domain=domain, variant=variant,
                                    seed=self.seed, manifest_sha256=self.digest)
                    for name, value in expected.items():
                        if state.get(name) != value:
                            raise ValueError(f'Resume checkpoint mismatch: {path}: {name}')
                    del state
                    print(f'Reusing completed {domain}/{variant} (seed {self.seed})', flush=True)
                    self._checkpoints[key] = {'kind':'trained', 'checkpoint':str(path)}
                    return self._checkpoints[key]
            print(f"Training {domain}/{variant} (seed {self.seed})", flush=True)
            training = self.config["training"]
            if self.task.name == "polyp":
                training = {**training, "record_batch_digest": True}
            history = train(self.task, native, donor, validation, translator, training,
                            self.seed, self.device, self.threshold, path, domain, variant, self.digest)
            write_json(path.with_suffix(".validation.json"), history)
            self._checkpoints[key] = {"kind": "trained", "checkpoint": str(path)}
        return self._checkpoints[key]

    def load_expert(self, spec, domain, *, source_only=False, with_threshold=False):
        return load_expert(spec, self.task, domain, self.device, self.base, self.digest, source_only,
                           with_threshold=with_threshold)

    def evaluate(self, name, predict, rows, translator=None, panel_limit=0, *, threshold=None):
        panels = (self.folder / (name + "_panels"), panel_limit) if panel_limit else None
        actual_threshold = self.threshold if threshold is None else threshold
        frames = evaluate(self.task, predict, rows, self.device, actual_threshold, translator, panels)
        write_json(self.folder / (name + ".json"), frames)
        return frames, summarize(self.task, frames)

    def compare(self, baseline, candidate):
        repeats = int(self.config.get("bootstrap_repeats", 1000))
        return paired_effect(self.task, baseline, candidate, self.seed, repeats)


def execute(config_path, protocol, benchmarks, output=None, *, resume=None):
    config_path = Path(config_path).resolve()
    base = config_path.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = base / config["manifest"]
    rows = read_manifest(manifest)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    task = Task(config)
    targets = config.get("targets", list(DOMAINS))
    seeds = config["seeds"]
    if not targets or not set(targets) <= set(DOMAINS) or len(set(targets)) != len(targets):
        raise ValueError("targets must list distinct capsule/classic test domains")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct training seeds")
    value = config.get("device", "auto")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else value)
    threshold = float(config.get("threshold", .5))
    if not 0 < threshold < 1 or int(config.get("bootstrap_repeats", 1000)) < 0:
        raise ValueError("Invalid threshold or bootstrap_repeats")

    root = Path(output).resolve() if output else (base / config.get("output_root", "outputs")).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if resume:
        if output:
            raise ValueError('Use either resume or output')
        out = Path(resume).resolve()
        saved = yaml.safe_load((out/'config.yaml').read_text())
        if saved != config:
            raise ValueError('Resume configuration differs from original run')
    else:
        out = root / f"{stamp}_{task.name}_{protocol}_{uuid4().hex[:8]}"
        out.mkdir(parents=True)
        (out / "config.yaml").write_bytes(config_path.read_bytes())
    print(f"Output: {out}", flush=True)
    report = {"protocol": protocol, "task": task.name, "model": task.model_spec, "manifest_sha256": digest,
              "limitations": config.get("limitations", []),
              "translator_spec": config.get("translator"),
              "manifest": str(manifest.resolve()), "device": str(device), "results": []}
    for seed in seeds:
        folder = out / f"seed_{seed}"
        folder.mkdir(exist_ok=bool(resume))
        run = SeedRun(config, base, rows, digest, task, device, threshold, seed, folder, resume=bool(resume))
        for target in targets:
            source = next(domain for domain in DOMAINS if domain != target)
            test = task.select(rows, target, "test")
            for benchmark in benchmarks:
                report["results"].append(benchmark(run, source, target, test))
                write_json(out / "results.json", report)
    write_json(out / "results.json", report)
    return out
