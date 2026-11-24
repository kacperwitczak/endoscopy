"""Exercise every cached donor through the adapter before any classifier training."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml

from ..shared.manifest import read_manifest
from ..shared.tasks import Task, read_image
from ..shared.translators import build_translator
from ..shared.training import train, load_expert
from ..shared.experiment import write_json
from ..shared.metrics import evaluate, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke-device', help='Also run two real updates of each variant on this device')
    args = parser.parse_args()
    torch.set_num_threads(4)
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text())
    base = config_path.parent
    manifest = base/config['manifest']
    rows = read_manifest(manifest)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    task = Task(config)
    donor = task.select(rows, 'classic', 'expert_train')
    native = task.select(rows, 'capsule', 'expert_train')
    validation = task.select(rows, 'capsule', 'expert_val')
    translator = build_translator(config['translator'], 'classic', 'capsule', rows, torch.device('cpu'), base)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(manifest_sha256=digest, checked=0, failures=[], complete=False)
    for row in donor:
        try:
            translator(read_image(row))
        except Exception as error:
            report['failures'].append(dict(sample_id=row['sample_id'], error=str(error)))
        report['checked'] += 1
        if report['checked'] % 100 == 0:
            print(f"Checked {report['checked']}/{len(donor)}; failures={len(report['failures'])}", flush=True)
            write_json(args.output/'preflight.json', report)
    write_json(args.output/'preflight.json', report)
    if report['failures']:
        raise ValueError(f"Cache preflight failed: {len(report['failures'])} images; see {args.output}")
    if args.smoke_device:
        device = torch.device(args.smoke_device)
        translator = build_translator(config['translator'], 'classic', 'capsule', rows, device, base)
        validation = sum(([r for r in validation if r['anatomy']==label][:2] for label in task.classes), [])
        budget = dict(config['training'], epochs=1, steps_per_epoch=2)
        report['smoke'] = {}
        for variant in config['variants']:
            path = args.output/f'{variant}.pt'
            train(task, native, donor if variant != 'native' else [], validation,
                  translator if variant == 'translated_mix' else None, budget, config['seeds'][0],
                  device, .5, path, 'capsule', variant, digest)
            predict = load_expert(dict(checkpoint=str(path.resolve())), task, 'capsule', device, base, digest, False)
            report['smoke'][variant] = summarize(task, evaluate(task, predict, validation, device, .5))
            del predict
    report['complete'] = True
    write_json(args.output/'preflight.json', report)
    print(f"Preflight passed: {report['checked']} cached donors", flush=True)


if __name__ == '__main__':
    main()
