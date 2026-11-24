"""Translate donor training frames once using the pinned branch implementation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..shared.manifest import read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    from src.evaluation.cyclediff import load_cycle, translate
    from src.data.cycle_latents import freeze_foundation, original_tensor
    from src.utils.images import image_from_tensor
    torch.set_num_threads(4)
    rows = [r for r in read_manifest(args.manifest) if r['domain']=='classic' and r['split']=='expert_train']
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    print(f'Loading CycleDiff D checkpoint {digest}', flush=True)
    networks, config = load_cycle(args.checkpoint, 'cuda:0')
    if config['name'] != 'cyclediff_image_signal_D' or config.get('geometry_adapter', {}).get('enabled'):
        raise ValueError('Expected original variant D without geometric adaptation')
    foundation = freeze_foundation(config, 'cuda:0')
    report = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest,
                  direction='ENDO_TO_CE', steps=config['sampling']['steps'],
                  source_revision='572a0f2', translator_overlap_allowed=True, complete=False, records=[])
    contract = dict(checkpoint_sha256=digest, steps=report['steps'], direction=report['direction'],
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    contract_path = args.output/'contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError('Existing cache contract differs')
    contract_path.write_text(json.dumps(contract, indent=2))
    with torch.inference_mode():
        for i, row in enumerate(rows):
            with Image.open(row['image']) as im:
                rgb_hash = hashlib.sha256(np.asarray(im.convert('RGB')).tobytes()).hexdigest()
            name = rgb_hash + '.png'
            source, geometry = original_tensor({'path':row['image']}, config)
            if not (args.output / name).exists():
                torch.manual_seed(int(rgb_hash[:8],16))
                z = foundation.encode(source[None].to('cuda:0'))
                z = translate(networks, z, config, 'ENDO_TO_CE', report['steps'])
                image_from_tensor(foundation.decode(z)[0]).save(args.output/name)
            report['records'].append(dict(sample_id=row['sample_id'], rgb_sha256=rgb_hash, file=name, geometry=geometry))
            if i % 10 == 0 or i+1 == len(rows):
                print(f'Translated {i+1}/{len(rows)}', flush=True)
                (args.output/'progress.json').write_text(json.dumps(dict(done=i+1,total=len(rows))))
    report['complete'] = True
    (args.output/'mapping.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
